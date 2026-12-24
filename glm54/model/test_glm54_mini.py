import hashlib
import json

import numpy as np
import pytest

from glm54.model import glm54_mini as mini
from glm54.model.act_quant_mxfp8 import quantize
from glm54.model.glm54_types import KvRollbackCmd, Mxfp8Block


def floats(word):
    return np.frombuffer(bytes.fromhex(word), dtype=">f4")


def test_mx8_wire():
    x = np.zeros(32, dtype=np.float32)
    x[:5] = [448, -1, 1.0625, 1.1875, 2**-9]
    decoded, words = mini.mx8(x)
    assert Mxfp8Block.unpack(int(words[0], 16)) == Mxfp8Block(127, 0x013a38b87e)
    assert decoded[:5].tolist() == [448, -1, 1, 1.25, 2**-9]


def test_quantizer_matches_mini():
    rng = np.random.default_rng(54)
    words = rng.integers(0, 2**32, (256, 32), dtype=np.uint32)
    words &= np.uint32(0xfeffffff)
    words[0] = 0
    words[1] &= np.uint32(0x807fffff)
    _, packed = mini.mx8(words.view(np.float32))
    assert [int(w, 16) for w in packed] == [quantize(row.tolist()).pack() for row in words]


def test_default_bundle(tmp_path):
    manifest = mini.generate(tmp_path)
    digest = hashlib.sha256((tmp_path/"manifest.json").read_bytes()).hexdigest()
    assert digest == "1420c29aed2842d97d863769503f55fc836bead22438f5a15e9f83864756dd0d"
    assert len(manifest["sha256"]) == 12
    dies = []
    for name, expected in manifest["sha256"].items():
        data = (tmp_path/name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        die = json.loads(data)
        assert die["die"] == 4*die["stage"] + 2*die["y"] + die["x"]
        assert KvRollbackCmd.unpack(int(die["rollback"], 16)).accepted_count == 1
        dies.append(die["rows"])

    for stage, count in enumerate((8, 16, 11)):
        group = dies[4*stage:4*stage+4]
        assert all(len(rows) == count for rows in group)
        for rows in zip(*group):
            row = rows[0]
            assert [i for i, r in enumerate(rows) if "kv" in r] == [row["pos"] % 4]
            x = floats(row["input"])
            for field in ("attention_partial", "ffn_partial"):
                x = x + sum(floats(r[field]) for r in rows)
            if "beta" in row:
                entry = floats(row["residual"])
                x = entry + floats(row["beta"])*(x-entry)
            assert all(mini.bits(x) == r["output"] for r in rows)
            if row["layer"] in range(1, 6):
                assert len(set(i for i, _ in row["routes"])) == 2
                assert sum(float(floats(w)[0]) for _, w in row["routes"]) == pytest.approx(2.5)
    for pos in range(4):
        for i in (0, 1):
            assert dies[4][4*pos+i]["indices"] == dies[4][4*pos+i+2]["indices"]


@pytest.mark.parametrize("last, keep", [(609, 4), (0, 3)])
def test_commit(last, keep):
    model = mini.Mini()
    result = model.run(drafts=[379, 906, last])
    assert result["accepted"] == keep
    assert result["next_token"] == (256 if keep == 4 else 609)
    assert all(len(bank) == keep for bank in model.cache.values())
    assert all(pos < keep for _, pos in model.indices)


def test_invalid_bundle():
    with pytest.raises(ValueError):
        mini.Mini().run(drafts=[2])
    with pytest.raises(ValueError):
        mini.Mini().run(token=1024)
