import hashlib
import json
from unittest.mock import patch

import pytest

from tools.neon_colab_pack import inputs
from tools.neon_colab_fetch import fetch, parts


def test_inputs(tmp_path):
    state = tmp_path / "state_out.json"
    state.write_text(json.dumps(dict(odb="a.odb", sdc="a.sdc", spef={"ss": ["s.spef"]},
                                     metrics={"info": "not a file"})))
    for name in ["a.odb", "a.sdc", "s.spef"]:
        (tmp_path / name).touch()
    assert inputs(tmp_path, state) == ["a.odb", "a.sdc", "s.spef", "state_out.json"]
    state.write_text(json.dumps(dict(odb="a.odb", sdc="missing")))
    with pytest.raises(FileNotFoundError):
        inputs(tmp_path, state)


def test_resume(tmp_path):
    digest = hashlib.sha256(b"good").hexdigest()
    row, = parts(digest + "  part-aa")
    path = tmp_path / "part-aa"
    path.write_bytes(b"bad")
    with patch("tools.neon_colab_fetch.subprocess.run") as download:
        download.side_effect = lambda *a, **kw: path.with_suffix(".partial").write_bytes(b"good")
        for _ in range(2):
            fetch(tmp_path, "session", "/content/archive", row)
        assert download.call_count == 1
    assert path.read_bytes() == b"good"
    for suffix in ["../part-aa", "part-ab", "part-aa/.."]:
        with pytest.raises(ValueError):
            parts(digest + "  " + suffix)


def test_collect_retry_and_skip(tmp_path):
    from tools.neon_colab_watch import collect
    key = "openroad-cts-" + "1" * 16
    record = (key, "/content/trial/state_out.json", "ready")
    dest = tmp_path / key
    dest.mkdir()
    (dest / "manifest").write_text("a" * 64 + "  part-aa")
    with patch("tools.neon_colab_watch.fetch") as get:
        with pytest.raises(RuntimeError, match="reserve"):
            collect("vm", tmp_path, record, 10**20)
        get.assert_not_called()
        get.side_effect = RuntimeError("interrupted")
        with pytest.raises(RuntimeError, match="interrupted"):
            collect("vm", tmp_path, record, 0)
        assert not (dest / "verified").exists()
        get.side_effect = None
        collect("vm", tmp_path, record, 0)
        collect("vm", tmp_path, record, 0)
        assert get.call_count == 2
        assert (dest / "verified").read_text().strip() == record[1]


def test_wait_for_manifest(tmp_path):
    from tools.neon_colab_watch import collect
    collect("vm", tmp_path, ("openroad-cts-" + "f" * 16, "state", "packing"), 0)
    assert not list(tmp_path.iterdir())


def test_watch_keeps_intermediate_state_without_milestone(tmp_path, capsys):
    from tools import neon_colab_watch as watch
    trial = tmp_path / "trial"
    run = trial / "asic/design/runs/example"
    step = run / "03-openroad-stamidpnr"
    step.mkdir(parents=True)
    (step / "state_out.json").write_text('{"metrics":{"timing__hold__ws":-0.13}}')
    probe = watch.PROBE.replace("/content", tmp_path.as_posix())
    exec(probe, dict(source="", patterns=["trial/asic/*/runs/*"], excluded=[], milestones=[],
                     flow_source=watch.Path(watch.__file__).with_name("neon_flow_log.py").read_text()))
    report = json.loads(capsys.readouterr().out.split("NEON_CAPTURE=")[1])
    assert report["records"] == []
    path = watch.save_progress(tmp_path, report["progress"])
    snapshot, = json.loads(path.read_text())
    assert snapshot["last_completed"] == step.name
    assert snapshot["metrics"]["timing__hold__ws"] == -0.13
    assert not snapshot["benchmark_verified"]
