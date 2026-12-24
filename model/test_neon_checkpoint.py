import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from tools import neon_checkpoint as cp


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "saved.tgz"
        self.dest = self.root / "restored"
        self.env = dict(schema=1, top="tile", openroad="test",
                        tools={name: cp.digest(Path(cp.__file__).parent / name) for name in cp.TOOLS})
        for name in cp.PAYLOAD:
            (self.root / name).write_bytes(name.encode())
        for filename, names in [("cts.sha256", cp.CTS), ("global.sha256", cp.GLOBAL)]:
            (self.root / filename).write_text("".join(
                f"{cp.digest(self.root / name)}  {name}\n" for name in names))

    def test_roundtrip_ignores_stale_outputs(self):
        (self.root / "sta_FF.log").write_text("NEON_DONE")
        cp.pack(self.root, self.archive, self.env)
        self.assertEqual(cp.restore(self.archive, self.dest, self.env), self.env)
        for name in cp.PAYLOAD:
            self.assertEqual((self.dest / name).read_bytes(), name.encode())
        self.assertFalse((self.dest / "sta_FF.log").exists())
        with self.assertRaises(FileExistsError):
            cp.restore(self.archive, self.dest, self.env)
        with self.assertRaises(FileExistsError):
            cp.pack(self.root, self.archive, self.env)

    def test_reject_stale_input_before_publish(self):
        (self.root / "route.guide").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            cp.pack(self.root, self.archive, self.env)
        self.assertFalse(self.archive.exists())

    def test_reject_different_environment(self):
        cp.pack(self.root, self.archive, self.env)
        for change in (dict(top="other"), dict(openroad="old"), dict(tools={})):
            with self.assertRaisesRegex(ValueError, "differ"):
                cp.restore(self.archive, self.dest, {**self.env, **change})
            self.assertFalse(self.dest.exists())

    def test_archive_paths_are_restricted(self):
        with tarfile.open(self.archive, "w:gz") as tar:
            info = tarfile.TarInfo("../bad")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError, "invalid archive"):
            cp.restore(self.archive, self.dest, self.env)
        self.assertFalse(self.dest.exists())

    def test_legacy_requires_opt_in_and_valid_hashes(self):
        for corrupt in (False, True):
            if corrupt:
                (self.root / "cts.odb").write_bytes(b"broken")
            with tarfile.open(self.archive, "w:gz") as tar:
                for name in cp.PAYLOAD | {"cts.sha256"}:
                    tar.add(self.root / name, arcname=name)
                tar.add(self.root / "global.sha256", arcname="backup.sha256")
            with self.assertRaises(ValueError):
                cp.inspect_archive(self.archive)
            if corrupt:
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    cp.restore(self.archive, self.dest, None, legacy=True)
                self.assertFalse(self.dest.exists())
            else:
                self.assertIsNone(cp.inspect_archive(self.archive, legacy=True))

