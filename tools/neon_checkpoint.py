"""Pack, verify and restore ASAP7 global-route checkpoints for route_checkpoint.sh."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

PAYLOAD = {"cts.json", "cts.odb", "global_route.json", "global.odb", "route.guide"}
CTS = {"cts.json", "cts.odb"}
GLOBAL = PAYLOAD - {"cts.json"}
TOOLS = ("grid_constraints.tcl", "grid_checkpoint.tcl", "asap7_assets.sha256",
         "asap7_assets.sh", "asap7_openroad.tcl", "grid_global_metrics.tcl",
         "grid_detailed_route.tcl", "grid_sta.tcl", "asap7_metrics.py", "route_checkpoint.sh")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment(top, road):
    if not re.fullmatch(r"[a-zA-Z0-9_]+", top):
        raise ValueError("invalid top name")
    version = subprocess.check_output([road, "-version"], text=True).strip()
    if not version:
        raise ValueError("missing OpenROAD version")
    return {"schema": 1, "top": top, "openroad": version,
            "tools": {name: digest(Path(__file__).parent / name) for name in TOOLS}}


def verify_hashes(text, expected, actual):
    seen = set()
    for line in text.splitlines():
        match = re.fullmatch(r"([a-f0-9]{64}) [ *](\S+)", line)
        if not match or match[2] not in expected or match[2] in seen:
            raise ValueError(f"unexpected checksum entry: {line}")
        if actual.get(match[2]) != match[1]:
            raise ValueError(f"checksum mismatch: {match[2]}")
        seen.add(match[2])
    if seen != expected:
        raise ValueError(f"missing checksums: {sorted(expected - seen)}")


def pack(run, archive, env):
    # Only snapshot published global results, never interrupted DRT or STA outputs.
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        root = Path(tmp)
        (root / "environment.json").write_text(json.dumps(env, sort_keys=True))
        source = {name: run / name for name in PAYLOAD | {"cts.sha256", "global.sha256"}}
        source["environment.json"] = root / "environment.json"
        path = root / "snapshot.tgz"
        with tarfile.open(path, "w:gz", compresslevel=1) as tar:
            for name, file in sorted(source.items()):
                if file.is_symlink() or not file.is_file():
                    raise ValueError(f"expected regular file: {file}")
                tar.add(file, arcname=name, recursive=False)
        # Check the bytes actually archived, including both upstream manifests.
        inspect_archive(path, env)
        archive.hardlink_to(path)


def inspect_archive(archive, env=None, output=None, legacy=False):
    required = PAYLOAD | {"cts.sha256"}
    required |= {"backup.sha256"} if legacy else {"environment.json", "global.sha256"}
    actual, metadata = {}, {}
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as tar:
        for member in tar:
            name = member.name
            if not member.isfile() or name not in required or name in actual or member.size <= 0:
                raise ValueError(f"invalid archive entry: {name}")
            h = hashlib.sha256()
            if name not in PAYLOAD and member.size > 65536:
                raise ValueError(f"oversized metadata: {name}")
            with tar.extractfile(member) as stream:
                if name not in PAYLOAD:
                    data = stream.read()
                    metadata[name] = data.decode()
                    h.update(data)
                elif output is None:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(block)
                else:
                    with (output / name).open("xb") as dest:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            h.update(block)
                            dest.write(block)
            actual[name] = h.hexdigest()
    if required != actual.keys():
        raise ValueError(f"missing files: {sorted(required - actual.keys())}")
    verify_hashes(metadata["cts.sha256"], CTS, actual)
    global_hashes = metadata["backup.sha256" if legacy else "global.sha256"]
    verify_hashes(global_hashes, GLOBAL, actual)
    recorded = None if legacy else json.loads(metadata["environment.json"])
    if not legacy and (not isinstance(recorded, dict) or recorded.get("schema") != 1
                       or not recorded.get("top") or not recorded.get("openroad")
                       or set(recorded.get("tools") or {}) != set(TOOLS)):
        raise ValueError("invalid environment manifest")
    if env is not None and recorded != env:
        raise ValueError("top, OpenROAD or flow files differ from checkpoint")
    if output:
        (output / "cts.sha256").write_bytes(metadata["cts.sha256"].encode())
        (output / "global.sha256").write_bytes(global_hashes.encode())
        if recorded:
            (output / "environment.json").write_bytes(metadata["environment.json"].encode())
    return recorded


def restore(archive, dest, env, legacy=False):
    if not legacy and env is None:
        raise ValueError("restore requires a matching environment")
    if dest.exists():
        raise FileExistsError(f"refusing to replace {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        ready = Path(tmp) / "ready"
        ready.mkdir()
        recorded = inspect_archive(archive, env, ready, legacy)
        ready.rename(dest)
    return recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("pack", "verify", "restore"):
        p = sub.add_parser(action)
        p.add_argument("archive", type=Path)
        if action != "verify":
            p.add_argument("directory", type=Path)
        if action != "pack":
            p.add_argument("--legacy", action="store_true", help="old backup.sha256, no environment check")
        p.add_argument("--top", required=action == "pack")
        p.add_argument("--openroad", default="openroad")
    args = parser.parse_args()
    if getattr(args, "legacy", False) and args.top:
        parser.error("legacy archives cannot establish a top or tool match")
    try:
        env = environment(args.top, args.openroad) if args.top else None
        if args.action == "pack":
            pack(args.directory, args.archive, env)
            recorded = env
        elif args.action == "restore":
            recorded = restore(args.archive, args.directory, env, args.legacy)
        else:
            recorded = inspect_archive(args.archive, env, legacy=args.legacy)
        print(json.dumps(dict(payload_verified=True, environment_checked=env is not None,
                              recorded=recorded), indent=2))
    except (OSError, ValueError, tarfile.TarError, EOFError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
