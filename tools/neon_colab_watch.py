"""Collect completed LibreLane milestones from a Colab runtime into local storage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

if __package__:
    from .neon_colab_fetch import fetch, parts
else:
    from neon_colab_fetch import fetch, parts


# The flow reader runs in a separate namespace to avoid invoking its CLI.
PROBE = r'''
import hashlib, json, pathlib, subprocess, sys
reader = {"__name__": "neon_flow_log"}
exec(flow_source, reader)
progress = []
base = pathlib.Path("/content/neon_saved")
base.mkdir(exist_ok=True)
script = base / ("pack-" + hashlib.sha256(source.encode()).hexdigest()[:12] + ".py")
if not script.exists():
    script.write_text(source)
records = []
started = False
for pattern in patterns:
    for run in pathlib.Path("/content").glob(pattern):
        if not run.is_dir():
            continue
        progress.append(reader["stage_snapshot"](run))
        trial = run.parents[3]
        for state in sorted(run.glob("*/state_out.json")):
            stage = state.parent.name.split("-", 1)[-1].lower()
            if stage not in milestones:
                continue
            if str(state) in excluded:
                continue
            key = stage + "-" + hashlib.sha256(str(state).encode() + state.read_bytes()).hexdigest()[:16]
            dest = base / key
            if (dest / "manifest").exists():
                status = "ready"
            elif dest.exists():
                status = "packing"
            elif not started:
                with (base / (key + ".log")).open("a") as log:
                    subprocess.Popen(["nice", "-n", "15", sys.executable, str(script),
                                      str(trial), str(state), str(dest)], stdin=-3, stdout=log,
                                     stderr=-2, start_new_session=True)
                started = True
                status = "started"
            else:
                status = "pending"
            records.append([key, str(state), status])
print("NEON_CAPTURE=" + json.dumps({"records": records, "progress": progress}))
'''


def probe(session, patterns, milestones, excluded):
    source = Path(__file__).with_name("neon_colab_pack.py").read_text()
    flow_source = Path(__file__).with_name("neon_flow_log.py").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "capture.py"
        path.write_text(f"source={source!r}\npatterns={patterns!r}\nmilestones={milestones!r}\n"
                        f"excluded={excluded!r}\nflow_source={flow_source!r}\n" + PROBE)
        result = subprocess.run(["colab", "exec", "-s", session, "-f", str(path)],
                                timeout=60, capture_output=True, text=True)
    for line in result.stdout.splitlines():
        if line.startswith("NEON_CAPTURE="):
            return json.loads(line.split("=", 1)[1])
    raise RuntimeError("no checkpoint inventory returned")


def collect(session, root, record, reserve):
    key, state, status = record
    if not re.fullmatch(r"[a-z0-9-]+-[a-f0-9]{16}", key):
        raise ValueError("invalid checkpoint identifier")
    dest = root / key
    if status != "ready" or (dest / "verified").is_file():
        return
    dest.mkdir(exist_ok=True)
    remote = "/content/neon_saved/" + key
    manifest = dest / "manifest"
    if not manifest.exists():
        tmp = dest / "manifest.partial"
        subprocess.run(["colab", "download", "-s", session, remote + "/manifest", str(tmp)],
                       timeout=60, capture_output=True, check=True)
        parts(tmp.read_text())
        tmp.replace(manifest)
    rows = parts(manifest.read_text())
    if shutil.disk_usage(root).free < reserve + len(rows) * 24 * 1024**2:
        raise RuntimeError("free space reserve reached")
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda row: fetch(dest, session, remote, row), rows))
    (dest / "verified").write_text(state + "\n")


def save_progress(root, snapshots):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = root / "progress"
    directory.mkdir(exist_ok=True)
    target = directory / (stamp + ".json")
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(snapshots, indent=2))
    tmp.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("patterns", nargs="+", help="Run directories relative to /content")
    parser.add_argument("--out", type=Path, default=Path("build/colab-saved"))
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--reserve-gib", type=int, default=6)
    parser.add_argument("--exclude-state", action="append", default=[])
    parser.add_argument("--milestones", default="openroad-floorplan,openroad-globalplacement,"
                        "openroad-detailedplacement,openroad-cts,openroad-globalrouting,openroad-detailedrouting")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.session) or args.interval < 30 or args.reserve_gib < 0:
        parser.error("invalid session, interval or reserve")
    root = args.out / args.session
    root.mkdir(parents=True, exist_ok=True)
    until = time.monotonic() + args.hours * 3600
    failures = 0
    while True:
        print(datetime.now(timezone.utc).isoformat(), flush=True)
        try:
            report = probe(args.session, args.patterns, args.milestones.split(","), args.exclude_state)
            records = report["records"]
            if report["progress"]:
                print(save_progress(root, report["progress"]), flush=True)
            print(json.dumps(records), flush=True)
            for record in records:
                collect(args.session, root, record, args.reserve_gib * 1024**3)
            failures = 0
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            print(type(exc).__name__, str(exc), flush=True)
            failures += 1
            if failures >= 5 or args.hours == 0:
                raise SystemExit(1)
        if time.monotonic() + args.interval > until:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
