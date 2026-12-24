"""Summarize OpenROAD detailed routing attempts without changing their files."""
import argparse
import json
from pathlib import Path
import re
import time


def progress(text):
    completed = []
    current = percent = selected = retained = None
    peak = 0.0
    error = marker = None
    for line in text.splitlines():
        if m := re.search(r"NEON_ECO_NETS changed=(\d+) retained=(\d+)", line):
            selected, retained = map(int, m.groups())
        if m := re.search(r"DRT-0195\] Start (\d+)\w+ (.+) iteration", line):
            current = int(m[1])
            percent = None
        elif m := re.search(r"Completing (\d+)% with \d+ violations", line):
            percent = int(m[1])
        elif m := re.search(r"DRT-0199\]\s+Number of violations = (\d+)", line):
            completed.append(dict(iteration=current, violations=int(m[1])))
            current = percent = None
        if m := re.search(r"(?:peak|memory) = ([\d.]+) \(MB\)", line):
            peak = max(peak, float(m[1]))
        if line.startswith(("[ERROR ", "Error:", "Fatal:", "Segmentation fault")):
            error = line
        if line in ("NEON_GLOBAL_DONE", "NEON_REPLAY_DONE"):
            marker = line
    counts = [r["violations"] for r in completed]
    since = len(counts) - 1 - counts.index(min(counts)) if counts else 0
    state = "incomplete"
    if error:
        state = "error"
    elif marker == "NEON_GLOBAL_DONE":
        state = "global only"
    elif marker == "NEON_REPLAY_DONE":
        state = "routing finished"
    elif counts and min(counts) > 0 and since >= 3:
        state = "plateau"
    return dict(state=state, selected=selected, retained=retained, iteration=current,
                percent=percent, last=counts[-1] if counts else None,
                best=min(counts, default=None), iterations_without_improvement=since,
                peak_mb=peak or None, error=error, history=completed)


def local_writers(log, proc=Path("/proc")):
    """neon_replay redirects the child's stdout directly to openroad.log."""
    if not (proc / "self").is_dir():
        raise ValueError("--check-local requires Linux procfs on the routing host")
    writers = []
    for pid in proc.glob("[0-9]*"):
        try:
            if (pid / "fd/1").samefile(log):
                writers.append(int(pid.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return sorted(writers)


def snapshot(directory, check_local=False):
    log = directory / "openroad.log"
    if not log.exists() and (directory / "replay.tcl").is_file():
        result = progress("")
        result.update(directory=str(directory), state="not started", log_age_s=None)
        return result
    result = progress(log.read_text(errors="replace"))
    result.update(directory=str(directory), log_age_s=max(0, int(time.time() - log.stat().st_mtime)))
    process = directory / "process.json"
    if process.is_file() and process.stat().st_mtime_ns >= log.stat().st_mtime_ns:
        record = json.loads(process.read_text())
        result.update(returncode=record["returncode"], wall_s=record["wall_s"])
        if record["returncode"] != 0 or result["state"] not in ("routing finished", "global only"):
            result.update(state="error", error=result["error"] or "process exited without a successful replay")
    if check_local and result["state"] in ("incomplete", "plateau"):
        result["local_writer_pids"] = local_writers(log)
        if not result["local_writer_pids"]:
            result["state"] = "no local writer"
    audit = directory / "audit.json"
    if audit.is_file() and audit.stat().st_mtime_ns >= log.stat().st_mtime_ns:
        record = json.loads(audit.read_text())
        if record.get("detailed") and result["state"] == "routing finished":
            result["outside_selection"] = len(record["changed_outside_selection"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check-local", action="store_true",
                        help="Check visible stdout writers on the Linux replay host")
    args = parser.parse_args()
    try:
        results = [snapshot(d, args.check_local) for d in args.directories]
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("Run                     State               Nets   Iter   Step %   Last   Best   Log age")
        for row in results:
            values = [row[k] for k in ("selected", "iteration", "percent", "last", "best")]
            fields = [str(v) if v is not None else "-" for v in values]
            age = "-" if row["log_age_s"] is None else f"{row['log_age_s']}s"
            print(f"{Path(row['directory']).name:23} {row['state']:17} {fields[0]:>6} {fields[1]:>6}"
                  f" {fields[2]:>8} {fields[3]:>6} {fields[4]:>6} {age:>9}")
            if row["error"]:
                print("  " + row["error"])


if __name__ == "__main__":
    main()
