"""Inspect the tail of LibreLane queue logs without loading entire runs."""
import argparse
import json
from pathlib import Path
import re
import time


def buffer_progress(text):
    """Report the last complete row of the latest OpenROAD buffer table."""
    header = re.compile(r"Iter\s*\|\s*Area\s*\|\s*Removed\s*\|\s*Inserted\s*\|\s*Pins\s+"
                        r"\|\s*\|\s*Buffers\s*\|\s*Buffers\s*\|\s*Remaining")
    tables = list(header.finditer(text))
    if not tables:
        return None
    row = re.compile(r"\s*(\d+)\s*\|\s*([+-]?\d+(?:\.\d+)?)%\s*\|\s*(\d+)"
                     r"\s*\|\s*(\d+)\s*\|\s*(\d+)\s*")
    latest = total = None
    for line in text[tables[-1].end():].splitlines(keepends=True):
        if not line.endswith(("\r", "\n")):
            break
        if not line.strip().strip("-"):
            continue
        match = row.fullmatch(line)
        if not match:
            break
        iteration, area, removed, inserted, remaining = match.groups()
        if int(iteration) == 0:
            total = int(remaining)
        latest = dict(iteration=int(iteration), area_change_pct=float(area),
                      removed=int(removed), inserted=int(inserted),
                      pins_remaining=int(remaining), pins_initial=total)
        if total and int(remaining) <= total:
            latest["pins_processed_pct"] = round(100 * (total - int(remaining)) / total, 2)
    return latest


def odb_progress(text):
    """Return only the most recent milestone, avoiding counts from earlier imports."""
    rows = re.findall(r"\[INFO ODB-(0094|0097)\][ \t]+Created[ \t]+(\d+)[ \t]+"
                      r"(Insts|Nets)[ \t]*\r?\n", text)
    if rows:
        code, count, kind = rows[-1]
        return dict(message="ODB-" + code, count=int(count),
                    objects="instances" if kind == "Insts" else "nets")


def inspect_log(log, limit=2**20):
    with log.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - limit))
        data = stream.read(limit)
    if size > limit:
        data = data.partition(b"\n")[2]
    text = re.sub(r"\x1b\[[0-9;]*m", "", data.decode(errors="replace"))
    marker = log.with_suffix(".exit")
    code = None
    if marker.is_file() and marker.stat().st_mtime_ns >= log.stat().st_mtime_ns:
        value = marker.read_text().strip()
        if re.fullmatch(r"-?\d+", value):
            code = int(value)
    state = "unknown" if code is None else ("failed" if code else "exited_zero")
    abc = list(re.finditer(r"ERROR:\s+ABC:\s+execution of script", text))
    child = None
    reason = None
    if abc:
        start = abc[-1].start()
        match = re.search(r"return code\s+(-?\d+)", text[start:start + 512])
        child = int(match[1]) if match else None
        killed = "ABC: Killed" in text[max(0, start - 512):start]
        reason = "abc_killed" if killed else "abc_script_failed"
    elif re.search(r"Error:\s*out of memory\b", text, re.I):
        reason = "out_of_memory"
    elif "LibreLane will now quit" in text:
        reason = "flow_error"
    if reason and state == "exited_zero":
        state = "conflicting_evidence"
    return dict(log=str(log), size_bytes=size, truncated=size > limit,
                log_age_s=max(0, int(time.time() - log.stat().st_mtime)),
                last_buffer_progress=buffer_progress(text),
                last_odb_progress=odb_progress(text),
                state=state, driver_exit=code, diagnostic=reason, abc_exit=child)


def placement_progress(log):
    with log.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 2**20))
        text = stream.read(2**20).decode(errors="replace")
    rows = re.findall(r"\[INFO GPL-0101\]\s+Iter:\s*(\d+),\s*overflow:\s*([\d.]+),"
                      r"[^\n]*?HPWL:\s*(\d+)\s*(?=\n)", text)
    if rows:
        iteration, overflow, hpwl = rows[-1]
        return dict(iteration=int(iteration), overflow=float(overflow), hpwl=int(hpwl),
                    evidence=str(log), log_age_s=max(0, int(time.time() - log.stat().st_mtime)))


def stage_snapshot(run):
    """Read completed LibreLane state snapshots, including interrupted runs."""
    steps = sorted((p for p in run.iterdir() if p.is_dir() and re.match(r"^\d+-", p.name)),
                   key=lambda p: (int(p.name.split("-", 1)[0]), p.name))
    result = dict(run=str(run), latest_step=steps[-1].name if steps else None,
                  last_completed=None, metrics={}, unreadable=[], benchmark_verified=False)
    if steps:
        log = steps[-1] / "openroad-globalplacement.log"
        if log.is_file():
            result["placement"] = placement_progress(log)
    keys = ("design__instance__count", "design__instance__area", "design__core__area",
            "timing__setup__ws", "timing__hold__ws", "design__max_slew_violation__count",
            "design__max_cap_violation__count", "route__drc_errors")
    for step in reversed(steps):
        path = step / "state_out.json"
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            metrics = state["metrics"]
            if not isinstance(metrics, dict):
                raise ValueError("invalid metrics")
        except FileNotFoundError:
            continue
        except (ValueError, KeyError, TypeError, OSError):
            result["unreadable"].append(step.name)
            continue
        result.update(last_completed=step.name, evidence=str(path),
                      metrics={k: metrics[k] for k in keys if k in metrics})
        break
    return result


def compare_snapshots(before, after):
    """Compare matching paths only. Keep retries with new run tags separate."""
    def index(rows):
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected a nonempty snapshot array")
        result = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("invalid snapshot row")
            key = row.get("run") or row.get("log")
            if not isinstance(key, str) or not key or key in result:
                raise ValueError("missing or duplicate snapshot path")
            result[key] = row
        return result

    old, new = index(before), index(after)
    changes = {}
    for path in sorted(old.keys() & new.keys()):
        a, b = old[path], new[path]
        fields = ("latest_step", "last_completed", "state", "driver_exit", "diagnostic",
                  "size_bytes", "last_buffer_progress", "last_odb_progress")
        diff = {k: [a.get(k), b.get(k)] for k in fields if a.get(k) != b.get(k)}
        for section, keys in (("metrics", None), ("placement", ("iteration", "overflow", "hpwl"))):
            left, right = a.get(section) or {}, b.get(section) or {}
            if not isinstance(left, dict) or not isinstance(right, dict):
                raise ValueError(f"invalid {section} for {path}")
            for key in keys or sorted(left.keys() | right.keys()):
                if left.get(key) != right.get(key):
                    diff[f"{section}.{key}"] = [left.get(key), right.get(key)]
        changes[path] = diff
    return dict(added=sorted(new.keys() - old.keys()), removed=sorted(old.keys() - new.keys()),
                changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Compare two saved JSON reports in time order")
    parser.add_argument("logs", type=Path, nargs="+", help="Queue logs or LibreLane run directories")
    args = parser.parse_args()
    try:
        if args.compare:
            if len(args.logs) != 2:
                parser.error("--compare requires two reports")
            print(json.dumps(compare_snapshots(*(json.loads(p.read_text(encoding="utf-8-sig"))
                                                 for p in args.logs)), indent=2))
            return
        print(json.dumps([stage_snapshot(p) if p.is_dir() else inspect_log(p)
                          for p in args.logs], indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
