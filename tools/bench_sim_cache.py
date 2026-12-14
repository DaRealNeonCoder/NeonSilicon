"""Time C=2 multicast or the full regression on a private Linux Verilator cache."""
import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
TEST = "tb/test_grid_multicast.py::test_grid_multicast[2]"
RTL = "rtl/mem/grid_multicast.sv"
FILES = (RTL, "tb/grid_sim.py", "tb/test_grid_multicast.py",
         "model/__init__.py", "model/grid_multicast.py")


def _versions(env, cwd):
    return dict(python=platform.python_version(), cocotb=version("cocotb"),
                pytest=version("pytest"), verilator=subprocess.check_output(
                    ["verilator", "--version"], env=env, cwd=cwd, text=True).strip())


def _disk(cache):
    return sum(p.stat().st_size for p in (cache / "neonsilicon").rglob("*") if p.is_file())


def _profile(events, stage):
    """Aggregate repeated invocations without merging distinct build keys."""
    groups = defaultdict(list)
    keys, misses = set(), Counter()
    for e in events:
        if not isinstance(e, dict):
            raise RuntimeError(f"{stage}: invalid simulation event")
        status, key, top = e.get("status"), e.get("key"), e.get("top")
        seconds, module = e.get("elapsed_s"), e.get("module")
        reason = e.get("bypass_reason")
        if (status not in ("hit", "miss", "bypass") or not isinstance(top, str) or not top
                or type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0
                or any(s is not None and not isinstance(s, str) for s in (reason, module))):
            raise RuntimeError(f"{stage}: invalid simulation event")
        if status != "bypass":
            if not isinstance(key, str) or not key:
                raise RuntimeError(f"{stage}: missing cache key")
            keys.add(key)
            if status == "miss":
                misses[key] += 1
        elif key is not None:
            raise RuntimeError(f"{stage}: unexpected key on bypass")
        groups[(module, top, key, reason)].append(e)
    if not keys:
        raise RuntimeError(f"{stage}: no eligible simulations")
    if stage == "cold" and misses != Counter(keys):
        raise RuntimeError("expected one cold miss per distinct key")
    if stage == "warm" and misses:
        raise RuntimeError("warm run did not reuse every cold cache entry")
    return groups


def _timings(cold, warm):
    if cold.keys() != warm.keys() or any(len(cold[k]) != len(warm[k]) for k in cold):
        raise RuntimeError("cold and warm simulation coverage differs")
    timings = []
    for k, events in cold.items():
        module, top, key, reason = k
        cold_s = sum(e["elapsed_s"] for e in events)
        warm_s = sum(e["elapsed_s"] for e in warm[k])
        timings.append(dict(module=module, top=top, key=key, bypass_reason=reason,
                            calls=len(events), cold_s=cold_s, warm_s=warm_s,
                            saved_s=cold_s - warm_s))
    return sorted(timings, key=lambda item: -item["warm_s"])


def _rankings(timings):
    for title, metric in (("Slowest warm simulations", "warm_s"), ("Most time saved", "saved_s")):
        print(title)
        ranked = sorted(timings, key=lambda row: -row[metric])
        for row in ranked[:3]:
            label = row["key"][:10] if row["key"] else row["bypass_reason"] or "bypass"
            print(f"  {row['top']} [{label}] x{row['calls']}  {row['warm_s']:.3f}s warm  "
                  f"{row['saved_s']:+.3f}s saved")


def measure_suite(work):
    cache = work / "cache"
    env = dict(os.environ, XDG_CACHE_HOME=str(cache), TMPDIR=str(work),
               SIM="verilator", CCACHE_DISABLE="1", PYTEST_ADDOPTS="")
    versions = _versions(env, ROOT)
    runs = []
    profiles = []
    (ROOT / "build").mkdir(exist_ok=True)
    for stage in ("cold", "warm"):
        log = ROOT / "build" / f"sim-suite-{stage}.log"
        trace = work / f"{stage}.jsonl"
        env["NEON_CACHE_TRACE"] = str(trace)
        print(f"{stage}: running make test SIM=verilator, log {log}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            start = perf_counter()
            result = subprocess.run(["make", "test", "SIM=verilator"], cwd=ROOT, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
            wall = perf_counter() - start
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        summary = next((s.strip() for s in reversed(lines) if re.search(r"\b[1-9]\d* passed\b", s)), None)
        if result.returncode or not summary:
            raise RuntimeError(f"{stage} test suite failed or missing pytest summary, see {log}")
        events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        counts = {name: int(n) for n, name in re.findall(
            r"(\d+) (passed|skipped|xfailed|xpassed|deselected)\b", summary)}
        if runs and counts != runs[0]["pytest_counts"]:
            raise RuntimeError("cold and warm pytest counts differ")
        profiles.append(_profile(events, stage))
        statuses = Counter(e["status"] for e in events)
        keys = {e["key"] for e in events if e["status"] != "bypass"}
        runs.append(dict(stage=stage, wall_s=wall, summary=summary, hits=statuses["hit"],
                         misses=statuses["miss"], bypasses=statuses["bypass"], unique_keys=len(keys),
                         pytest_counts=counts, simulations=events,
                         cache_bytes=_disk(cache), log=str(log.relative_to(ROOT))))
        print(f"{stage}: {summary}, {wall:.3f}s wall, {dict(statuses)}", flush=True)
    timings = _timings(*profiles)
    _rankings(timings)
    return dict(test="make test SIM=verilator", versions=versions, runs=runs, timings=timings,
                warm_speedup=runs[0]["wall_s"] / runs[1]["wall_s"])


def measure(work):
    for name in FILES:
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    cache = work / "cache"
    trace = work / "trace.jsonl"
    env = dict(os.environ, XDG_CACHE_HOME=str(cache), TMPDIR=str(work),
               NEON_CACHE_TRACE=str(trace), PYTHONPATH=str(work), SIM="verilator",
               CCACHE_DISABLE="1", PYTEST_ADDOPTS="")
    versions = _versions(env, work)
    runs = []
    for stage, expected in (("cold", "miss"), ("warm", "hit"), ("edited", "miss")):
        if stage == "edited":
            with (work / RTL).open("a", encoding="utf-8") as rtl:
                rtl.write("\n// Cache invalidation probe\n")
        start = perf_counter()
        result = subprocess.run(["python3", "-m", "pytest", "-q", TEST], cwd=work, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wall = perf_counter() - start
        if result.returncode:
            raise RuntimeError(f"{stage} pytest failed:\n{result.stdout}")
        events = trace.read_text(encoding="utf-8").splitlines()
        if len(events) != len(runs) + 1:
            raise RuntimeError(f"{stage}: expected one new simulation event")
        event = json.loads(events[-1])
        if event["status"] != expected or event["top"] != "grid_multicast" or not event["key"]:
            raise RuntimeError(f"{stage}: unexpected cache trace {event}")
        if runs and (event["key"] == runs[0]["key"]) != (stage == "warm"):
            raise RuntimeError(f"{stage}: unexpected cache key change")
        disk = _disk(cache)
        if event["bytes"] <= 0 or disk < event["bytes"]:
            raise RuntimeError(f"{stage}: missing cached executable")
        runs.append(dict(event, stage=stage, wall_s=wall, cache_bytes=disk))
        print(f"{stage}: {expected}, {wall:.3f}s wall, {disk} cached bytes", flush=True)
    return dict(test=TEST, versions=versions, runs=runs, warm_speedup=runs[0]["wall_s"] / runs[1]["wall_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="store_true", help="run make test twice in the current checkout")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.output:
        args.output = Path("build/sim-suite.json" if args.suite else "build/sim-cache.json")
    if os.getenv("CI") or os.getenv("NEON_CACHE") == "0":
        parser.error("cache benchmark unavailable under CI or NEON_CACHE=0")
    try:
        if args.output.exists() and any(args.output.samefile(ROOT / name) for name in FILES):
            parser.error("output must not overwrite a benchmark input")
        with TemporaryDirectory(prefix="neon-cache-", dir="/tmp") as temp:
            report = measure_suite(Path(temp)) if args.suite else measure(Path(temp))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
