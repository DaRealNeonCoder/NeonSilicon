"""Time one C=2 multicast regression on a private Linux Verilator cache."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
TEST = "tb/test_grid_multicast.py::test_grid_multicast[2]"
RTL = "rtl/mem/grid_multicast.sv"
FILES = (RTL, "tb/grid_sim.py", "tb/test_grid_multicast.py",
         "model/__init__.py", "model/grid_multicast.py")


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
    versions = dict(python=platform.python_version(), cocotb=version("cocotb"),
                    pytest=version("pytest"), verilator=subprocess.check_output(
                        ["verilator", "--version"], env=env, cwd=work, text=True).strip())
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
        disk = sum(p.stat().st_size for p in (cache / "neonsilicon").rglob("*") if p.is_file())
        if event["bytes"] <= 0 or disk < event["bytes"]:
            raise RuntimeError(f"{stage}: missing cached executable")
        runs.append(dict(event, stage=stage, wall_s=wall, cache_bytes=disk))
        print(f"{stage}: {expected}, {wall:.3f}s wall, {disk} cached bytes", flush=True)
    return dict(test=TEST, versions=versions, runs=runs, warm_speedup=runs[0]["wall_s"] / runs[1]["wall_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/sim-cache.json"))
    args = parser.parse_args()
    if os.getenv("CI") or os.getenv("NEON_CACHE") == "0":
        parser.error("cache benchmark unavailable under CI or NEON_CACHE=0")
    try:
        if args.output.exists() and any(args.output.samefile(ROOT / name) for name in FILES):
            parser.error("output must not overwrite a benchmark input")
        with TemporaryDirectory(prefix="neon-cache-", dir="/tmp") as temp:
            report = measure(Path(temp))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
