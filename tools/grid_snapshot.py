"""Recompute the fixed 16- and 128-stream SRAM projection regression cases."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile

if __package__:
    from .study_grid import FIRST_SEED, Config, candidates, evaluate
else:
    from study_grid import FIRST_SEED, Config, candidates, evaluate


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs" / "frontier-example.json"
SOURCES = tuple(ROOT / "tools" / name for name in (
    "grid_snapshot.py", "study_grid.py", "grid_perf.py", "neon_cost.py", "perf_sim.py",
))


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # Source archives can still be identified by their hashes.


def snapshot() -> dict:
    config = Config(context=2048, ghz=1.5, seeds=5, streams=(16, 128))
    rows = [evaluate(config, candidate) for candidate in candidates(config)]
    if len(rows) != 8 or None in rows:
        raise ValueError("expected eight feasible fixed SRAM designs")
    rows.sort(key=lambda r: (-r["aggregate_tps"], r["usd"], r["rtl"]["ENGINES"]))

    # The original neonExplore schema uses streams=null for multi-batch runs.
    inputs = dict(context=config.context, minimum=0, max_tiles=256, ghz=config.ghz,
                  seeds=config.seeds, streams=None, dense=False, resize=False,
                  scenario=config.scenario, max_area=None, max_sram=None, max_usd=None,
                  max_watts=None, other_watts=None, pj_per_byte=None)
    status = _git("status", "--porcelain")
    return dict(kind="SRAM analytical projections", inputs=inputs, rank="aggregate_tps",
                first_seed=FIRST_SEED, unplaced_asap7_ps={}, results=rows,
                global_asap7={}, routed_asap7={}, winner_elaborated=False,
                revision=_git("rev-parse", "HEAD"), dirty=None if status is None else bool(status),
                python=platform.python_version(),
                sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in SOURCES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "grid-snapshot.json")
    output = parser.parse_args().output
    try:
        for protected in (BASELINE, *SOURCES):
            if (output.resolve() == protected.resolve()
                    or (output.exists() and protected.exists() and output.samefile(protected))):
                raise ValueError("output cannot overwrite the baseline or model sources")
        payload = json.dumps(snapshot(), indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = NamedTemporaryFile(dir=output.parent, delete=False)
        staging = Path(temp.name)
        try:
            with temp:
                temp.write(payload.encode("utf-8"))
            staging.replace(output)
        finally:
            staging.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
