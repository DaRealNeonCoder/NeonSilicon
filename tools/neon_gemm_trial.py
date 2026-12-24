"""Run an isolated LibreLane synthesis experiment with SAT resource sharing disabled."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def run_measured(command, out):
    """Keep child resource evidence separate from the immutable trial inputs."""
    if not sys.platform.startswith("linux"):
        return subprocess.call(command, cwd=out)
    import resource
    events = Path("/sys/fs/cgroup/memory.events")

    def counters():
        try:
            return {key: int(value) for key, value in
                    (line.split() for line in events.read_text().splitlines())}
        except (OSError, ValueError):
            return {}

    before = counters()
    start = time.monotonic()
    code = subprocess.call(command, cwd=out)
    after = counters()
    report = dict(driver_exit=code, elapsed_s=time.monotonic() - start,
                  address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
                  child_maxrss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  platform=sys.platform,
                  cgroup_event_delta={k: after[k] - before[k] for k in before.keys() & after.keys()})
    (out / "resources.json").write_text(json.dumps(report, indent=2))
    return code


def patch(source, fast_map=False):
    edits = [
        ("    booth=False,", "    share_resources=True,\n    booth=False,"),
        ('    d.run_pass("share")  # Share logic across the design',
         '    if share_resources:\n        d.run_pass("share")\n'
         '    else:\n        print("NEON_SKIP_SAT_SHARE", flush=True)'),
        ('        booth=config["SYNTH_MUL_BOOTH"],',
         '        share_resources=config["SYNTH_SHARE_RESOURCES"],\n'
         '        booth=config["SYNTH_MUL_BOOTH"],'),
    ]
    if fast_map:
        edits.append(('            "-script",\n            abc_script,',
                      '            "-fast",'))
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f"unexpected LibreLane source at {before!r}")
        source = source.replace(before, after)
    compile(source, "synthesize.py", "exec")
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdk", choices=["gf180mcuD", "ihp-sg13g2", "sky130A"])
    p.add_argument("--source", type=Path, required=True, help="LibreLane source checkout")
    p.add_argument("--pdk-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--fast-map", action="store_true", help="Use Yosys ABC -fast for library mapping")
    p.add_argument("--light-placement", action="store_true",
                   help="Disable timing and routability optimization during global placement")
    args = p.parse_args()
    out = args.out.resolve()
    if not (args.pdk_root / args.pdk / "libs.ref").is_dir():
        p.error("missing PDK views")
    rtl = Path("rtl/mx/mxdot_gemm_tile.sv")
    config = Path("asic/mxdot_gemm_tile/config.json")
    script = Path("librelane/scripts/pyosys/synthesize.py")
    source = (args.source / script).read_text()
    changed = patch(source, args.fast_map)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(args.source / "librelane", out / "librelane",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (out / script).write_text(changed)
    for rel in [rtl, config]:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.repo / rel, out / rel)
    opts = ["SYNTH_SHARE_RESOURCES=false", "RUN_POST_CTS_RESIZER_TIMING=false",
            "RUN_POST_GRT_RESIZER_TIMING=false", "MAX_TRANSITION_CONSTRAINT=3", "DRT_THREADS=1"]
    if args.light_placement:
        opts.extend(["PL_TIMING_DRIVEN=false", "PL_ROUTABILITY_DRIVEN=false"])
    command = [sys.executable, "-m", "librelane", "--manual-pdk", "--pdk-root",
               str(args.pdk_root.resolve()), "-p", args.pdk, "-j", "1", "--run-tag",
               "gemm_no_sat_share", *[item for opt in opts for item in ("-c", opt)], str(config)]
    hashes = {str(rel): hashlib.sha256((out / rel).read_bytes()).hexdigest()
              for rel in [rtl, config, script]}
    record = dict(command=command, sha256=hashes, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  experiment="skip_sat_share_fast_map" if args.fast_map else "skip_sat_share",
                  light_placement=args.light_placement, benchmark_verified=False)
    (out / "trial.json").write_text(json.dumps(record, indent=2))
    subprocess.run([sys.executable, "-c",
                    "from librelane.common import get_script_dir; from pathlib import Path; "
                    "assert Path(get_script_dir()).resolve()==Path('librelane/scripts').resolve()"],
                   cwd=out, check=True)
    return run_measured(command, out)


if __name__ == "__main__":
    raise SystemExit(main())
