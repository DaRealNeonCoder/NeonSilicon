"""Run inside Colab on a completed LibreLane step before the runtime expires."""
import argparse
import json
from pathlib import Path
import subprocess


def inputs(root, state):
    root = root.resolve()
    files = set()

    def add(path):
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"expected file {path}")
        files.add(str(path.relative_to(root)))

    def visit(value):
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str) and value:
            add(root / value)

    data = json.loads(state.read_text())
    if not data.get("odb") or not data.get("sdc"):
        raise ValueError("missing ODB or SDC")
    add(state)
    for config in (state.with_name("config.json"), state.parent.parent / "resolved.json"):
        if config.is_file():
            add(config)
    for key, value in data.items():
        if key != "metrics":
            visit(value)
    for pattern in ("trial.json", "asic/*/config.json", "rtl/**/*.sv",
                    "librelane/scripts/pyosys/synthesize.py"):
        for path in root.glob(pattern):
            add(path)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    names = inputs(args.trial, args.state)
    dest = args.output.resolve()
    dest.mkdir(exist_ok=False)
    subprocess.run(["bash", "-o", "pipefail", "-c",
                    'tar -cf - -- "$@" | gzip -1 | split -b 24M - "$DEST/part-"',
                    "pack", *names], cwd=args.trial, env={"DEST": str(dest), "PATH": "/usr/bin:/bin"},
                   check=True)
    with (dest / "manifest.tmp").open("wb") as stream:
        subprocess.run(["sha256sum", *sorted(p.name for p in dest.glob("part-*"))],
                       cwd=dest, stdout=stream, check=True)
    (dest / "manifest.tmp").rename(dest / "manifest")


if __name__ == "__main__":
    main()
