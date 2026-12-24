"""Resolve local Ciel and pinned ASAP7 views. Never install or modify a PDK."""
import argparse
import hashlib
import json
import os
from pathlib import Path

PROFILES = {
    "sky130A": ("sky130", "sky130_fd_sc_hd",
                ("ss_100C_1v60", "tt_025C_1v80", "ff_n40C_1v95"), "macros/run_drc_full.lydrc"),
    "gf180mcuD": ("gf180mcu", "gf180mcu_fd_sc_mcu9t5v0",
                  ("ss_125C_4v50", "tt_025C_5v00", "ff_n40C_5v50"), "tech/drc/gf180mcu.drc"),
    "ihp-sg13g2": ("ihp-sg13g2", "sg13g2_stdcell",
                   ("slow_1p08V_125C", "typ_1p20V_25C", "fast_1p32V_m40C"), "tech/drc/ihp-sg13g2.drc"),
}


def locate(name, root=None):
    if root is not None:
        return Path(root).expanduser().resolve()
    if name == "asap7":
        cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
        return (cache / "neonsilicon/asap7-b0352f38").resolve()
    base = Path(os.getenv("PDK_ROOT", Path.home() / ".ciel")).expanduser()
    if (base / name).is_dir():
        return (base / name).resolve()
    matches = sorted(base.glob(f"ciel/{PROFILES[name][0]}/versions/*/{name}"))
    if len(matches) != 1:
        raise ValueError(f"{name}: found {len(matches)} versions, specify --root")
    return matches[0].resolve()


def resolve(name, root=None, check_hashes=True):
    base = locate(name, root)
    problems = []

    def check(path, expected=None):
        if not path.is_file() or not path.stat().st_size:
            problems.append(f"missing or empty: {path}")
        elif expected and check_hashes:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    problems.append(f"checksum mismatch: {path}")
        return str(path)

    if name == "asap7":
        sc = "asap7sc7p5t"
        libs = {k: [] for k in ("SS", "TT", "FF")}
        lefs = []
        libdir = Path(os.environ.get("ASAP7_DIR", base)) if root is None else base
        manifest = Path(__file__).with_name("asap7_assets.sha256")
        for line in manifest.read_text().splitlines():
            digest, rel = line.split()
            directory = libdir if rel.startswith("lib/") else base
            path = directory / Path(rel).name.removesuffix(".gz")
            check(path, digest)
            if path.suffix == ".lef":
                lefs.append(str(path))
            if path.suffix == ".lib":
                for corner in libs:
                    if f"_{corner}_" in path.name:
                        libs[corner].append(str(path))
        decks = dict(magic=None, klayout=None)
    else:
        _, sc, corners, deck = PROFILES[name]
        cells = base / "libs.ref" / sc
        sep = "_" if name == "ihp-sg13g2" else "__"
        libs = {k: [check(cells / "lib" / f"{sc}{sep}{k}.lib")] for k in corners}
        lefs = [check(cells / "lef" / f"{sc}.lef")]
        decks = dict(magic=base / "libs.tech/magic" / f"{name}.magicrc",
                     klayout=base / "libs.tech/klayout" / deck)
        decks = {k: str(p) if p.is_file() and p.stat().st_size else None for k, p in decks.items()}
    return dict(pdk=name, root=str(base), library=sc, liberty=libs, lef=lefs,
                verification_files=decks, problems=problems)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdk", choices=[*PROFILES, "asap7"])
    p.add_argument("--root", type=Path, help="exact PDK or flat ASAP7 asset directory")
    p.add_argument("--require", action="append", choices=("magic", "klayout"), default=[])
    args = p.parse_args()
    try:
        data = resolve(args.pdk, args.root)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    for key in args.require:
        if not data["verification_files"][key]:
            data["problems"].append(f"{key} verification file unavailable")
    print(json.dumps(data, indent=2))
    return int(bool(data["problems"]))


if __name__ == "__main__":
    raise SystemExit(main())
