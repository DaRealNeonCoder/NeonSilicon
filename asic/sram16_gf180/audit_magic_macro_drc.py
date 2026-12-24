"""Classify Magic DRC markers against placed SRAM macro LEF boundaries."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--def-file", type=Path, required=True)
    parser.add_argument("--lef", type=Path, required=True)
    parser.add_argument(
        "--master", default="gf180mcu_fd_ip_sram__sram64x8m8wm1"
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    def_text = args.def_file.read_text(errors="replace")
    unit_match = re.search(r"(?im)^\s*UNITS\s+DISTANCE\s+MICRONS\s+(\d+)", def_text)
    if unit_match is None:
        raise ValueError("DEF has no distance unit declaration")
    dbu_per_micron = int(unit_match.group(1))

    component_re = re.compile(
        r"(?im)^\s*-\s+(\S+)\s+(\S+)\s+"
        r"\+\s+(?:FIXED|PLACED|COVER)\s+"
        r"\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\w+)"
    )
    components = [
        (name, int(x) / dbu_per_micron, int(y) / dbu_per_micron, orient)
        for name, master, x, y, orient in component_re.findall(def_text)
        if master == args.master
    ]
    if not components:
        raise ValueError(f"No placed instances of {args.master} in DEF")

    lef_text = args.lef.read_text(errors="replace")
    macro_match = re.search(
        rf"(?ims)^\s*MACRO\s+{re.escape(args.master)}\b(.*?)^\s*END\s+"
        rf"{re.escape(args.master)}\b",
        lef_text,
    )
    if macro_match is None:
        raise ValueError(f"LEF has no MACRO {args.master}")
    size_match = re.search(
        r"(?im)^\s*SIZE\s+([\d.]+)\s+BY\s+([\d.]+)\s*;",
        macro_match.group(1),
    )
    if size_match is None:
        raise ValueError(f"LEF has no SIZE for {args.master}")
    width, height = map(float, size_match.groups())

    report_text = args.report.read_text(errors="replace")
    box_re = re.compile(
        r"(?m)^\s*([\d.]+)um\s+([\d.]+)um\s+"
        r"([\d.]+)um\s+([\d.]+)um\s*$"
    )
    boxes = [tuple(map(float, match)) for match in box_re.findall(report_text)]
    if not boxes:
        raise ValueError("No Magic DRC marker boxes found")

    contained: Counter[str] = Counter()
    outside = []
    for box in boxes:
        x1, y1, x2, y2 = box
        owners = []
        for name, x, y, orient in components:
            w, h = (width, height) if orient in {"N", "S", "FN", "FS"} else (height, width)
            if x <= x1 and x2 <= x + w and y <= y1 and y2 <= y + h:
                owners.append(name)
        if len(owners) == 1:
            contained[owners[0]] += 1
        else:
            outside.append({"bbox_um": box, "containing_macros": owners})

    result = {
        "report": str(args.report),
        "def": str(args.def_file),
        "lef": str(args.lef),
        "macro_master": args.master,
        "macro_instances": len(components),
        "marker_boxes": len(boxes),
        "fully_contained_marker_boxes": sum(contained.values()),
        "uncontained_or_ambiguous": outside,
        "markers_per_macro": dict(sorted(contained.items())),
        "classification": "all_inside_macro_bounds" if not outside else "review_required",
    }
    rendered = json.dumps(result, indent=2) + "\n"
    print(rendered, end="")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered)
    return 0 if not outside else 1


if __name__ == "__main__":
    raise SystemExit(main())
