"""Coverage closure pipeline: merge Verilator .dat files, parse LCOV .info, report holes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Iterable

MEASUREMENT_KIND = "rtl_coverage"
_TOGGLE_RE = re.compile(r":(?:0->1|1->0)$")
_USER_PREFIXES = ("user:", "cover:", "assert:", "assertion:")
_DAT_LINE_RE = re.compile(r"^C\s+'(.*)'\s+(\d+)\s*$")


def _pct(hit: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(100.0 * hit / total, 2)


def _metric(hit: int, total: int) -> dict[str, Any]:
    return {"hit": int(hit), "total": int(total), "pct": _pct(hit, total)}


def compress_line_ranges(lines: Iterable[int]) -> list[str]:
    """Collapse sorted/unsorted line numbers into compact ranges like ['5-7', '12']."""
    ordered = sorted(set(int(x) for x in lines))
    if not ordered:
        return []
    ranges: list[str] = []
    start = prev = ordered[0]
    for line in ordered[1:]:
        if line == prev + 1:
            prev = line
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = line
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ranges


def _normalize_path(raw_path: str, repo_root: Path | None = None) -> str:
    text = raw_path.strip()
    if not text:
        return text
    if repo_root is not None:
        try:
            rel = Path(text).resolve().relative_to(repo_root.resolve())
            return rel.as_posix()
        except (OSError, ValueError):
            pass
    return Path(text).as_posix()


def parse_lcov_info(source: str | Path, *, repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Parse an LCOV .info file (or raw text) into per-file coverage records."""
    text = source.read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def _new_record(sf_path: str) -> dict[str, Any]:
        norm = _normalize_path(sf_path, repo_root)
        return {
            "file": norm,
            "raw_file": sf_path,
            "module": Path(norm).stem or norm,
            "line_hits": {},
            "branches": [],
            "toggles": [],
            "users": [],
        }

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("SF:"):
            if current is not None:
                records.append(current)
            current = _new_record(line[3:].strip())
        elif line == "end_of_record":
            if current is not None:
                records.append(current)
                current = None
        elif current is None:
            continue
        elif line.startswith("DA:"):
            parts = line[3:].split(",")
            if len(parts) < 2:
                continue
            try:
                lineno = int(parts[0])
                hits = int(parts[1])
            except ValueError:
                continue
            current["line_hits"][lineno] = current["line_hits"].get(lineno, 0) + hits
        elif line.startswith("BRDA:"):
            parts = line[5:].split(",")
            if len(parts) < 4:
                continue
            try:
                lineno = int(parts[0])
            except ValueError:
                continue
            block = parts[1].strip()
            # Branch labels may contain commas in rare cases; hits is always the last field.
            raw_hits = parts[-1].strip()
            label = ",".join(parts[2:-1]).strip()
            hits = 0 if raw_hits == "-" else int(raw_hits)
            if _TOGGLE_RE.search(label):
                current["toggles"].append({"line": lineno, "signal": label, "hits": hits})
            elif label.lower().startswith(_USER_PREFIXES):
                current["users"].append({"line": lineno, "label": label, "hits": hits})
            else:
                current["branches"].append({
                    "line": lineno,
                    "block": block,
                    "label": label,
                    "hits": hits,
                })

    if current is not None:
        records.append(current)
    return records


def parse_verilator_dat(source: str | Path, *, repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Parse Verilator SystemC::Coverage-3 .dat data into per-file metadata and points."""
    text = source.read_text(encoding="utf-8", errors="replace") if isinstance(source, Path) else str(source)
    by_file: dict[str, dict[str, Any]] = {}

    for raw_line in text.splitlines():
        match = _DAT_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        payload, count_str = match.group(1), match.group(2)
        hits = int(count_str)
        fields: dict[str, str] = {}
        for token in payload.split("\x01"):
            if not token or "\x02" not in token:
                continue
            key, value = token.split("\x02", 1)
            fields[key] = value
        raw_file = fields.get("f", "")
        if not raw_file:
            continue
        norm = _normalize_path(raw_file, repo_root)
        entry = by_file.setdefault(norm, {
            "file": norm,
            "module": Path(norm).stem or norm,
            "hierarchies": set(),
            "lines": [],
            "branches": [],
            "toggles": [],
            "users": [],
        })
        hier = fields.get("h", "").strip()
        if hier:
            entry["hierarchies"].add(hier)
            top_mod = hier.split(".")[-1]
            if top_mod:
                entry["module"] = top_mod
        try:
            lineno = int(fields.get("l", "0"))
        except ValueError:
            lineno = 0
        cov_type = fields.get("t", "").strip().lower()
        page = fields.get("page", "").strip().lower()
        comment = fields.get("o", "").strip() or fields.get("c", "").strip()

        if cov_type == "toggle" or page.startswith("v_toggle/"):
            entry["toggles"].append({"line": lineno, "signal": comment or f"line_{lineno}", "hits": hits})
        elif cov_type in ("user", "cover", "assert", "assertion") or page.startswith("v_user/"):
            entry["users"].append({"line": lineno, "label": comment or page or f"line_{lineno}", "hits": hits})
        elif cov_type in ("branch", "expr", "fsm_state", "fsm_arc") or page.startswith("v_branch/"):
            entry["branches"].append({"line": lineno, "label": comment or cov_type, "hits": hits})
        elif cov_type == "line" or page.startswith("v_line/"):
            entry["lines"].append({"line": lineno, "label": comment, "hits": hits})

    for entry in by_file.values():
        entry["hierarchies"] = sorted(entry["hierarchies"])
    return by_file


def discover_dat_files(inputs: Iterable[Path]) -> list[Path]:
    """Expand files and directories into a sorted, deduplicated list of .dat paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for item in inputs:
        path = Path(item)
        candidates = sorted(path.glob("*.dat")) if path.is_dir() else [path]
        for candidate in candidates:
            resolved = candidate.resolve()
            if candidate.is_file() and resolved not in seen:
                seen.add(resolved)
                found.append(candidate)
    return found


def merge_coverage(
    raw_dats: Iterable[Path],
    merged_dat: Path,
    merged_info: Path,
    *,
    verilator_coverage_bin: str = "verilator_coverage",
) -> tuple[Path, Path]:
    """Merge raw Verilator .dat files into a combined .dat and LCOV .info file."""
    dat_list = [Path(p) for p in raw_dats]
    if not dat_list:
        raise ValueError("No raw .dat coverage files provided to merge.")
    missing = [str(p) for p in dat_list if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Coverage input file(s) not found: {', '.join(missing)}")

    merged_dat = Path(merged_dat)
    merged_info = Path(merged_info)
    merged_dat.parent.mkdir(parents=True, exist_ok=True)
    merged_info.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        verilator_coverage_bin,
        "--write", str(merged_dat),
        "--write-info", str(merged_info),
        *[str(p) for p in dat_list],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"verilator_coverage failed (exit {proc.returncode}): {detail}")
    return merged_dat, merged_info


def build_coverage_summary(
    lcov_records: list[dict[str, Any]],
    *,
    dat_records: dict[str, dict[str, Any]] | None = None,
    inputs: Iterable[str | Path] = (),
    artifacts: dict[str, str | None] | None = None,
    min_line_pct: float | None = None,
    min_branch_pct: float | None = None,
    min_toggle_pct: float | None = None,
    min_user_pct: float | None = None,
    min_hits: int = 1,
) -> dict[str, Any]:
    """Build structured coverage_summary.json payload from parsed LCOV and optional .dat data."""
    dat_map = dat_records or {}
    merged_by_file: dict[str, dict[str, Any]] = {}

    for rec in lcov_records:
        file_key = rec["file"]
        entry = merged_by_file.setdefault(file_key, {
            "file": file_key,
            "module": rec.get("module") or Path(file_key).stem or file_key,
            "line_hits": {},
            "branches": [],
            "toggles": [],
            "users": [],
        })
        for lineno, hits in rec.get("line_hits", {}).items():
            entry["line_hits"][int(lineno)] = entry["line_hits"].get(int(lineno), 0) + int(hits)
        entry["branches"].extend(rec.get("branches", []))
        entry["toggles"].extend(rec.get("toggles", []))
        entry["users"].extend(rec.get("users", []))

    for file_key, dat_entry in dat_map.items():
        entry = merged_by_file.setdefault(file_key, {
            "file": file_key,
            "module": dat_entry.get("module") or Path(file_key).stem or file_key,
            "line_hits": {},
            "branches": [],
            "toggles": [],
            "users": [],
        })
        if dat_entry.get("module"):
            entry["module"] = dat_entry["module"]
        # Enrich user/assertion coverpoints from .dat if LCOV didn't carry them.
        if dat_entry.get("users") and not entry["users"]:
            entry["users"].extend(dat_entry["users"])
        if dat_entry.get("lines") and not entry["line_hits"]:
            for pt in dat_entry["lines"]:
                ln = int(pt["line"])
                entry["line_hits"][ln] = entry["line_hits"].get(ln, 0) + int(pt["hits"])
        if dat_entry.get("toggles") and not entry["toggles"]:
            entry["toggles"].extend(dat_entry["toggles"])
        if dat_entry.get("branches") and not entry["branches"]:
            entry["branches"].extend(dat_entry["branches"])

    modules_out: list[dict[str, Any]] = []
    totals_acc = defaultdict(lambda: [0, 0])  # metric -> [hit, total]

    uncovered_lines_flat: list[dict[str, Any]] = []
    uncovered_branches_flat: list[dict[str, Any]] = []
    uncovered_toggles_flat: list[dict[str, Any]] = []
    uncovered_user_flat: list[dict[str, Any]] = []

    for file_key in sorted(merged_by_file):
        entry = merged_by_file[file_key]
        mod_name = entry["module"]
        line_hits: dict[int, int] = entry["line_hits"]

        line_total = len(line_hits)
        line_hit = sum(1 for h in line_hits.values() if h >= min_hits)
        uncov_lines = sorted(ln for ln, h in line_hits.items() if h < min_hits)
        uncov_ranges = compress_line_ranges(uncov_lines)

        branches = entry["branches"]
        branch_total = len(branches)
        branch_hit = sum(1 for b in branches if b["hits"] >= min_hits)
        uncov_branches = [
            {"line": int(b["line"]), "label": str(b["label"])}
            for b in sorted(branches, key=lambda x: (int(x["line"]), str(x["label"])))
            if b["hits"] < min_hits
        ]

        toggles = entry["toggles"]
        toggle_total = len(toggles)
        toggle_hit = sum(1 for t in toggles if t["hits"] >= min_hits)
        uncov_toggles = [
            {"line": int(t["line"]), "signal": str(t["signal"])}
            for t in sorted(toggles, key=lambda x: (int(x["line"]), str(x["signal"])))
            if t["hits"] < min_hits
        ]

        users = entry["users"]
        user_total = len(users)
        user_hit = sum(1 for u in users if u["hits"] >= min_hits)
        uncov_users = [
            {"line": int(u["line"]), "label": str(u["label"])}
            for u in sorted(users, key=lambda x: (int(x["line"]), str(x["label"])))
            if u["hits"] < min_hits
        ]

        totals_acc["line"][0] += line_hit
        totals_acc["line"][1] += line_total
        totals_acc["branch"][0] += branch_hit
        totals_acc["branch"][1] += branch_total
        totals_acc["toggle"][0] += toggle_hit
        totals_acc["toggle"][1] += toggle_total
        totals_acc["user"][0] += user_hit
        totals_acc["user"][1] += user_total

        line_m = _metric(line_hit, line_total)
        branch_m = _metric(branch_hit, branch_total)
        toggle_m = _metric(toggle_hit, toggle_total)
        user_m = _metric(user_hit, user_total)

        modules_out.append({
            "module": mod_name,
            "file": file_key,
            "line": line_m,
            "branch": branch_m,
            "toggle": toggle_m,
            "user": user_m,
            "uncovered_lines": uncov_lines,
            "uncovered_line_ranges": uncov_ranges,
            "uncovered_branches": uncov_branches,
            "uncovered_toggles": uncov_toggles,
            "uncovered_user": uncov_users,
            "line_hits": {str(ln): int(line_hits[ln]) for ln in sorted(line_hits)},
        })

        if uncov_lines:
            uncovered_lines_flat.append({
                "module": mod_name,
                "file": file_key,
                "ranges": uncov_ranges,
                "lines": uncov_lines,
                "count": len(uncov_lines),
            })
        for b in uncov_branches:
            uncovered_branches_flat.append({"module": mod_name, "file": file_key, **b})
        for t in uncov_toggles:
            uncovered_toggles_flat.append({"module": mod_name, "file": file_key, **t})
        for u in uncov_users:
            uncovered_user_flat.append({"module": mod_name, "file": file_key, **u})

    totals = {
        k: _metric(totals_acc[k][0], totals_acc[k][1])
        for k in ("line", "branch", "toggle", "user")
    }

    lowest_modules = sorted(
        (
            {
                "module": m["module"],
                "file": m["file"],
                "line_pct": m["line"]["pct"],
                "branch_pct": m["branch"]["pct"],
                "toggle_pct": m["toggle"]["pct"],
                "user_pct": m["user"]["pct"],
                "uncovered_line_count": len(m["uncovered_lines"]),
                "uncovered_branch_count": len(m["uncovered_branches"]),
                "uncovered_toggle_count": len(m["uncovered_toggles"]),
                "uncovered_user_count": len(m["uncovered_user"]),
            }
            for m in modules_out
        ),
        key=lambda row: (
            row["line_pct"] if row["line_pct"] is not None else 101.0,
            row["toggle_pct"] if row["toggle_pct"] is not None else 101.0,
            row["branch_pct"] if row["branch_pct"] is not None else 101.0,
            row["module"],
        ),
    )

    thresholds = {
        "min_line_pct": min_line_pct,
        "min_branch_pct": min_branch_pct,
        "min_toggle_pct": min_toggle_pct,
        "min_user_pct": min_user_pct,
    }
    failures: list[str] = []
    any_gate = False
    for metric_key, thresh_key in (
        ("line", "min_line_pct"),
        ("branch", "min_branch_pct"),
        ("toggle", "min_toggle_pct"),
        ("user", "min_user_pct"),
    ):
        threshold = thresholds[thresh_key]
        if threshold is None:
            continue
        any_gate = True
        pct_val = totals[metric_key]["pct"]
        if pct_val is None:
            failures.append(f"{metric_key} coverage has 0 points (required >= {threshold:.2f}%)")
        elif pct_val < threshold:
            failures.append(f"{metric_key} coverage {pct_val:.2f}% < {threshold:.2f}%")

    gate_status = "NOT_CONFIGURED" if not any_gate else ("PASS" if not failures else "FAIL")

    return {
        "measurement_kind": MEASUREMENT_KIND,
        "tool": "neon_verif",
        "inputs": [str(p) for p in inputs],
        "artifacts": dict(artifacts or {}),
        "totals": totals,
        "modules": modules_out,
        "holes": {
            "lowest_coverage_modules": lowest_modules,
            "uncovered_lines": uncovered_lines_flat,
            "uncovered_branches": uncovered_branches_flat,
            "uncovered_toggles": uncovered_toggles_flat,
            "uncovered_user": uncovered_user_flat,
        },
        "gates": {
            "status": gate_status,
            "thresholds": thresholds,
            "failures": failures,
        },
    }


def _fmt_metric(m: dict[str, Any]) -> str:
    if m["pct"] is None:
        return "n/a (0/0)"
    return f"{m['pct']:6.2f}% ({m['hit']}/{m['total']})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path,
                        help="Raw Verilator .dat files or directories containing .dat files")
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="Directory to scan for raw .dat files (default: build/coverage/raw)")
    parser.add_argument("--info", type=Path, default=None,
                        help="Parse an existing LCOV .info file directly (skip verilator_coverage)")
    parser.add_argument("--dat", type=Path, default=None,
                        help="Optional Verilator .dat file to pair with --info")
    parser.add_argument("--out-dir", type=Path, default=Path("build/coverage"),
                        help="Output directory for merged artifacts (default: build/coverage)")
    parser.add_argument("--merged-dat", type=Path, default=None,
                        help="Path for merged .dat output (default: <out-dir>/merged.dat)")
    parser.add_argument("--merged-info", type=Path, default=None,
                        help="Path for merged LCOV .info output (default: <out-dir>/merged.info)")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Output JSON summary path (default: <out-dir>/coverage_summary.json)")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(),
                        help="Repository root for normalizing source paths")
    parser.add_argument("--min-line-pct", type=float, default=None,
                        help="Minimum overall line coverage percentage gate")
    parser.add_argument("--min-branch-pct", type=float, default=None,
                        help="Minimum overall branch coverage percentage gate")
    parser.add_argument("--min-toggle-pct", type=float, default=None,
                        help="Minimum overall toggle coverage percentage gate")
    parser.add_argument("--min-user-pct", type=float, default=None,
                        help="Minimum overall user/coverpoint coverage percentage gate")
    parser.add_argument("--min-hits", type=int, default=1,
                        help="Minimum hit count to consider a point covered (default: 1)")
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_json = args.output or (out_dir / "coverage_summary.json")
    artifacts: dict[str, str | None] = {}

    try:
        if args.info is not None:
            if not args.info.is_file():
                parser.error(f"LCOV .info file not found: {args.info}")
            info_path = args.info
            dat_path = args.dat
            input_list: list[Path] = [info_path] + ([dat_path] if dat_path else [])
            artifacts["merged_info"] = str(info_path)
            if dat_path:
                artifacts["merged_dat"] = str(dat_path)
        else:
            raw_sources = list(args.inputs)
            if args.raw_dir is not None:
                raw_sources.append(args.raw_dir)
            if not raw_sources:
                raw_sources.append(Path("build/coverage/raw"))
            dat_files = discover_dat_files(raw_sources)
            if not dat_files:
                parser.error(f"No .dat files found in: {', '.join(str(p) for p in raw_sources)}")
            merged_dat = args.merged_dat or (out_dir / "merged.dat")
            merged_info = args.merged_info or (out_dir / "merged.info")
            dat_path, info_path = merge_coverage(dat_files, merged_dat, merged_info)
            input_list = dat_files
            artifacts["merged_dat"] = str(dat_path)
            artifacts["merged_info"] = str(info_path)

        lcov_records = parse_lcov_info(info_path, repo_root=args.repo_root)
        dat_records = parse_verilator_dat(dat_path, repo_root=args.repo_root) if (dat_path and dat_path.is_file()) else None
        summary = build_coverage_summary(
            lcov_records,
            dat_records=dat_records,
            inputs=input_list,
            artifacts=artifacts,
            min_line_pct=args.min_line_pct,
            min_branch_pct=args.min_branch_pct,
            min_toggle_pct=args.min_toggle_pct,
            min_user_pct=args.min_user_pct,
            min_hits=args.min_hits,
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    totals = summary["totals"]
    print(f"Coverage summary ({MEASUREMENT_KIND}) -> {out_json}")
    print(f"  line   : {_fmt_metric(totals['line'])}")
    print(f"  branch : {_fmt_metric(totals['branch'])}")
    print(f"  toggle : {_fmt_metric(totals['toggle'])}")
    print(f"  user   : {_fmt_metric(totals['user'])}")
    for mod in summary["modules"]:
        print(
            f"  - {mod['module']} ({mod['file']}): "
            f"line={_fmt_metric(mod['line'])}, "
            f"branch={_fmt_metric(mod['branch'])}, "
            f"toggle={_fmt_metric(mod['toggle'])}, "
            f"user={_fmt_metric(mod['user'])}"
        )
    gate = summary["gates"]
    if gate["status"] == "FAIL":
        for failure in gate["failures"]:
            print(f"GATE FAIL: {failure}", file=sys.stderr)
        return 1
    if gate["status"] == "PASS":
        print("GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
