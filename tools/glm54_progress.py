#!/usr/bin/env python3
"""Generate a compact SVG progress bar and JSON summary for Project NeonLoop-54.

Parses work package rows (WP-x.y) directly from ``glm54/docs/PLAN.md`` so the
generated artifacts stay coupled to the single source of truth.

Usage:
    python3 tools/glm54_progress.py           # write SVG and JSON
    python3 tools/glm54_progress.py --check   # exit 1 if outputs are stale
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLAN = REPO_ROOT / "glm54" / "docs" / "PLAN.md"
DEFAULT_SVG = REPO_ROOT / "glm54" / "docs" / "progress.svg"
DEFAULT_JSON = REPO_ROOT / "glm54" / "docs" / "progress.json"

WS_RE = re.compile(r"^###\s+(W\d+):\s*(.+?)\s*$")
WP_RE = re.compile(r"\|\s*\*\*(WP-\d+\.\d+)\*\*\s*\|")

DONE_MARKERS = (
    "done",
    "rtl verified",
    "rtl and synthesis",
    "rtl and hierarchical synthesis",
    "implemented",
)
IN_PROGRESS_MARKERS = (
    "started",
    "in progress",
    "wip",
    "partial",
)


def classify_status(cells: list[str]) -> str:
    """Return 'done', 'in_progress', or 'open' for a parsed markdown table row."""
    # Tables with an explicit Status column have 5 cells: [ID, Status, Deliverable, ...]
    # Tables without one have 4 cells: [ID, Deliverable, Reuses, Difficulty]
    status_text = cells[1].lower() if len(cells) >= 2 else ""

    if status_text in ("done", "**done**"):
        return "done"
    if status_text in ("open", "**open**"):
        return "open"
    if status_text in ("started", "**started**", "in progress", "**in progress**"):
        return "in_progress"

    deliverable = cells[1].lower() if len(cells) >= 2 else ""
    clean = re.sub(r"[*_`]", "", deliverable)
    for marker in DONE_MARKERS:
        if marker in clean:
            return "done"
    for marker in IN_PROGRESS_MARKERS:
        if marker in clean:
            return "in_progress"
    return "open"


def parse_plan(plan_path: Path) -> dict[str, Any]:
    """Parse workstreams and work packages from glm54/docs/PLAN.md."""
    text = plan_path.read_text(encoding="utf-8")
    current_ws: str | None = None
    workstreams: dict[str, dict[str, Any]] = {}
    items: list[dict[str, str]] = []

    for line in text.splitlines():
        ws_match = WS_RE.match(line)
        if ws_match:
            current_ws = ws_match.group(1)
            ws_title = re.sub(r"\s*\(`.*$", "", ws_match.group(2)).replace("`", "").strip()
            workstreams[current_ws] = {
                "id": current_ws,
                "title": ws_title,
                "done": 0,
                "in_progress": 0,
                "open": 0,
                "total": 0,
            }
            continue

        if not WP_RE.search(line):
            continue

        raw_cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(raw_cells) < 3:
            continue

        wp_id = re.sub(r"[*_`]", "", raw_cells[0]).strip()
        status = classify_status(raw_cells)
        ws_id = current_ws or f"W{wp_id.split('-')[1].split('.')[0]}"

        if ws_id not in workstreams:
            workstreams[ws_id] = {
                "id": ws_id,
                "title": ws_id,
                "done": 0,
                "in_progress": 0,
                "open": 0,
                "total": 0,
            }

        ws = workstreams[ws_id]
        ws[status] += 1
        ws["total"] += 1
        items.append({"id": wp_id, "workstream": ws_id, "status": status})

    done = sum(1 for item in items if item["status"] == "done")
    in_progress = sum(1 for item in items if item["status"] == "in_progress")
    open_count = sum(1 for item in items if item["status"] == "open")
    total = len(items)
    pct_done = (done / total * 100.0) if total else 0.0

    return {
        "project": "NeonLoop-54 (GLM-5.4 ASIC)",
        "source": "glm54/docs/PLAN.md",
        "summary": {
            "done": done,
            "in_progress": in_progress,
            "open": open_count,
            "total": total,
            "percent_done": round(pct_done, 1),
        },
        "workstreams": [
            workstreams[k] for k in sorted(workstreams, key=lambda s: int(s[1:]))
        ],
        "items": items,
    }


def render_svg(data: dict[str, Any]) -> str:
    """Render a minimal, GitHub-friendly SVG progress bar."""
    summary = data["summary"]
    done = summary["done"]
    in_progress = summary["in_progress"]
    open_count = summary["open"]
    total = max(summary["total"], 1)
    pct = summary["percent_done"]

    width = 760
    height = 136
    pad_x = 24
    bar_x = pad_x
    bar_y = 60
    bar_w = width - pad_x * 2
    bar_h = 18
    radius = bar_h / 2

    done_w = bar_w * (done / total)
    wip_w = bar_w * (in_progress / total)

    # Compact per-workstream indicator pips along the bottom right.
    ws_list = data["workstreams"]
    pip_w = 24
    pip_h = 6
    pip_gap = 6
    group_w = len(ws_list) * pip_w + max(len(ws_list) - 1, 0) * pip_gap
    pip_start_x = width - pad_x - group_w
    pip_y = 104

    pip_elements: list[str] = []
    for idx, ws in enumerate(ws_list):
        x = pip_start_x + idx * (pip_w + pip_gap)
        ws_total = max(ws["total"], 1)
        fill_done = pip_w * (ws["done"] / ws_total)
        fill_wip = pip_w * (ws["in_progress"] / ws_total)
        label = f"{ws['id']}: {ws['done']}/{ws['total']} done"
        if ws["in_progress"]:
            label += f", {ws['in_progress']} in progress"

        pip_elements.append(
            f'  <g>\n'
            f'    <title>{html.escape(label)}</title>\n'
            f'    <rect x="{x:.1f}" y="{pip_y}" width="{pip_w}" height="{pip_h}" rx="3" class="track"/>\n'
            + (
                f'    <rect x="{x:.1f}" y="{pip_y}" width="{fill_done:.1f}" height="{pip_h}" rx="3" fill="url(#doneGrad)"/>\n'
                if fill_done > 0
                else ""
            )
            + (
                f'    <rect x="{x + fill_done:.1f}" y="{pip_y}" width="{fill_wip:.1f}" height="{pip_h}" rx="3" class="wip-fill"/>\n'
                if fill_wip > 0
                else ""
            )
            + f'    <text x="{x + pip_w / 2:.1f}" y="{pip_y + 18}" text-anchor="middle" class="ws-label">{html.escape(ws["id"])}</text>\n'
            f'  </g>'
        )

    bar_segments: list[str] = []
    if done_w > 0:
        bar_segments.append(
            f'    <rect x="{bar_x:.1f}" y="{bar_y}" width="{done_w:.1f}" height="{bar_h}" fill="url(#doneGrad)"/>'
        )
    if wip_w > 0:
        bar_segments.append(
            f'    <rect x="{bar_x + done_w:.1f}" y="{bar_y}" width="{wip_w:.1f}" height="{bar_h}" class="wip-fill"/>'
        )

    pips_svg = "\n".join(pip_elements)
    segments_svg = "\n".join(bar_segments)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="NeonLoop-54 GLM-5.4 ASIC progress: {pct:.1f}% complete ({done} of {summary['total']} work packages done)">
  <title>NeonLoop-54 · GLM-5.4 ASIC Progress ({pct:.1f}%)</title>
  <style>
    .card {{ fill: #0d1117; stroke: #30363d; stroke-width: 1; }}
    .title {{ font: 600 15px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #e6edf3; }}
    .subtitle {{ font: 400 12px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #8b949e; }}
    .pct {{ font: 700 22px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #3fb950; }}
    .count {{ font: 500 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #8b949e; }}
    .legend {{ font: 500 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #c9d1d9; }}
    .ws-label {{ font: 500 9.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #8b949e; }}
    .track {{ fill: #21262d; }}
    .wip-fill {{ fill: #d29922; }}
    .dot-open {{ fill: #484f58; }}
    @media (prefers-color-scheme: light) {{
      .card {{ fill: #ffffff; stroke: #d0d7de; }}
      .title {{ fill: #1f2328; }}
      .subtitle {{ fill: #656d76; }}
      .pct {{ fill: #1a7f37; }}
      .count {{ fill: #656d76; }}
      .legend {{ fill: #24292f; }}
      .ws-label {{ fill: #656d76; }}
      .track {{ fill: #eaeef2; }}
      .wip-fill {{ fill: #bf8700; }}
      .dot-open {{ fill: #afb8c1; }}
    }}
  </style>
  <defs>
    <linearGradient id="doneGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#2ea043"/>
      <stop offset="100%" stop-color="#3fb950"/>
    </linearGradient>
    <clipPath id="barClip">
      <rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="{radius:.1f}"/>
    </clipPath>
  </defs>

  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" class="card"/>

  <!-- Header -->
  <text x="{pad_x}" y="31" class="title">NeonLoop-54 · GLM-5.4 ASIC</text>
  <text x="{pad_x}" y="47" class="subtitle">Work-package completion from glm54/docs/PLAN.md</text>

  <text x="{width - pad_x}" y="32" text-anchor="end" class="pct">{pct:.1f}%</text>
  <text x="{width - pad_x}" y="48" text-anchor="end" class="count">{done} / {summary['total']} WPs done</text>

  <!-- Main segmented progress bar -->
  <rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="{radius:.1f}" class="track"/>
  <g clip-path="url(#barClip)">
{segments_svg}
  </g>

  <!-- Legend -->
  <g transform="translate({pad_x}, 107)">
    <circle cx="5" cy="0" r="4" fill="#3fb950"/>
    <text x="14" y="4" class="legend">{done} Done</text>

    <circle cx="79" cy="0" r="4" class="wip-fill"/>
    <text x="88" y="4" class="legend">{in_progress} In Progress</text>

    <circle cx="184" cy="0" r="4" class="dot-open"/>
    <text x="193" y="4" class="legend">{open_count} Open</text>
  </g>

  <!-- Per-workstream mini bars -->
{pips_svg}
</svg>
"""


def render_json(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN, help="Path to PLAN.md")
    parser.add_argument("--svg", type=Path, default=DEFAULT_SVG, help="Output SVG path")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON, help="Output JSON path")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing SVG and JSON match PLAN.md without writing",
    )
    args = parser.parse_args(argv)

    data = parse_plan(args.plan)
    svg_text = render_svg(data)
    json_text = render_json(data)

    if args.check:
        stale: list[str] = []
        if not args.svg.exists() or args.svg.read_text(encoding="utf-8") != svg_text:
            stale.append(str(args.svg))
        if not args.json.exists() or args.json.read_text(encoding="utf-8") != json_text:
            stale.append(str(args.json))
        if stale:
            print(
                f"glm54 progress artifacts are stale: {', '.join(stale)}. "
                "Run `python3 tools/glm54_progress.py` to regenerate.",
                file=sys.stderr,
            )
            return 1
        s = data["summary"]
        print(f"OK: {s['done']}/{s['total']} WPs done ({s['percent_done']:.1f}%), {s['in_progress']} in progress.")
        return 0

    args.svg.parent.mkdir(parents=True, exist_ok=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.svg.write_text(svg_text, encoding="utf-8")
    args.json.write_text(json_text, encoding="utf-8")

    s = data["summary"]
    print(f"Wrote {args.svg} and {args.json}: {s['done']}/{s['total']} done ({s['percent_done']:.1f}%), {s['in_progress']} in progress, {s['open']} open.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
