#!/usr/bin/env python3
"""OpenROAD / LibreLane / OpenSTA physical report parser & offline bottleneck dashboard.

Rank 4 + Rank 11 tooling: parses timing (OpenSTA) and PnR/signoff metrics
(LibreLane ``final/metrics.json`` or OpenROAD logs), combines them with
cycle-level ``neonSim`` and power/thermal reports, ranks engineering
bottlenecks, and renders a self-contained dark-mode HTML dashboard.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import re
from typing import Any


_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _to_int(value: Any) -> int | None:
    num = _to_float(value)
    return int(round(num)) if num is not None else None


def _first_match(patterns: tuple[str, ...], text: str, flags: int = re.IGNORECASE) -> re.Match[str] | None:
    for pat in patterns:
        m = re.search(pat, text, flags)
        if m:
            return m
    return None


def _parse_timing_paths(text: str) -> list[dict[str, Any]]:
    """Extract timing path summaries (Startpoint, Endpoint, slack) from OpenSTA text."""
    paths: list[dict[str, Any]] = []
    startpoint: str | None = None
    endpoint: str | None = None
    period_ns: float | None = None
    launch_seen = False

    for line in text.splitlines():
        m_start = re.match(r"^\s*Startpoint:\s*([^\s(]+)", line)
        if m_start:
            startpoint = m_start.group(1)
            endpoint = None
            launch_seen = False
            continue

        m_end = re.match(r"^\s*Endpoint:\s*([^\s(]+)", line)
        if m_end and startpoint is not None:
            endpoint = m_end.group(1)
            continue

        m_clk = re.match(rf"^\s*(?:{_NUM}\s+)?({_NUM})\s+clock\s+\S+\s+\(rise edge\)", line)
        if m_clk and startpoint is not None:
            edge_t = _to_float(m_clk.group(1))
            if not launch_seen:
                launch_seen = True
                period_ns = None
            elif edge_t is not None and edge_t > 0.0 and period_ns is None:
                period_ns = edge_t
            continue

        m_slack = re.search(
            rf"(?:^|\s)({_NUM})\s+slack\s*\((MET|VIOLATED)\)"
            rf"|slack\s*\((MET|VIOLATED)\)\s*[:=]?\s*({_NUM})",
            line,
            re.IGNORECASE,
        )
        if m_slack and startpoint is not None and endpoint is not None:
            if m_slack.group(1) is not None:
                slack_val = _to_float(m_slack.group(1))
                status = m_slack.group(2).upper()
            else:
                status = m_slack.group(3).upper()
                slack_val = _to_float(m_slack.group(4))
            if slack_val is not None:
                paths.append(
                    {
                        "startpoint": startpoint,
                        "endpoint": endpoint,
                        "slack_ns": slack_val,
                        "status": status,
                        "_period_ns": period_ns,
                    }
                )
            startpoint = None
            endpoint = None
            launch_seen = False
    return paths


def parse_sta_report(text: str) -> dict[str, Any]:
    """Parse OpenSTA / LibreLane timing report text into structured metrics.

    Extracts ``wns_ns``, ``tns_ns``, ``clock_period_ns``, ``fmax_mhz`` (when
    clock period/min-period and slack are available), and the worst
    ``critical_path`` (``startpoint``, ``endpoint``, ``slack_ns``, ``status``).
    """
    paths = _parse_timing_paths(text)

    critical_path: dict[str, Any] | None = None
    path_period_ns: float | None = None
    if paths:
        worst = min(paths, key=lambda p: p["slack_ns"])
        path_period_ns = worst.get("_period_ns")
        critical_path = {
            "startpoint": worst["startpoint"],
            "endpoint": worst["endpoint"],
            "slack_ns": worst["slack_ns"],
            "status": worst["status"],
        }

    wns_match = _first_match(
        (
            rf"\bwns\b(?:\s+(?:max|setup))?\s*[:=]?\s*({_NUM})",
            rf"Worst\s+Negative\s+Slack(?:\s*\([^)]*\))?\s*[:=]?\s*(?:=+\s*)?(?:\n\s*[\w.:-]+\s*:\s*|\s+)({_NUM})",
            rf"\bworst\s+slack\s+(?:max|setup)\s*[:=]?\s*({_NUM})",
        ),
        text,
    )
    wns_ns: float | None = None
    if wns_match:
        val = _to_float(wns_match.group(1))
        if val is not None:
            # OpenROAD report_worst_slack reports positive slack when met; WNS is <= 0.
            if "worst slack" in wns_match.group(0).lower() and val > 0.0:
                wns_ns = 0.0
            else:
                wns_ns = val
    elif critical_path is not None:
        wns_ns = min(0.0, critical_path["slack_ns"])

    tns_match = _first_match(
        (
            rf"\btns\b(?:\s+(?:max|setup))?\s*[:=]?\s*({_NUM})",
            rf"Total\s+Negative\s+Slack(?:\s*\([^)]*\))?\s*[:=]?\s*(?:=+\s*)?(?:\n\s*[\w.:-]+\s*:\s*|\s+)({_NUM})",
        ),
        text,
    )
    tns_ns = _to_float(tns_match.group(1)) if tns_match else None

    period_patterns: tuple[str, ...] = (
        rf"^\s*Period\s*:\s*({_NUM})",
        rf"\bclock\s+period\s*[:=]?\s*({_NUM})\s*(?:ns)?",
        rf"\bperiod\s*[:=]\s*({_NUM})\s*(?:ns)?",
    )
    if "Waveform" in text and "report_clock_properties" in text:
        period_patterns = period_patterns + (
            rf"^\s*[A-Za-z_][\w.-]*\s+({_NUM})\s+{_NUM}\s+{_NUM}\s*$",
        )
    period_match = _first_match(period_patterns, text, re.IGNORECASE | re.MULTILINE)
    clock_period_ns = _to_float(period_match.group(1)) if period_match else path_period_ns

    fmax_match = _first_match(
        (rf"\bfmax\b\s*[:=]?\s*({_NUM})\s*MHz",),
        text,
    )
    fmax_mhz: float | None = _to_float(fmax_match.group(1)) if fmax_match else None
    if fmax_mhz is None and clock_period_ns is not None and clock_period_ns > 0.0:
        slack_ref = (
            critical_path["slack_ns"]
            if critical_path is not None
            else (wns_ns if wns_ns is not None else 0.0)
        )
        effective_period_ns = clock_period_ns - slack_ref
        if effective_period_ns > 0.0:
            fmax_mhz = round(1000.0 / effective_period_ns, 3)

    return {
        "wns_ns": wns_ns,
        "tns_ns": tns_ns,
        "clock_period_ns": clock_period_ns,
        "fmax_mhz": fmax_mhz,
        "critical_path": critical_path,
    }


def _first_present(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def parse_librelane_metrics(data: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized PnR and signoff metrics from LibreLane ``final/metrics.json``."""
    if not isinstance(data, dict):
        raise TypeError("LibreLane metrics must be a JSON object/dict")

    cell_count = _to_int(
        _first_present(data, ("design__instance__count__stdcell", "design__instance__count"))
    )
    stdcell_area = _to_float(
        _first_present(data, ("design__instance__area__stdcell", "design__instance__area"))
    )
    die_area = _to_float(_first_present(data, ("design__die__area",)))
    core_area = _to_float(_first_present(data, ("design__core__area",)))

    raw_util = _to_float(
        _first_present(
            data,
            ("design__instance__utilization__stdcell", "design__instance__utilization"),
        )
    )
    utilization_pct: float | None = None
    if raw_util is not None:
        utilization_pct = round(raw_util * 100.0, 4) if raw_util <= 1.0 else round(raw_util, 4)

    drc_keys = ("route__drc_errors", "magic__drc_error__count", "klayout__drc_error__count")
    present_drc = [_to_int(data[k]) for k in drc_keys if k in data and _to_int(data[k]) is not None]
    if present_drc:
        drc_violations: int | None = sum(present_drc)
    else:
        drc_violations = _to_int(_first_present(data, ("design__violations",)))

    lvs_errors = _to_int(_first_present(data, ("design__lvs_error__count",)))

    ant_keys = ("route__antenna_violation__count", "antenna__violating__nets", "antenna__violating__pins")
    present_ant = [_to_int(data[k]) for k in ant_keys if k in data and _to_int(data[k]) is not None]
    antenna_violations = max(present_ant) if present_ant else None

    result: dict[str, Any] = {
        "cell_count": cell_count,
        "stdcell_area_um2": stdcell_area,
        "die_area_um2": die_area,
        "utilization_pct": utilization_pct,
        "drc_violations": drc_violations,
        "lvs_errors": lvs_errors,
        "antenna_violations": antenna_violations,
    }
    if core_area is not None:
        result["core_area_um2"] = core_area

    wns_ns = _to_float(_first_present(data, ("timing__setup__wns", "timing__setup__ws")))
    if wns_ns is not None:
        result["wns_ns"] = wns_ns
    tns_ns = _to_float(_first_present(data, ("timing__setup__tns",)))
    if tns_ns is not None:
        result["tns_ns"] = tns_ns
    hold_wns = _to_float(_first_present(data, ("timing__hold__wns", "timing__hold__ws")))
    if hold_wns is not None:
        result["hold_wns_ns"] = hold_wns
    power_total = _to_float(
        _first_present(data, ("power__total", "power__total__corner:nom_tt_025C_1v80"))
    )
    if power_total is not None:
        result["power_total_w"] = power_total
    ir_drop = _to_float(_first_present(data, ("ir__drop__worst", "design_powergrid__drop__worst")))
    if ir_drop is not None:
        result["ir_drop_worst_v"] = ir_drop
    return result


def parse_pnr_summary(text: str) -> dict[str, Any]:
    """Parse OpenROAD / LibreLane metrics JSON or PnR log text into normalized fields.

    Extracts ``cell_count``, ``stdcell_area_um2``, ``die_area_um2``,
    ``utilization_pct``, ``drc_violations``, ``lvs_errors``, and
    ``antenna_violations``.
    """
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            return parse_librelane_metrics(payload)

    cell_match = _first_match(
        (
            rf"(?:Stdcell\s+count|Cell\s+count|Instance\s+count|Number\s+of\s+cells|Total\s+instances)\s*[:=]\s*({_NUM})",
            rf"cell_count\s*[:=]\s*({_NUM})",
        ),
        text,
    )
    cell_count = _to_int(cell_match.group(1)) if cell_match else None

    stdcell_match = _first_match(
        (
            rf"(?:Stdcell\s+area|Standard\s+cell\s+area|Design\s+area|Chip\s+area(?:\s+for\s+module\s+[^:]+)?)(?:\s*\(um\^2\))?\s*[:=]?\s*({_NUM})",
            rf"stdcell_area_um2\s*[:=]\s*({_NUM})",
        ),
        text,
    )
    stdcell_area_um2 = _to_float(stdcell_match.group(1)) if stdcell_match else None

    die_match = _first_match(
        (
            rf"Die\s+area(?:\s*\(um\^2\))?\s*[:=]\s*({_NUM})",
            rf"die_area_um2\s*[:=]\s*({_NUM})",
        ),
        text,
    )
    die_area_um2 = _to_float(die_match.group(1)) if die_match else None

    util_match = _first_match(
        (
            rf"({_NUM})\s*%\s+utilization",
            rf"(?:Stdcell\s+util(?:ization)?|Core\s+utilization|Utilization)(?:\s*\(%\))?\s*[:=]\s*({_NUM})\s*%?",
            rf"utilization_pct\s*[:=]\s*({_NUM})",
        ),
        text,
    )
    utilization_pct: float | None = None
    if util_match:
        raw_u = _to_float(util_match.group(1))
        if raw_u is not None:
            has_pct = bool(re.search(rf"{_NUM}\s*%", util_match.group(0)))
            utilization_pct = raw_u * 100.0 if (not has_pct and raw_u <= 1.0) else raw_u

    # DRC violations: sum distinct named error lines when multiple tools appear, else generic match.
    named_drc = re.findall(
        rf"(?:Route|Magic|KLayout)\s+DRC\s+(?:errors|violations)\s*[:=]\s*({_NUM})",
        text,
        re.IGNORECASE,
    )
    if named_drc:
        drc_violations: int | None = sum(v for v in (_to_int(x) for x in named_drc) if v is not None)
    else:
        drc_match = _first_match(
            (
                rf"(?:Number\s+of\s+DRC\s+violations|DRC\s+violations|DRC\s+errors|Total\s+number\s+of\s+violations)\s*[:=]\s*({_NUM})",
                rf"drc_violations\s*[:=]\s*({_NUM})",
            ),
            text,
        )
        drc_violations = _to_int(drc_match.group(1)) if drc_match else None

    lvs_match = _first_match(
        (
            rf"(?:Total\s+)?LVS\s+(?:errors|violations)\s*[:=]\s*({_NUM})",
            rf"LVS\s+failed\s+with\s+({_NUM})\s+errors?",
            rf"lvs_errors\s*[:=]\s*({_NUM})",
        ),
        text,
    )
    lvs_errors = _to_int(lvs_match.group(1)) if lvs_match else None

    ant_pair = re.search(
        rf"Antenna\s+net/pin\s+(?:vio|violations)\s*[:=]\s*({_NUM})\s*/\s*({_NUM})",
        text,
        re.IGNORECASE,
    )
    if ant_pair:
        n_v = _to_int(ant_pair.group(1)) or 0
        p_v = _to_int(ant_pair.group(2)) or 0
        antenna_violations: int | None = max(n_v, p_v)
    else:
        ant_match = _first_match(
            (
                rf"Antenna\s+(?:violations|errors)\s*[:=]\s*({_NUM})",
                rf"Found\s+({_NUM})\s+antenna\s+violations?",
                rf"antenna_violations\s*[:=]\s*({_NUM})",
            ),
            text,
        )
        antenna_violations = _to_int(ant_match.group(1)) if ant_match else None

    result: dict[str, Any] = {
        "cell_count": cell_count,
        "stdcell_area_um2": stdcell_area_um2,
        "die_area_um2": die_area_um2,
        "utilization_pct": utilization_pct,
        "drc_violations": drc_violations,
        "lvs_errors": lvs_errors,
        "antenna_violations": antenna_violations,
    }

    # LibreLane checker log lines ("Check for ... errors clear.") — record
    # explicit zeros per tool when the numeric summary lines are absent.
    checker_patterns = {
        "lint_errors": r"Check\s+for\s+Lint\s+errors\s+clear\.",
        "lint_warnings": r"Check\s+for\s+Lint\s+warnings\s+clear\.",
        "lint_timing_constructs": r"Check\s+for\s+Lint\s+Timing\s+Errors\s+clear\.",
        "route_drc_errors": r"Check\s+for\s+Routing\s+DRC\s+errors\s+clear\.",
        "magic_drc_errors": r"Check\s+for\s+Magic\s+DRC\s+errors\s+clear\.",
        "klayout_drc_errors": r"Check\s+for\s+KLayout\s+DRC\s+errors\s+clear\.",
        "xor_difference_count": r"Check\s+for\s+XOR\s+differences\s+clear\.",
        "illegal_overlap_errors": r"Check\s+for\s+Magic\s+Illegal\s+Overlap\s+errors\s+clear\.",
    }
    checker_zeros: dict[str, int] = {}
    for key, pattern in checker_patterns.items():
        if re.search(pattern, text, re.IGNORECASE):
            checker_zeros[key] = 0
    if checker_zeros:
        result.update(checker_zeros)
        if drc_violations is None:
            drc_zero_keys = (
                "route_drc_errors",
                "magic_drc_errors",
                "klayout_drc_errors",
            )
            present = [checker_zeros[k] for k in drc_zero_keys if k in checker_zeros]
            if present:
                result["drc_violations"] = sum(present)
        if lvs_errors is None and re.search(
            r"Check\s+for\s+LVS\s+errors\s+clear\.", text, re.IGNORECASE
        ):
            result["lvs_errors"] = 0
    return result


def parse_checks_report(text: str) -> dict[str, Any]:
    """Parse an OpenSTA ``checks.rpt`` (LibreLane ``*stapostpnr*/checks.rpt``).

    Extracts max-slew/max-cap/max-fanout violation counts and check_setup
    (SDC lint) findings.  Used by ``tools/neon_signoff.py``.
    """
    result: dict[str, Any] = {
        "max_slew_violations": None,
        "max_cap_violations": None,
        "max_fanout_violations": None,
        "check_setup_present": False,
        "check_setup_findings": None,
    }
    for key, pattern in (
        ("max_slew_violations", r"max\s+slew\s+violation\s+count\s+(\d+)"),
        ("max_cap_violations", r"max\s+cap\s+violation\s+count\s+(\d+)"),
        ("max_fanout_violations", r"max\s+fanout\s+violation\s+count\s+(\d+)"),
    ):
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            result[key] = int(matches[-1])
    marker = re.search(
        r"check_setup\s+-verbose\s+-unconstrained_endpoints[^\n]*\n=+\n",
        text,
    )
    if marker:
        result["check_setup_present"] = True
        tail = text[marker.end():]
        findings = 0
        for line in tail.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^(Warning|Error)\b", stripped, re.IGNORECASE) or re.search(
                r"\b(unconstrained|no clock|no_clock|combinational loop|loop)\b",
                stripped,
                re.IGNORECASE,
            ):
                findings += 1
        result["check_setup_findings"] = findings
    return result


def _flatten_pnr(pnr: dict[str, Any] | None) -> dict[str, Any]:
    if not pnr:
        return {}
    flat: dict[str, Any] = {}
    for sub in ("summary", "sta"):
        if isinstance(pnr.get(sub), dict):
            flat.update({k: v for k, v in pnr[sub].items() if v is not None})
    flat.update({k: v for k, v in pnr.items() if k not in ("summary", "sta") and v is not None})
    return flat


def _sim_share_pct(sim: dict[str, Any], cycle_key: str, pct_key: str) -> float | None:
    direct = _to_float(sim.get(pct_key))
    if direct is not None:
        return direct
    total = _to_float(sim.get("total_cycles"))
    cycles = _to_float(sim.get(cycle_key))
    if total is not None and total > 0.0 and cycles is not None:
        return 100.0 * cycles / total
    return None


def analyze_bottlenecks(
    pnr: dict[str, Any] | None = None,
    sim: dict[str, Any] | None = None,
    power: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Produce a severity/impact-ranked list of actionable engineering findings."""
    findings: list[dict[str, Any]] = []

    def add(
        finding_id: str,
        category: str,
        severity: str,
        score: float,
        title: str,
        metric: str,
        recommendation: str,
    ) -> None:
        findings.append(
            {
                "id": finding_id,
                "category": category,
                "severity": severity,
                "score": round(score, 2),
                "title": title,
                "metric": metric,
                "recommendation": recommendation,
            }
        )

    p = _flatten_pnr(pnr)
    if p:
        lvs = _to_int(p.get("lvs_errors"))
        if lvs is not None and lvs > 0:
            add(
                "lvs_errors",
                "signoff",
                "critical",
                120.0 + min(lvs, 50),
                "LVS netlist/layout mismatch",
                f"lvs_errors = {lvs}",
                "Inspect netgen LVS report for shorted/open nets or unmatched device pins before tapeout.",
            )

        drc = _to_int(p.get("drc_violations"))
        if drc is not None and drc > 0:
            add(
                "drc_violations",
                "signoff",
                "critical",
                110.0 + min(drc, 50),
                "Physical DRC signoff violations",
                f"drc_violations = {drc}",
                "Resolve spacing/metal/via DRC markers in detailed routing or Magic/KLayout before signoff.",
            )

        ant = _to_int(p.get("antenna_violations"))
        if ant is not None and ant > 0:
            add(
                "antenna_violations",
                "signoff",
                "high",
                85.0 + min(ant, 20),
                "Antenna rule violations",
                f"antenna_violations = {ant}",
                "Insert antenna diodes or layer-hop long metal segments near gate inputs.",
            )

        wns = _to_float(p.get("wns_ns"))
        if wns is not None and wns < 0.0:
            sev = "critical" if wns < -0.5 else "high"
            cp = p.get("critical_path")
            path_hint = ""
            if isinstance(cp, dict) and cp.get("startpoint") and cp.get("endpoint"):
                path_hint = f" ({cp['startpoint']} -> {cp['endpoint']})"
            add(
                "timing_violation",
                "timing",
                sev,
                95.0 + min(abs(wns) * 10.0, 40.0),
                "Setup timing violation (negative WNS)",
                f"wns_ns = {wns:.3f} ns{path_hint}",
                "Pipeline the critical combinational cone, upsize bottleneck drivers, or relax target clock period.",
            )

        hold_wns = _to_float(p.get("hold_wns_ns"))
        if hold_wns is not None and hold_wns < 0.0:
            add(
                "hold_violation",
                "timing",
                "critical",
                98.0 + min(abs(hold_wns) * 10.0, 40.0),
                "Hold timing violation",
                f"hold_wns_ns = {hold_wns:.3f} ns",
                "Insert hold-repair delay buffers on fast paths and verify post-CTS clock skew.",
            )

        util = _to_float(p.get("utilization_pct"))
        if util is not None and util > 85.0:
            add(
                "high_utilization",
                "physical",
                "medium",
                55.0 + (util - 85.0),
                "High standard-cell placement utilization",
                f"utilization_pct = {util:.1f}% (> 85%)",
                "Expand core area or floorplan aspect ratio to prevent routing congestion and buffer bloat.",
            )

    if power:
        throttled = power.get("thermal_throttled")
        if throttled is None and isinstance(power.get("thermal"), dict):
            throttled = power["thermal"].get("throttled")
        if throttled is None:
            throttled = power.get("throttled")
        if throttled is True:
            tj = _to_float(power.get("tj_c") or power.get("junction_temp_c"))
            tj_max = _to_float(power.get("tj_max_c") or power.get("max_junction_temp_c"))
            temp_detail = (
                f"thermal_throttled = True (Tj={tj:.1f}C > {tj_max:.1f}C)"
                if tj is not None and tj_max is not None
                else "thermal_throttled = True"
            )
            add(
                "thermal_throttled",
                "thermal",
                "critical",
                90.0,
                "Sustained clock limited by thermal throttling",
                temp_detail,
                "Lower operating voltage/clock, improve package R_theta_JA cooling, or gate idle tile activity.",
            )
        else:
            tj = _to_float(power.get("tj_c") or power.get("junction_temp_c"))
            tj_max = _to_float(power.get("tj_max_c") or power.get("max_junction_temp_c"))
            if tj is not None and tj_max is not None and tj > tj_max:
                add(
                    "thermal_limit_exceeded",
                    "thermal",
                    "critical",
                    88.0 + min(tj - tj_max, 25.0),
                    "Junction temperature exceeds thermal limit",
                    f"Tj = {tj:.1f}C > Tj_max = {tj_max:.1f}C",
                    "Reduce sustained power density or upgrade thermal solution.",
                )

        tot_w = _to_float(power.get("total_power_w") or power.get("power_w"))
        tdp_w = _to_float(power.get("tdp_w") or power.get("power_budget_w"))
        if tot_w is not None and tdp_w is not None and tot_w > tdp_w:
            add(
                "power_budget_exceeded",
                "thermal",
                "high",
                78.0 + min(tot_w - tdp_w, 30.0),
                "Power exceeds package TDP budget",
                f"total_power_w = {tot_w:.2f} W > tdp_w = {tdp_w:.2f} W",
                "Tighten clock gating on MX/SRAM tiles or reduce voltage/frequency operating point.",
            )

    if sim:
        imbalance_pct = _sim_share_pct(sim, "expert_imbalance_cycles", "expert_imbalance_pct")
        if imbalance_pct is not None and imbalance_pct > 25.0:
            add(
                "expert_imbalance",
                "architecture",
                "high",
                65.0 + imbalance_pct,
                "MoE expert routing load imbalance",
                f"expert_imbalance = {imbalance_pct:.1f}% of cycles (> 25%)",
                "Enable dynamic tile work-stealing, increase replicated hot experts, or rebalance router skew.",
            )

        weight_pct = _sim_share_pct(sim, "weight_stall_cycles", "weight_stall_pct")
        if weight_pct is not None and weight_pct > 20.0:
            add(
                "weight_stall",
                "architecture",
                "high",
                62.0 + weight_pct,
                "Weight fetch bandwidth bottleneck",
                f"weight_stall = {weight_pct:.1f}% of cycles (> 20%)",
                "Increase weight DMA/HBM bandwidth, double-buffer tile prefetches, or migrate to all-SRAM residency.",
            )

        kv_pct = _sim_share_pct(sim, "kv_stall_cycles", "kv_stall_pct")
        if kv_pct is not None and kv_pct > 10.0:
            sev = "high" if kv_pct > 20.0 else "medium"
            add(
                "kv_stall",
                "architecture",
                sev,
                58.0 + kv_pct,
                "KV-cache SRAM bank contention",
                f"kv_stall = {kv_pct:.1f}% of cycles (> 10%)",
                "Increase kv_banks, stripe KV pages across independent banks, or add multi-banked KV SRAM.",
            )

        mcast_pct = _sim_share_pct(sim, "multicast_stall_cycles", "multicast_stall_pct")
        if mcast_pct is not None and mcast_pct > 15.0:
            add(
                "multicast_stall",
                "architecture",
                "medium",
                50.0 + mcast_pct,
                "Multicast atomic join barrier stall",
                f"multicast_stall = {mcast_pct:.1f}% of cycles (> 15%)",
                "Increase multicast_groups or decouple per-cluster barrier synchronization.",
            )

    findings.sort(key=lambda item: (-item["score"], item["id"]))
    for idx, item in enumerate(findings, start=1):
        item["rank"] = idx
    return findings


def _fmt_num(val: Any, suffix: str = "", precision: int = 2) -> str:
    num = _to_float(val)
    if num is None:
        return "N/A"
    if isinstance(val, int) and not isinstance(val, bool) and precision == 0:
        return f"{val:,}{suffix}"
    return f"{num:,.{precision}f}{suffix}"


def _badge(ok: bool | None, ok_label: str = "PASS", bad_label: str = "FAIL") -> str:
    if ok is None:
        return '<span class="badge muted">N/A</span>'
    cls = "ok" if ok else "bad"
    label = ok_label if ok else bad_label
    return f'<span class="badge {cls}">{html.escape(label)}</span>'


def _render_signoff_section(pnr: dict[str, Any]) -> str:
    if not pnr:
        return '<p class="empty">No PnR or STA report loaded.</p>'

    wns = _to_float(pnr.get("wns_ns"))
    tns = _to_float(pnr.get("tns_ns"))
    fmax = _to_float(pnr.get("fmax_mhz"))
    cells = _to_int(pnr.get("cell_count"))
    std_area = _to_float(pnr.get("stdcell_area_um2"))
    die_area = _to_float(pnr.get("die_area_um2"))
    util = _to_float(pnr.get("utilization_pct"))
    drc = _to_int(pnr.get("drc_violations"))
    lvs = _to_int(pnr.get("lvs_errors"))
    ant = _to_int(pnr.get("antenna_violations"))

    cp = pnr.get("critical_path")
    cp_html = '<span class="muted">N/A</span>'
    if isinstance(cp, dict) and cp.get("startpoint") and cp.get("endpoint"):
        cp_html = (
            f'<code>{html.escape(str(cp["startpoint"]))} &rarr; '
            f'{html.escape(str(cp["endpoint"]))}</code> '
            f'({_fmt_num(cp.get("slack_ns"), " ns", 3)})'
        )

    area_str = _fmt_num(std_area, " &mu;m&sup2;", 1)
    if die_area is not None:
        area_str += f' / Die {_fmt_num(die_area, " &mu;m&sup2;", 1)}'

    return f"""
    <div class="grid-4">
      <div class="stat">
        <span class="label">Setup WNS / TNS</span>
        <strong>{_fmt_num(wns, " ns", 3)}</strong>
        <span class="sub">TNS: {_fmt_num(tns, " ns", 3)} {_badge(None if wns is None else wns >= 0)}</span>
      </div>
      <div class="stat">
        <span class="label">Estimated Fmax</span>
        <strong>{_fmt_num(fmax, " MHz", 1)}</strong>
        <span class="sub">Period: {_fmt_num(pnr.get("clock_period_ns"), " ns", 2)}</span>
      </div>
      <div class="stat">
        <span class="label">Stdcell Area &amp; Util</span>
        <strong>{_fmt_num(util, "%", 1)}</strong>
        <span class="sub">{_fmt_num(cells, " cells", 0)} &middot; {area_str}</span>
      </div>
      <div class="stat">
        <span class="label">DRC / LVS / Antenna</span>
        <strong>{drc if drc is not None else "N/A"} / {lvs if lvs is not None else "N/A"} / {ant if ant is not None else "N/A"}</strong>
        <span class="sub">DRC {_badge(None if drc is None else drc == 0)} LVS {_badge(None if lvs is None else lvs == 0)} Ant {_badge(None if ant is None else ant == 0)}</span>
      </div>
    </div>
    <div class="cp-box"><span class="label">Critical Path:</span> {cp_html}</div>
    """


def _render_sim_section(sim: dict[str, Any] | None) -> str:
    if not sim:
        return '<p class="empty">No cycle-level simulation report loaded.</p>'

    segments = (
        ("Compute", "compute_cycles", "#3fb950"),
        ("Weight Stall", "weight_stall_cycles", "#f5b942"),
        ("Multicast Stall", "multicast_stall_cycles", "#58a6ff"),
        ("KV Stall", "kv_stall_cycles", "#bc8cff"),
        ("Expert Imbalance", "expert_imbalance_cycles", "#f46c6c"),
    )
    total = _to_float(sim.get("total_cycles")) or 0.0
    if total <= 0.0:
        total = sum(_to_float(sim.get(k)) or 0.0 for _, k, _ in segments)

    bars: list[str] = []
    legend: list[str] = []
    for label, key, color in segments:
        val = _to_float(sim.get(key)) or 0.0
        pct = (100.0 * val / total) if total > 0.0 else 0.0
        if pct > 0.0:
            bars.append(
                f'<div class="seg" style="width:{pct:.2f}%;background:{color}" '
                f'title="{html.escape(label)}: {int(val):,} cycles ({pct:.1f}%)"></div>'
            )
        legend.append(
            f'<span><i style="background:{color}"></i>{html.escape(label)}: '
            f'<b>{pct:.1f}%</b> ({int(val):,})</span>'
        )

    util_pct = _to_float(sim.get("compute_util_pct"))
    if util_pct is None and total > 0.0:
        util_pct = 100.0 * (_to_float(sim.get("compute_cycles")) or 0.0) / total

    return f"""
    <div class="grid-4">
      <div class="stat"><span class="label">Total Cycles</span><strong>{_fmt_num(total, "", 0)}</strong><span class="sub">Memory: {html.escape(str(sim.get("memory_type", "N/A")))}</span></div>
      <div class="stat"><span class="label">Compute Utilization</span><strong>{_fmt_num(util_pct, "%", 1)}</strong><span class="sub">Streams: {sim.get("streams", "N/A")} &middot; Ctx: {sim.get("context_len", "N/A")}</span></div>
      <div class="stat"><span class="label">Single-Stream Rate</span><strong>{_fmt_num(sim.get("single_stream_tok_s"), " tok/s", 1)}</strong><span class="sub">Clock: {_fmt_num(sim.get("clock_ghz"), " GHz", 2)}</span></div>
      <div class="stat"><span class="label">Aggregate Throughput</span><strong>{_fmt_num(sim.get("aggregate_tok_s"), " tok/s", 1)}</strong><span class="sub">Cycle-level neonSim</span></div>
    </div>
    <div class="stacked-bar" aria-label="Cycle breakdown">{"".join(bars)}</div>
    <div class="legend">{"".join(legend)}</div>
    """


def _render_power_section(power: dict[str, Any] | None, pnr: dict[str, Any]) -> str:
    if not power and pnr.get("power_total_w") is None:
        return '<p class="empty">No power or thermal report loaded.</p>'

    p = power or {}
    total_w = _to_float(p.get("total_power_w") or p.get("power_w") or pnr.get("power_total_w"))
    tdp_w = _to_float(p.get("tdp_w") or p.get("power_budget_w"))
    energy_mj = _to_float(p.get("energy_per_token_mj") or p.get("mj_per_token"))
    tj_c = _to_float(p.get("tj_c") or p.get("junction_temp_c"))
    tj_max = _to_float(p.get("tj_max_c") or p.get("max_junction_temp_c"))
    sustained_ghz = _to_float(p.get("sustained_clock_ghz") or p.get("sustained_ghz"))
    throttled = p.get("thermal_throttled")
    if throttled is None and isinstance(p.get("thermal"), dict):
        throttled = p["thermal"].get("throttled")
    if throttled is None:
        throttled = p.get("throttled")

    thermal_ok = None if throttled is None else (not bool(throttled))
    return f"""
    <div class="grid-4">
      <div class="stat"><span class="label">Total Power</span><strong>{_fmt_num(total_w, " W", 3)}</strong><span class="sub">TDP: {_fmt_num(tdp_w, " W", 1)}</span></div>
      <div class="stat"><span class="label">Energy / Token</span><strong>{_fmt_num(energy_mj, " mJ", 3)}</strong><span class="sub">Activity-based estimate</span></div>
      <div class="stat"><span class="label">Junction Temp</span><strong>{_fmt_num(tj_c, " &deg;C", 1)}</strong><span class="sub">Max Tj: {_fmt_num(tj_max, " &deg;C", 1)}</span></div>
      <div class="stat"><span class="label">Thermal Status</span><strong>{_badge(thermal_ok, "NOMINAL", "THROTTLED")}</strong><span class="sub">Sustained: {_fmt_num(sustained_ghz, " GHz", 2)}</span></div>
    </div>
    """


def _render_bottlenecks_section(bottlenecks: list[dict[str, Any]]) -> str:
    if not bottlenecks:
        return '<p class="empty ok-text">No bottlenecks detected &mdash; all signoff, timing, thermal, and architectural checks are within thresholds.</p>'

    rows: list[str] = []
    for item in bottlenecks:
        sev = str(item.get("severity", "medium")).lower()
        rows.append(
            "<tr>"
            f'<td>#{int(item.get("rank", 0))}</td>'
            f'<td><span class="sev sev-{html.escape(sev)}">{html.escape(sev.upper())}</span></td>'
            f'<td>{html.escape(str(item.get("category", "")))}</td>'
            f'<td><strong>{html.escape(str(item.get("title", "")))}</strong>'
            f'<div class="metric">{html.escape(str(item.get("metric", "")))}</div></td>'
            f'<td>{html.escape(str(item.get("recommendation", "")))}</td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>Rank</th><th>Severity</th><th>Category</th><th>Finding</th><th>Actionable Recommendation</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def _render_scorecard_section(scorecard: dict[str, Any]) -> str:
    """Render an embedded commercial signoff scorecard section."""
    summary = scorecard.get("summary") or {}
    gates = scorecard.get("gates") or []
    if not gates:
        return '<p class="empty">Scorecard contains no gates.</p>'
    overall = str(summary.get("overall", "INCOMPLETE"))
    overall_cls = {"PASS": "ok", "FAIL": "bad"}.get(overall, "warn")
    rows: list[str] = []
    for gate in gates:
        status = str(gate.get("status", "MISSING"))
        cls = {"PASS": "ok", "FAIL": "bad", "SKIPPED": "muted"}.get(status, "warn")
        rows.append(
            "<tr>"
            f"<td>{int(gate.get('number', 0))}</td>"
            f"<td><code>{html.escape(str(gate.get('id', '')))}</code> "
            f"<span class=\"muted\">{html.escape(str(gate.get('name', '')))}</span></td>"
            f"<td><span class=\"badge {cls}\">{html.escape(status)}</span></td>"
            f"<td>{html.escape(str(gate.get('reason', '')))}</td>"
            f"<td><span class=\"metric\">{html.escape(str(gate.get('measurement_kind', '')))}</span></td>"
            "</tr>"
        )
    return (
        '<div class="grid-4">'
        f'<div class="stat"><span class="label">Overall</span><strong><span class="badge {overall_cls}">{html.escape(overall)}</span></strong>'
        f'<span class="sub">{int(summary.get("total_gates", len(gates)))} hard commercial gates</span></div>'
        f'<div class="stat"><span class="label">PASS / FAIL</span><strong>{int(summary.get("pass", 0))} / {int(summary.get("fail", 0))}</strong>'
        '<span class="sub">evidence-backed vs violating</span></div>'
        f'<div class="stat"><span class="label">SKIPPED / MISSING</span><strong>{int(summary.get("skipped", 0))} / {int(summary.get("missing", 0))}</strong>'
        '<span class="sub">MISSING => INCOMPLETE</span></div>'
        f'<div class="stat"><span class="label">Measurement Kind</span><strong style="font-size:14px">{html.escape(str(scorecard.get("measurement_kind", "unknown")))}</strong>'
        f'<span class="sub">Design: {html.escape(str(scorecard.get("design") or "N/A"))}</span></div>'
        '</div>'
        '<div class="table-wrap" style="margin-top:14px"><table>'
        '<thead><tr><th>#</th><th>Gate</th><th>Status</th><th>Evidence / Reason</th><th>Measurement Kind</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def render_dashboard_html(bundle: dict[str, Any]) -> str:
    """Render a self-contained dark-mode offline HTML dashboard from a report bundle."""
    pnr = _flatten_pnr(bundle.get("pnr"))
    sim = bundle.get("sim")
    power = bundle.get("power")
    bottlenecks = bundle.get("bottlenecks")
    scorecard = bundle.get("scorecard")
    if bottlenecks is None:
        bottlenecks = analyze_bottlenecks(pnr=pnr or None, sim=sim, power=power)
    scorecard_html = (
        f'\n  <section class="card" id="signoff-scorecard">\n'
        f'    <h2>Commercial Signoff Scorecard (14 Gates)</h2>\n'
        f'    {_render_scorecard_section(scorecard)}\n'
        f'  </section>'
        if isinstance(scorecard, dict)
        else ""
    )

    safe_json = json.dumps(bundle, allow_nan=False).translate(
        str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026"})
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>NeonSilicon · PnR &amp; Architecture Bottleneck Dashboard</title>
<style>
:root {{
  --bg: #0b1117;
  --panel: #121b24;
  --panel-alt: #16222e;
  --edge: #243342;
  --ink: #e6edf3;
  --muted: #8b9bb0;
  --mint: #56f0b8;
  --ok-bg: #123629;
  --ok-fg: #56f0b8;
  --bad-bg: #3d161b;
  --bad-fg: #ff7b72;
  --warn-bg: #3a2b10;
  --warn-fg: #f5b942;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, sans-serif;
  font-variant-numeric: tabular-nums;
}}
header {{
  background: #070b10;
  border-bottom: 1px solid var(--edge);
}}
.wrap {{ width: min(1200px, 94%); margin: 0 auto; }}
header .wrap {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 16px 0;
  gap: 12px;
  flex-wrap: wrap;
}}
.brand {{ font-size: 20px; font-weight: 700; letter-spacing: -0.4px; }}
.brand span {{ color: var(--mint); }}
.kicker {{
  font: 600 11px/1.4 ui-monospace, monospace;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--muted);
}}
main {{ padding: 24px 0 42px; display: grid; gap: 18px; }}
section.card {{
  background: var(--panel);
  border: 1px solid var(--edge);
  border-radius: 12px;
  padding: 20px;
}}
h2 {{ margin: 0 0 14px; font-size: 16px; letter-spacing: -0.2px; color: var(--ink); }}
.grid-4 {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}}
.stat {{
  background: var(--panel-alt);
  border: 1px solid var(--edge);
  border-radius: 10px;
  padding: 14px;
}}
.label {{
  display: block;
  font: 600 11px/1.3 ui-monospace, monospace;
  text-transform: uppercase;
  letter-spacing: 0.7px;
  color: var(--muted);
}}
.stat strong {{ display: block; font-size: 22px; margin: 6px 0 4px; color: var(--ink); }}
.sub, .muted {{ font-size: 12px; color: var(--muted); }}
.cp-box {{
  margin-top: 12px;
  padding: 10px 14px;
  background: var(--panel-alt);
  border: 1px solid var(--edge);
  border-radius: 8px;
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  align-items: center;
}}
code {{ font: 12px/1.4 ui-monospace, monospace; color: var(--mint); overflow-wrap: anywhere; }}
.badge, .sev {{
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  font: 700 10px/1.4 ui-monospace, monospace;
  letter-spacing: 0.5px;
  vertical-align: middle;
}}
.badge.ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
.badge.bad, .sev-critical {{ background: var(--bad-bg); color: var(--bad-fg); }}
.badge.muted {{ background: #1c2834; color: var(--muted); }}
.badge.warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
.sev-high {{ background: var(--warn-bg); color: var(--warn-fg); }}
.sev-medium {{ background: #192d47; color: #79c0ff; }}
.sev-low {{ background: #1c2834; color: var(--muted); }}
.stacked-bar {{
  display: flex;
  height: 18px;
  border-radius: 8px;
  overflow: hidden;
  background: #0d141b;
  border: 1px solid var(--edge);
  margin: 16px 0 10px;
}}
.seg {{ height: 100%; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); }}
.legend i {{
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 3px;
  margin-right: 6px;
  vertical-align: middle;
}}
.legend b {{ color: var(--ink); }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 13px; }}
th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--edge); vertical-align: top; }}
th {{
  color: var(--muted);
  font: 600 11px/1.3 ui-monospace, monospace;
  text-transform: uppercase;
  letter-spacing: 0.7px;
}}
.metric {{ font: 12px/1.4 ui-monospace, monospace; color: var(--mint); margin-top: 2px; }}
.empty {{ margin: 0; color: var(--muted); font-size: 13px; }}
.ok-text {{ color: var(--ok-fg); }}
@media (max-width: 860px) {{ .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 520px) {{ .grid-4 {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="brand">neon<span>Silicon</span></div>
    <span class="kicker">Physical Signoff &amp; Bottleneck Dashboard</span>
  </div>
</header>
<main class="wrap">
  <section class="card" id="physical-signoff">
    <h2>Physical Signoff</h2>
    {_render_signoff_section(pnr)}
  </section>
  <section class="card" id="cycle-breakdown">
    <h2>Cycle Breakdown</h2>
    {_render_sim_section(sim)}
  </section>
  <section class="card" id="power-thermal">
    <h2>Power &amp; Thermal</h2>
    {_render_power_section(power, pnr)}
  </section>
  <section class="card" id="ranked-bottlenecks">
    <h2>Ranked Bottlenecks</h2>
    {_render_bottlenecks_section(bottlenecks)}
  </section>{scorecard_html}
</main>
<script type="application/json" id="report-data">{safe_json}</script>
</body>
</html>
"""


def build_report_bundle(
    sta: dict[str, Any] | None = None,
    pnr_summary: dict[str, Any] | None = None,
    sim: dict[str, Any] | None = None,
    power: dict[str, Any] | None = None,
    scorecard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine parsed STA, PnR summary, simulation, power, scorecard into one bundle."""
    pnr: dict[str, Any] | None = None
    if sta is not None or pnr_summary is not None:
        pnr = {}
        if pnr_summary:
            pnr.update(pnr_summary)
        if sta:
            for key, val in sta.items():
                if val is not None or key not in pnr:
                    pnr[key] = val

    bundle: dict[str, Any] = {
        "pnr": pnr,
        "sim": sim,
        "power": power,
        "bottlenecks": analyze_bottlenecks(pnr=pnr, sim=sim, power=power),
    }
    if scorecard is not None:
        bundle["scorecard"] = scorecard
    return bundle


def _load_json_dict(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _format_cli_summary(bundle: dict[str, Any]) -> str:
    lines = ["=== NeonSilicon PnR & Bottleneck Report ==="]
    pnr = bundle.get("pnr")
    if pnr:
        lines.append(
            f"PnR: cells={pnr.get('cell_count')} util={pnr.get('utilization_pct')}% "
            f"wns={pnr.get('wns_ns')} ns fmax={pnr.get('fmax_mhz')} MHz "
            f"drc={pnr.get('drc_violations')} lvs={pnr.get('lvs_errors')} ant={pnr.get('antenna_violations')}"
        )
    sim = bundle.get("sim")
    if sim:
        lines.append(
            f"Sim: total_cycles={sim.get('total_cycles')} util={sim.get('compute_util_pct')}% "
            f"agg_tok_s={sim.get('aggregate_tok_s')}"
        )
    bottlenecks = bundle.get("bottlenecks") or []
    lines.append(f"Bottlenecks ({len(bottlenecks)}):")
    for b in bottlenecks:
        lines.append(f"  #{b['rank']} [{b['severity'].upper()}] {b['title']}: {b['metric']}")
    scorecard = bundle.get("scorecard")
    if isinstance(scorecard, dict):
        s = scorecard.get("summary") or {}
        lines.append(
            f"Signoff scorecard: overall={s.get('overall')} pass={s.get('pass')} fail={s.get('fail')} "
            f"skipped={s.get('skipped')} missing={s.get('missing')} "
            f"measurement_kind={scorecard.get('measurement_kind')}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sta", type=Path, help="OpenSTA / LibreLane timing report text file")
    parser.add_argument("--metrics", type=Path, help="LibreLane metrics.json or PnR summary log")
    parser.add_argument("--sim-json", type=Path, help="neonSim JSON report file")
    parser.add_argument("--power-json", type=Path, help="Power & thermal JSON report file")
    parser.add_argument("--scorecard", type=Path, help="neon_signoff scorecard JSON to embed")
    parser.add_argument("--json", dest="json_out", type=Path, help="Output bundle JSON path")
    parser.add_argument("--html", dest="html_out", type=Path, help="Output offline HTML dashboard path")
    args = parser.parse_args(argv)

    sta_data = parse_sta_report(args.sta.read_text(encoding="utf-8")) if args.sta else None

    pnr_summary: dict[str, Any] | None = None
    if args.metrics:
        raw_metrics = args.metrics.read_text(encoding="utf-8")
        pnr_summary = parse_pnr_summary(raw_metrics)

    sim_data = _load_json_dict(args.sim_json) if args.sim_json else None
    power_data = _load_json_dict(args.power_json) if args.power_json else None
    scorecard_data = _load_json_dict(args.scorecard) if args.scorecard else None

    bundle = build_report_bundle(
        sta=sta_data,
        pnr_summary=pnr_summary,
        sim=sim_data,
        power=power_data,
        scorecard=scorecard_data,
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    if args.html_out:
        args.html_out.parent.mkdir(parents=True, exist_ok=True)
        args.html_out.write_text(render_dashboard_html(bundle), encoding="utf-8")

    print(_format_cli_summary(bundle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
