"""Validate and combine native OpenROAD metrics for one ASAP7 run."""

import argparse
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile


PRE_ROUTE = "pre_route_estimate"
EXTRACTED = "post_route_extracted"
ROUTE_STAGES = ("floorplan", "global_place", "cts", "global_route")
STA_CORNERS = ("TT", "SS", "FF")


def read_metrics(path):
    # OpenROAD can emit the same metric more than once. The final value wins
    # within a native file, while separate stages must use distinct keys.
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError(f"{path}: expected a flat JSON object")
    for key, value in metrics.items():
        if isinstance(value, (dict, list)):
            raise ValueError(f"{path}: metric {key!r} is not a scalar")
        if isinstance(value, float) and not isfinite(value):
            raise ValueError(f"{path}: metric {key!r} is not finite")
    return metrics


def check_kind(metrics, path, stage, kind):
    key = f"{stage}__measurement_kind"
    if metrics.get(key) != kind:
        raise ValueError(f"{path}: expected {key}={kind}")


def merge_stage(metrics, path, stage, kind):
    stage_metrics = read_metrics(path)
    check_kind(stage_metrics, path, stage, kind)
    for key, value in stage_metrics.items():
        if key.startswith("flow__"):
            key = f"{stage}__{key}"
        if key in metrics:
            raise ValueError(f"{path}: duplicate metric {key!r} after stage scoping")
        metrics[key] = value


def combine_metrics(route_path, sta_paths, detailed_path=None):
    metrics = read_metrics(route_path)
    for stage in ROUTE_STAGES:
        check_kind(metrics, route_path, stage, PRE_ROUTE)
    if detailed_path is not None:
        merge_stage(metrics, detailed_path, "detailed_route", PRE_ROUTE)
    elif sta_paths or "detailed_route__measurement_kind" in metrics:
        check_kind(metrics, route_path, "detailed_route", PRE_ROUTE)

    for corner, path in zip(STA_CORNERS, sta_paths):
        merge_stage(metrics, path, f"extracted_{corner}", EXTRACTED)

    kind = EXTRACTED if sta_paths else PRE_ROUTE
    if metrics.setdefault("measurement_kind", kind) != kind:
        raise ValueError(f"expected measurement_kind={kind}")
    return metrics


def write_metrics(path, metrics):
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staging_path = Path(stream.name)
    try:
        with stream:
            json.dump(metrics, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        staging_path.replace(path)
    finally:
        staging_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("route_metrics", type=Path)
    parser.add_argument("sta_metrics", nargs="*", type=Path, metavar="STA_METRICS")
    parser.add_argument("--detailed-metrics", type=Path, help="native metrics from a separate detailed-route process")
    args = parser.parse_intermixed_args()
    if len(args.sta_metrics) not in (0, len(STA_CORNERS)):
        parser.error("supply either no STA metrics or all three in TT, SS, FF order")
    try:
        metrics = combine_metrics(args.route_metrics, args.sta_metrics, args.detailed_metrics)
        write_metrics(args.output, metrics)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
