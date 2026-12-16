#!/usr/bin/env python3
"""CircuitOps-style netlist graph exporter and pre-routing congestion/timing surrogate.

v2 (Phase D3): backwards-compatible superset of the v1 Yosys-JSON graph builder.

* v1 API (unchanged): ``build_circuit_graph(yosys_json, top_module, stage_delay_ps)``
  parses Yosys ``write_json`` netlists into a directed cell/net graph (compatible
  with PyTorch Geometric / CircuitOps tabular IR) and outputs a fast pre-routing
  congestion risk score and estimated critical-path delay.

* v2 API: ``export_odb_circuit_graph(odb_path, liberty, sdc_path, ...)`` exports
  CircuitNet 3.0-compatible ``nodes`` / ``edges`` / ``graph_features`` tables
  from a *real* post-route OpenDB ``.odb`` (+ Liberty ``.lib`` + ``.sdc``) by
  driving OpenROAD through ``asic/librelane.sh openroad``: cell & pin
  coordinates, master & area, fanout, net HPWL, GCell RUDY density and
  Liberty/STA slew/arrival/slack.

Rule of Iron: a graph extracted from a real ``.odb`` declares
``"post_route_extracted": true`` (and ``measurement_kind: "post_route_extracted"``);
a Yosys-JSON-only extraction is labelled ``pre_route_estimate``.

Host Python (Win/WSL) has no ``odb`` module: the OpenDB walk runs inside the
pinned LibreLane OpenROAD build (``openroad -python``), launched by
``run_odb_extraction`` (tests can point ``NEON_ODB_DRIVER`` at a stub command).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

@dataclass(frozen=True)
class GraphNode:
    node_id: int
    name: str
    cell_type: str
    is_sequential: bool
    fanin: int
    fanout: int

@dataclass(frozen=True)
class GraphEdge:
    src: int
    dst: int
    net_id: int

@dataclass
class CircuitGraphReport:
    module: str
    node_count: int
    edge_count: int
    sequential_count: int
    combinational_count: int
    max_fanout: int
    mean_fanout: float
    max_logic_depth: int
    congestion_risk: float
    estimated_delay_ps: float
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)


_SEQ_HINTS = ("DFF", "SDFF", "ADFF", "DLATCH", "FD", "REG")

def _is_seq(cell_type: str) -> bool:
    u = cell_type.upper()
    return any(h in u for h in _SEQ_HINTS)

def build_circuit_graph(
    yosys_json: dict[str, Any],
    top_module: str | None = None,
    stage_delay_ps: float = 42.0,
) -> CircuitGraphReport:
    """Convert a Yosys JSON netlist dict into a CircuitOps-style graph + PPA surrogate."""
    modules = yosys_json.get("modules", {})
    if not modules:
        raise ValueError("No modules found in Yosys JSON")
    mod_name = top_module if top_module in modules else next(iter(modules))
    mod = modules[mod_name]

    cells = mod.get("cells", {})
    net_drivers: dict[int, list[int]] = defaultdict(list)
    net_sinks: dict[int, list[int]] = defaultdict(list)

    cell_names = sorted(cells.keys())
    name_to_id = {name: idx for idx, name in enumerate(cell_names)}

    for cname in cell_names:
        cid = name_to_id[cname]
        cinfo = cells[cname]
        dirs = cinfo.get("port_directions", {})
        conns = cinfo.get("connections", {})
        for pname, bits in conns.items():
            direction = dirs.get(pname, "input")
            for bit in bits:
                if not isinstance(bit, int):
                    continue
                if direction == "output":
                    net_drivers[bit].append(cid)
                else:
                    net_sinks[bit].append(cid)

    edges: list[GraphEdge] = []
    adj: dict[int, list[int]] = defaultdict(list)
    fanin_cnt: dict[int, int] = defaultdict(int)
    fanout_cnt: dict[int, int] = defaultdict(int)

    for net_id, drivers in net_drivers.items():
        sinks = net_sinks.get(net_id, [])
        for d in drivers:
            for s in sinks:
                if d != s:
                    edges.append(GraphEdge(src=d, dst=s, net_id=net_id))
                    adj[d].append(s)
                    fanout_cnt[d] += 1
                    fanin_cnt[s] += 1

    nodes: list[GraphNode] = []
    seq_count = 0
    for cname in cell_names:
        cid = name_to_id[cname]
        ctype = str(cells[cname].get("type", "UNKNOWN"))
        seq = _is_seq(ctype)
        if seq:
            seq_count += 1
        nodes.append(
            GraphNode(
                node_id=cid,
                name=cname,
                cell_type=ctype,
                is_sequential=seq,
                fanin=fanin_cnt[cid],
                fanout=fanout_cnt[cid],
            )
        )

    # Longest combinational path depth (DAG BFS/toposort breaking at sequential cells)
    comb_in_deg: dict[int, int] = {n.node_id: 0 for n in nodes}
    comb_adj: dict[int, list[int]] = defaultdict(list)
    for e in edges:
        if not nodes[e.src].is_sequential and not nodes[e.dst].is_sequential:
            comb_adj[e.src].append(e.dst)
            comb_in_deg[e.dst] += 1

    q = deque([nid for nid, deg in comb_in_deg.items() if deg == 0])
    depth = {nid: 1 for nid in comb_in_deg}
    while q:
        u = q.popleft()
        for v in comb_adj[u]:
            if depth[u] + 1 > depth[v]:
                depth[v] = depth[u] + 1
            comb_in_deg[v] -= 1
            if comb_in_deg[v] == 0:
                q.append(v)

    max_depth = max(depth.values()) if depth else 0
    fanouts = [n.fanout for n in nodes]
    max_fo = max(fanouts) if fanouts else 0
    mean_fo = sum(fanouts) / len(fanouts) if fanouts else 0.0

    # Fast pre-routing congestion risk [0..1] based on fanout density & edge/node ratio
    edge_ratio = len(edges) / max(1, len(nodes))
    congestion = min(1.0, round(0.15 * edge_ratio + 0.02 * max_fo, 4))
    est_delay_ps = round(max_depth * stage_delay_ps * (1.0 + 0.12 * math.log1p(max_fo)), 2)

    return CircuitGraphReport(
        module=mod_name,
        node_count=len(nodes),
        edge_count=len(edges),
        sequential_count=seq_count,
        combinational_count=len(nodes) - seq_count,
        max_fanout=max_fo,
        mean_fanout=round(mean_fo, 3),
        max_logic_depth=max_depth,
        congestion_risk=congestion,
        estimated_delay_ps=est_delay_ps,
        nodes=nodes,
        edges=edges,
    )


# ---------------------------------------------------------------------------
# Phase D3 v2: real post-route OpenDB / CircuitNet 3.0 extraction
# ---------------------------------------------------------------------------

_ODB_DRIVER_ENV = "NEON_ODB_DRIVER"  # replaced launcher command (tests / harnesses)
_DEFAULT_OPENROAD_RUNNER = ["asic/librelane.sh", "openroad"]

_CIRCUITNET_CONVENTIONS = {
    "nodes": "CircuitNet 3.0 node table: one row per INST instance or PI/PO top-level port",
    "edges": "CircuitNet 3.0 edge table: one row per connectivity record (cell_to_cell / port_to_cell / cell_to_port)",
    "graph_features": "CircuitNet 3.0 graph-level features incl. L1 features_norm_* entries",
    "pins": "supplementary OpenDB pin table: coordinates, master, STA slack per pin",
}

# Column order of the CircuitNet 3.0-compatible output tables.
_CIRCUITNET_COLUMNS = {
    "nodes": [
        "node_id", "node_name", "node_type", "is_sequential", "is_port",
        "x_um", "y_um", "master", "area_um2", "fanin", "fanout",
        "logic_depth", "slew_ns", "arrival_ns", "slack_ns", "capacitance_pf",
        "rudy_density",
    ],
    "edges": [
        "edge_id", "src", "dst", "net_name", "net_id", "edge_kind",
        "net_hpwl_um", "net_fanout", "net_pin_count",
    ],
    "graph_features": [
        "feature", "value", "unit", "kind",
    ],
}


def _round(x: Any, nd: int = 4) -> Any:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if v != v or v in (float("inf"), float("-inf")):
        return v
    return round(v, nd)


def run_odb_extraction(
    odb_path: str | Path,
    liberty: str | Path | Sequence[str | Path] | None = None,
    sdc_path: str | Path | None = None,
    out_dir: str | Path = "build/ml_ppa",
    runner: Sequence[str] | None = None,
    source_root: str | Path | None = None,
    timeout_s: int = 1500,
    grid_n: int = 32,
) -> dict[str, Any]:
    """Run the in-OpenROAD OpenDB driver (the only place a real ``.odb`` is walked)
    and return raw ``{"nodes": [...], "edges": [...], "graph_features": {...}}``.

    The driver source is materialised to ``out_dir/_odb_extract_driver.py`` and
    launched as ``asic/librelane.sh openroad -python <driver> --odb ... --lib ...
    --sdc ... --out raw_tables.json`` from the repository root.  Setting
    ``NEON_ODB_DRIVER`` replaces the launcher argv prefix entirely (tests use a
    stub that writes ``raw_tables.json``).

    Raises ``RuntimeError`` if the driver fails or produces no output.
    """
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    raw_json = out_dir_p / "raw_tables.json"
    src_root = Path(source_root) if source_root else Path(__file__).resolve().parents[1]

    driver = out_dir_p / "_odb_extract_driver.py"
    driver.write_text(_ODB_DRIVER_SOURCE, encoding="utf-8")

    libs = liberty if isinstance(liberty, (list, tuple)) else [liberty]
    libs = [str(Path(p).resolve()) for p in libs if p]
    argv = [
        str(driver.resolve()),
        "--odb", str(Path(odb_path).resolve()),
        "--out", str(raw_json.resolve()),
        "--grid-n", str(int(grid_n)),
    ]
    for lib in libs:
        argv += ["--lib", lib]
    if sdc_path:
        argv += ["--sdc", str(Path(sdc_path).resolve())]

    stub = os.environ.get(_ODB_DRIVER_ENV, "")
    if stub:
        # NEON_ODB_DRIVER replaces the launcher AND the driver script: argv starts at flags.
        cmd = [*shlex.split(stub), *argv[1:]]
    else:
        runner = list(runner) if runner else list(_DEFAULT_OPENROAD_RUNNER)
        cmd = [*runner, "-python", *argv]

    proc = subprocess.run(cmd, cwd=str(src_root), capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0 or not raw_json.exists():
        raise RuntimeError(
            "ODB extraction driver failed rc=%s\ncmd: %s\nstdout: %s\nstderr: %s"
            % (proc.returncode, " ".join(shlex.quote(c) for c in cmd),
               proc.stdout[-4000:], proc.stderr[-4000:])
        )
    return json.loads(raw_json.read_text(encoding="utf-8"))


def _post_process_tables(
    tables: dict[str, Any],
    fanout_overrides: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Recompute topology (fanin/fanout/logic_depth) and L1-normalize graph features.

    Fanout counts cover every net sink (matching ``build_circuit_graph``);
    ``fanout_overrides`` (node_name -> {fanin, fanout}) wins where present, used
    when a Yosys JSON of the same design is supplied by the caller.
    """
    nodes = tables["nodes"]
    edges = tables["edges"]
    gf = dict(tables["graph_features"])

    is_seq = {n["node_name"]: bool(n["is_sequential"]) for n in nodes}
    fanin_cnt: dict[str, int] = defaultdict(int)
    fanout_cnt: dict[str, int] = defaultdict(int)
    comb_adj: dict[str, list[str]] = defaultdict(list)
    comb_in_deg: dict[str, int] = defaultdict(int)

    for e in edges:
        src, dst = e["src"], e["dst"]
        if src == dst:
            continue
        fanout_cnt[src] += 1
        fanin_cnt[dst] += 1
        if not is_seq.get(src, False) and not is_seq.get(dst, False):
            comb_adj[src].append(dst)
            comb_in_deg[dst] += 1

    # Longest combinational chain (logic depth) with sequential-boundary breaks.
    depth: dict[str, int] = {n["node_name"]: 1 for n in nodes}
    for n in nodes:
        comb_in_deg.setdefault(n["node_name"], 0)
    q = deque([nm for nm, deg in comb_in_deg.items() if deg == 0])
    while q:
        u = q.popleft()
        for v in comb_adj[u]:
            if depth[u] + 1 > depth[v]:
                depth[v] = depth[u] + 1
            comb_in_deg[v] -= 1
            if comb_in_deg[v] == 0:
                q.append(v)
    max_level = max(depth.values()) if depth else 0

    for n in nodes:
        nm = n["node_name"]
        if fanout_overrides and nm in fanout_overrides:
            n["fanout"] = fanout_overrides[nm].get("fanout", fanout_cnt.get(nm, 0))
            n["fanin"] = fanout_overrides[nm].get("fanin", fanin_cnt.get(nm, 0))
        else:
            n["fanout"] = fanout_cnt.get(nm, 0)
            n["fanin"] = fanin_cnt.get(nm, 0)
        n["logic_depth"] = depth.get(nm, 1)

    gf["features_norm_nodes"] = len(nodes)
    gf["features_norm_edges"] = len(edges)
    gf["features_norm_level"] = max_level

    return {"tables": {"nodes": nodes, "edges": edges, "graph_features": gf}}


def export_odb_circuit_graph(
    odb_path: str | Path,
    liberty: str | Path | Sequence[str | Path] | None = None,
    sdc_path: str | Path | None = None,
    top_module: str | None = None,
    out_dir: str | Path = "build/ml_ppa",
    runner: Sequence[str] | None = None,
    reuse: bool = False,
    source_root: str | Path | None = None,
    yosys_json: dict[str, Any] | None = None,
    timeout_s: int = 1500,
    grid_n: int = 32,
) -> dict[str, Any]:
    """Export a CircuitNet 3.0-compatible ``nodes``/``edges``/``graph_features``
    graph from a real post-route OpenDB ``.odb`` (+ Liberty ``.lib`` + ``.sdc``).

    The OpenDB walk + STA queries run inside OpenROAD via
    ``asic/librelane.sh openroad -python`` (WSL).  Cell/pin coordinates, master
    & area, fanout, net HPWL, GCell RUDY density and Liberty/STA
    slew/arrival/slack are harvested from the actual placement + schematic
    netlist.

    The returned dict ALWAYS declares ``"post_route_extracted": True`` and
    ``measurement_kind: "post_route_extracted"`` (Rule of Iron), plus the
    CircuitNet ``columns`` layout and per-table rows.

    ``yosys_json`` (optional) feeds per-node fanin/fanout overrides through
    ``build_circuit_graph`` for the same design; ``reuse=True`` reuses an
    existing ``raw_tables.json`` under ``out_dir`` (previously harvested).
    """
    odb_path = Path(odb_path)
    top = top_module if top_module else odb_path.stem
    out_dir_p = Path(out_dir)
    raw_json = out_dir_p / "raw_tables.json"

    if reuse and raw_json.exists():
        tables = json.loads(raw_json.read_text(encoding="utf-8"))
    else:
        tables = run_odb_extraction(
            odb_path,
            liberty=liberty,
            sdc_path=sdc_path,
            out_dir=out_dir_p,
            runner=runner,
            source_root=source_root,
            timeout_s=timeout_s,
            grid_n=grid_n,
        )
    for required in ("nodes", "edges", "graph_features"):
        if required not in tables:
            raise ValueError(f"raw extraction missing {required!r}; got {sorted(tables)}")

    fanout_overrides = None
    if yosys_json is not None:
        rep = build_circuit_graph(yosys_json, top_module=top)
        fanout_overrides = {
            n.name: {"fanin": n.fanin, "fanout": n.fanout} for n in rep.nodes
        }

    processed = _post_process_tables(tables, fanout_overrides=fanout_overrides)
    artifact: dict[str, Any] = {
        # Rule of Iron: real-ODB extraction is marked unambiguously.
        "post_route_extracted": True,
        "pre_route_estimate": False,
        "measurement_kind": "post_route_extracted",
        "source_odb": str(odb_path),
        "module": top,
        "tables": processed["tables"],
        "columns": _CIRCUITNET_COLUMNS,
        "conventions": dict(_CIRCUITNET_CONVENTIONS),
        "graph_features": dict(sorted(processed["tables"]["graph_features"].items())),
    }
    if "pins" in tables:
        artifact["tables"]["pins"] = tables["pins"]
    return artifact


# Embedded OpenROAD driver source: runs ONLY inside `openroad -python` (imports odb).
_ODB_DRIVER_SOURCE = r'''#!/usr/bin/env python3
"""OpenDB extraction driver for tools/neon_circuit_graph.py (run under openroad -python).

Reads a real .odb + Liberty + SDC, walks placement/nets, queries STA
slew/arrival/slack, computes net HPWL and GCell RUDY density, and writes raw
node/edge/graph_features tables as JSON. Generated file - do not edit.
"""
from __future__ import annotations

import argparse
import json
import math
import sys


def tcl(design, cmd, default=""):
    try:
        return design.evalTclString(cmd)
    except Exception:
        return default


def parse_num(res):
    try:
        v = float(res)
    except (TypeError, ValueError):
        return None
    # Float("NaN") parses fine — treat non-finite as "no measurement" (honest NULL).
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def rect_coords(r):
    return tuple(int(v) for v in (r.xMin(), r.yMin(), r.xMax(), r.yMax()))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--odb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lib", action="append", default=[])
    ap.add_argument("--sdc", default="")
    ap.add_argument("--grid-n", type=int, default=32)
    args = ap.parse_args(argv)

    import openroad
    import odb  # noqa: F401  (OpenROAD python-only module; db read via Design API)

    tech = openroad.Tech()
    design = openroad.Design(tech)

    for lib in args.lib:
        tcl(design, "read_liberty {%s}" % lib)

    design.readDb(args.odb)
    block = openroad.get_db_block()
    dbu = float(design.getDb().getTech().getDbUnitsPerMicron())

    if args.sdc:
        tcl(design, "read_sdc {%s}" % args.sdc)

    scale = 1.0 / dbu  # dbu -> um

    pin_rows = []
    inst_rows = {}
    port_nodes = {}

    def add_pin(inst_name, pin_name, io_type, bbox, master):
        cx = cy = None
        if bbox is not None:
            cx = (bbox[0] + bbox[2]) / 2.0 * scale
            cy = (bbox[1] + bbox[3]) / 2.0 * scale
        pin_rows.append({
            "pin": inst_name + "/" + pin_name if inst_name else pin_name,
            "node": inst_name or pin_name,
            "pin_name": pin_name,
            "io_type": io_type,
            "x_um": round(cx, 4) if cx is not None else None,
            "y_um": round(cy, 4) if cy is not None else None,
            "master": master,
        })

    for inst in block.getInsts():
        master = inst.getMaster()
        bbox = rect_coords(inst.getBBox())
        cx = (bbox[0] + bbox[2]) / 2.0 * scale
        cy = (bbox[1] + bbox[3]) / 2.0 * scale
        area_um2 = master.getHeight() * master.getWidth() * scale * scale
        inst_rows[inst.getName()] = {
            "node_id": -1,
            "node_name": inst.getName(),
            "node_type": "INST",
            "is_sequential": bool(master.isSequential()),
            "is_port": False,
            "x_um": round(cx, 4),
            "y_um": round(cy, 4),
            "master": master.getName(),
            "area_um2": round(area_um2, 6),
        }
        for iterm in inst.getITerms():
            mt = iterm.getMTerm()
            try:
                tb = rect_coords(iterm.getBBox())
            except Exception:
                tb = None
            add_pin(inst.getName(), mt.getName(), str(mt.getIoType()), tb, master.getName())

    for bterm in block.getBTerms():
        name = bterm.getName()
        try:
            bb = rect_coords(bterm.getBBox())
        except Exception:
            bb = None
        cx = cy = None
        if bb:
            cx = (bb[0] + bb[2]) / 2.0 * scale
            cy = (bb[1] + bb[3]) / 2.0 * scale
        io = str(bterm.getIoType())
        port_nodes[name] = {
            "node_id": -1,
            "node_name": name,
            "node_type": "PI" if io == "INPUT" else ("PO" if io == "OUTPUT" else "IO"),
            "is_sequential": False,
            "is_port": True,
            "x_um": round(cx, 4) if cx is not None else None,
            "y_um": round(cy, 4) if cy is not None else None,
            "master": "PORT",
            "area_um2": 0.0,
        }
        add_pin(None, name, io, bb, "PORT")

    supply_nets = {"VDD", "VSS", "VPWR", "VGND", "VPB", "VNB"}
    net_rows = {}
    edge_rows = []
    net_idx = 0
    for net in block.getNets():
        net_name = net.getName()
        if net_name.upper() in supply_nets or net.getSigType() != "SIGNAL":
            continue
        pts = []
        drivers, sinks = [], []
        for iterm in net.getITerms():
            inst_name = iterm.getInst().getName()
            try:
                pts.append(rect_coords(iterm.getBBox()))
            except Exception:
                pass
            if iterm.isOutputSignal():
                drivers.append(inst_name)
            elif iterm.isInputSignal():
                sinks.append(inst_name)
        for bterm in net.getBTerms():
            name = bterm.getName()
            try:
                pts.append(rect_coords(bterm.getBBox()))
            except Exception:
                pass
            io = str(bterm.getIoType())
            if io == "INPUT":
                drivers.append(name)
            elif io == "OUTPUT":
                sinks.append(name)
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        hpwl_um = (max(xs) - min(xs) + max(ys) - min(ys)) * scale
        bbox_dbu = (min(xs), min(ys), max(xs), max(ys))
        net_rows[net_name] = {
            "net_id": net_idx,
            "net_name": net_name,
            "net_hpwl_um": round(hpwl_um, 4),
            "net_pin_count": len(pts),
            "net_driver_count": len(drivers),
            "net_fanout": len(sinks),
            "bbox_dbu": bbox_dbu,
        }
        net_idx += 1

        for d in drivers:
            for s in sinks:
                if d == s:
                    continue
                d_is_inst = d in inst_rows
                s_is_inst = s in inst_rows
                if d_is_inst and s_is_inst:
                    kind = "cell_to_cell"
                elif (not d_is_inst) and s_is_inst:
                    kind = "port_to_cell"
                else:
                    kind = "cell_to_port"
                edge_rows.append({
                    "edge_id": len(edge_rows),
                    "src": d, "dst": s,
                    "net_name": net_name,
                    "net_id": net_rows[net_name]["net_id"],
                    "edge_kind": kind,
                    "net_hpwl_um": round(hpwl_um, 4),
                    "net_fanout": len(sinks),
                    "net_pin_count": len(pts),
                })

    # GCell RUDY density: hpwl-weighted net bbox area share per gcell
    die = block.getDieArea()
    (dx0, dy0, dx1, dy1) = rect_coords(die)
    grid_n = max(2, int(args.grid_n))
    cellw = (dx1 - dx0) / grid_n
    cellh = (dy1 - dy0) / grid_n
    rudy = [[0.0 for _ in range(grid_n)] for _ in range(grid_n)]
    for nr in net_rows.values():
        (bx0, by0, bx1, by1) = nr["bbox_dbu"]
        w = max(1, bx1 - bx0)
        h = max(1, by1 - by0)
        area = float(w * h)
        hpwl = nr["net_hpwl_um"]
        if hpwl <= 0:
            continue
        i0 = int((bx0 - dx0) / cellw)
        i1 = int(math.ceil((bx1 - dx0) / cellw))
        j0 = int((by0 - dy0) / cellh)
        j1 = int(math.ceil((by1 - dy0) / cellh))
        for i in range(max(0, i0), min(grid_n, i1)):
            ow = min((i + 1) * cellw + dx0, bx1) - max(i * cellw + dx0, bx0)
            if ow <= 0:
                continue
            for j in range(max(0, j0), min(grid_n, j1)):
                oh = min((j + 1) * cellh + dy0, by1) - max(j * cellh + dy0, by0)
                if oh <= 0:
                    continue
                rudy[j][i] += hpwl * (ow * oh) / area

    def rudy_at(x_um, y_um):
        if x_um is None or y_um is None:
            return 0.0
        xb, yb = x_um / scale, y_um / scale
        i = int((xb - dx0) / cellw)
        j = int((yb - dy0) / cellh)
        if not (0 <= i < grid_n and 0 <= j < grid_n):
            return 0.0
        return round(rudy[j][i], 6)

    gcell_density = [rudy[j][i] for j in range(grid_n) for i in range(grid_n)]

    # STA slew / arrival / slack per pin (OpenSTA-derived properties)
    arrival, slew, slack = {}, {}, {}
    try:
        tcl(design, "find_timing")
        lines = tcl(
            design,
            'set ps [get_pins -hierarchical *]; set out {}; '
            'foreach p $ps { set nm [get_property $p full_name]; '
            ' if {[catch {get_property $p slew_max} s]} {set s NaN}; '
            ' if {[catch {get_property $p slack_max} k]} {set k NaN}; '
            ' lappend out "$nm|$s|$k" }; return [join $out "\\n"]')
        for rec in lines.splitlines():
            parts = rec.split("|")
            if len(parts) == 3:
                nm = parts[0]
                slew[nm] = parse_num(parts[1])
                slack[nm] = parse_num(parts[2])
        art = tcl(
            design,
            'set it [sta::vertex_iterator]; set out {}; '
            'while {[sta::VertexIterator_has_next $it]} { '
            ' set v [sta::VertexIterator_next $it]; '
            ' if {[catch {sta::Vertex_pin $v} p]} { continue }; '
            ' if {[catch {get_property $p full_name} nm]} { continue }; '
            ' if {[catch {sta::Vertex_arrival $v max} a]} { set a NaN }; '
            ' lappend out "$nm|$a" }; '
            ' catch {sta::VertexIterator_finish $it}; return [join $out "\\n"]')
        for rec in art.splitlines():
            parts = rec.split("|")
            if len(parts) == 2:
                arrival[parts[0]] = parse_num(parts[1])
    except Exception:
        pass

    sta_features = {}
    for key, cmds in (
        ("sta_wns_ns", ("sta::worst_slack -max", "sta::worst_slack")),
        ("sta_tns_ns", ("sta::total_negative_slack -max", "sta::total_negative_slack")),
        ("sta_max_slew_violation_count", ("sta::max_slew_violation_count",)),
        ("sta_max_fanout_violation_count", ("sta::max_fanout_violation_count",)),
        ("sta_max_capacitance_violation_count", ("sta::max_capacitance_violation_count",)),
    ):
        val = None
        for cmd in cmds:
            val = parse_num(tcl(design, "return [%s]" % cmd, "NaN"))
            if val is not None:
                break
        sta_features[key] = val

    def _aggr(vals, fn):
        vals = [v for v in vals if v is not None]
        return round(fn(vals), 6) if vals else None

    node_rows = list(inst_rows.values()) + list(port_nodes.values())
    node_rows.sort(key=lambda r: r["node_name"])
    for i, row in enumerate(node_rows):
        row["node_id"] = i
        nm = row["node_name"]
        sl, ar, sw = [], [], []
        for p in pin_rows:
            if p["node"] != nm:
                continue
            v = slack.get(p["pin"])
            if v is not None:
                sl.append(v)
            v = arrival.get(p["pin"])
            if v is not None:
                ar.append(v)
            v = slew.get(p["pin"])
            if v is not None:
                sw.append(v)
        row["slack_ns"] = _aggr(sl, min)
        row["arrival_ns"] = _aggr(ar, max)
        row["slew_ns"] = _aggr(sw, max)
        row["capacitance_pf"] = None
        row["rudy_density"] = rudy_at(row["x_um"], row["y_um"])

    for p in pin_rows:
        p["slack_ns"] = slack.get(p["pin"])
        p["arrival_ns"] = arrival.get(p["pin"])
        p["slew_ns"] = slew.get(p["pin"])
        p["capacitance_pf"] = None

    hpwls = [r["net_hpwl_um"] for r in net_rows.values()]
    feats = {
        "num_nodes": len(node_rows),
        "num_edges": len(edge_rows),
        "num_nets": len(net_rows),
        "num_pins": len(pin_rows),
        "num_instances": len(inst_rows),
        "num_ports": len(port_nodes),
        "num_sequential": sum(1 for r in node_rows if r["is_sequential"]),
        "total_area_um2": round(sum(r["area_um2"] for r in node_rows), 4),
        "wirelength_hpwl_um_total": round(sum(hpwls), 4) if hpwls else 0.0,
        "wirelength_hpwl_um_mean": round(sum(hpwls) / len(hpwls), 4) if hpwls else 0.0,
        "die_x1_um": round(dx0 * scale, 4), "die_y1_um": round(dy0 * scale, 4),
        "die_x2_um": round(dx1 * scale, 4), "die_y2_um": round(dy1 * scale, 4),
        "rudy_grid_n": grid_n,
        "rudy_density_mean": round(sum(gcell_density) / max(1, len(gcell_density)), 6),
        "rudy_density_max": round(max(gcell_density), 6) if gcell_density else 0.0,
    }
    feats.update(sta_features)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"nodes": node_rows, "edges": edge_rows, "pins": pin_rows, "graph_features": feats}, fh)
    return 0


if __name__ == "__main__":
    # OpenROAD's embedded interpreter mishandles SystemExit; plain call + normal
    # interpreter teardown gives rc=0 on success.
    main(sys.argv[1:])
'''


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CircuitOps-style netlist graph exporter (Yosys JSON, or OpenDB with --odb)."
    )
    parser.add_argument("netlist_json", nargs="?", default="",
                        help="Input Yosys write_json file (v1 path)")
    parser.add_argument("--top", default=None, help="Top module name")
    parser.add_argument("--stage-delay-ps", type=float, default=42.0)
    parser.add_argument("--output", default="", help="Optional JSON output path")
    # v2 OpenDB options
    parser.add_argument("--odb", default="",
                        help="Post-route OpenDB .odb to export as CircuitNet 3.0 tables")
    parser.add_argument("--lib", action="append", default=[],
                        help="Liberty .lib for STA (repeatable)")
    parser.add_argument("--sdc", default="", help="SDC constraints for STA")
    parser.add_argument("--out-dir", default="build/ml_ppa",
                        help="Work directory for OpenDB extraction artifacts")
    parser.add_argument("--reuse", action="store_true",
                        help="Reuse an existing raw_tables.json in --out-dir")
    parser.add_argument("--grid-n", type=int, default=32, help="RUDY grid resolution")
    args = parser.parse_args(argv)

    if args.odb:
        payload: dict[str, Any] = export_odb_circuit_graph(
            args.odb,
            liberty=args.lib or None,
            sdc_path=args.sdc or None,
            top_module=args.top,
            out_dir=args.out_dir,
            reuse=args.reuse,
            grid_n=args.grid_n,
        )
    else:
        if not args.netlist_json:
            parser.error("provide a Yosys JSON netlist or --odb")
        raw = json.loads(Path(args.netlist_json).read_text(encoding="utf-8"))
        rep = build_circuit_graph(raw, top_module=args.top, stage_delay_ps=args.stage_delay_ps)
        payload = asdict(rep)
        # Rule of Iron: a Yosys-JSON-only graph is an estimate, never a measurement.
        payload["measurement_kind"] = "pre_route_estimate"
        payload["post_route_extracted"] = False

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
