#!/usr/bin/env python3
"""CircuitOps-style netlist graph exporter and pre-routing congestion/timing surrogate.

Parses Yosys ``write_json`` netlists into a directed cell/net graph (compatible
with PyTorch Geometric / CircuitOps tabular IR), computes structural features
(fanout distribution, logic depth, Rent's-rule wirelength estimate), and outputs
a fast pre-routing congestion risk score and estimated critical-path delay.
"""

from __future__ import annotations

import argparse
import json
import math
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CircuitOps-style netlist graph exporter.")
    parser.add_argument("netlist_json", help="Input Yosys write_json file")
    parser.add_argument("--top", default=None, help="Top module name")
    parser.add_argument("--stage-delay-ps", type=float, default=42.0)
    parser.add_argument("--output", default="", help="Optional JSON output path")
    args = parser.parse_args(argv)

    raw = json.loads(Path(args.netlist_json).read_text(encoding="utf-8"))
    rep = build_circuit_graph(raw, top_module=args.top, stage_delay_ps=args.stage_delay_ps)
    payload = asdict(rep)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
