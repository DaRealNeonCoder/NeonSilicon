"""Create a portable HTML comparison of nine-corner fixed-SPEF sizing trials."""
import argparse
from html import escape
import json
import math
from pathlib import Path

if __package__:
    from .neon_pdk import PROFILES
else:
    from neon_pdk import PROFILES

FIELDS = dict(setup_ns="Setup (ns)", hold_ns="Hold (ns)", slew="Slew", cap="Cap", fanout="Fanout")
EXPECTED = {f"{rc}_{pvt}" for rc in ("min", "nom", "max") for pvt in PROFILES["sky130A"][2]}


def row(label, data):
    cells = [f"<th>{escape(label)}</th>"]
    for field in FIELDS:
        timing = field.endswith("_ns")
        a, b = (data[k][field] for k in ("before", "after"))
        if any(type(x) not in (float, int) or not math.isfinite(x)
               or (not timing and (x < 0 or int(x) != x)) for x in (a, b)):
            raise ValueError(f"bad value for {label} {field}")
        fail = b < 0 if timing else b > 0
        trend = "worse" if (b < a if timing else b > a) else ""
        fmt = ".4f" if timing else ".0f"
        style = "fail" if fail else "ok"
        cells.append(f'<td class="{trend}"><small>{a:{fmt}} &rarr; </small>'
                     f'<b class="{style}">{b:{fmt}}</b></td>')
    return "<tr>" + "".join(cells) + "</tr>"


def card(path):
    data = json.loads(path.read_text())
    corners = data["corners"]
    if (data["measurement"] != "fixed_spef_estimate" or data["physical_checks"] != "not_run"
            or corners.keys() != EXPECTED):
        raise ValueError(f"expected nine-corner sizing trial: {path}")
    body = "".join(row(c, corners[c]) for c in sorted(corners))
    worst = {side: {k: (min if k.endswith("_ns") else max)(r[side][k] for r in corners.values())
                    for k in FIELDS} for side in ("before", "after")}
    headers = "".join(f"<th>{v}</th>" for v in FIELDS.values())
    edits = "".join(f"<li>{escape(inst)} &nbsp; {escape(e['before'])} &rarr; {escape(e['after'])}</li>"
                    for inst, e in sorted(data["edits"].items()))
    return f"""<section><h2>{escape(data['top'])} <small>{escape(path.parent.name)}</small></h2>
    <div><table><thead><tr><th>Corner</th>{headers}</tr></thead>
    <tbody>{row('Worst by check', worst)}{body}</tbody></table></div>
    <details><summary>{len(data['edits'])} cell changes</summary><ul>{edits}</ul></details>
    <small>Source &middot; {escape(str(path))}</small></section>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        cards = "".join(card(path) for path in args.trials)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>neonSilicon | Sizing trials</title>
<style>
body{max-width:1160px;margin:4% auto;padding:0 3%;background:#101923;color:#eef3f9;font:16px system-ui}
section{margin:2em 0;background:#172737;border-radius:12px;padding:1.4em}
h2{margin-top:0}small{font-weight:400;color:#a9bccd}div{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:right;font:14px monospace}
td,th{white-space:nowrap;padding:10px;border-bottom:1px solid #334754}
th:first-child{text-align:left}tbody tr:first-child{background:#254156}
details{padding:18px 0;cursor:pointer}li{font:14px/1.8 monospace}
.ok{color:#70e4c1}.fail{color:#ffac88}.worse{text-decoration:underline}
</style><body><small>NEONSILICON &nbsp; / &nbsp; SKY130 HD</small>
<h1>Drive strength trials</h1>
<p>Routed baseline &rarr; sizing estimate with unchanged wire parasitics.
Orange values fail their check. Underlines mark lost margin or increased counts.</p>
<p>Physical signoff has not run for these edits. Check formal coverage separately.</p>"""
                         + cards + "</body></html>")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
