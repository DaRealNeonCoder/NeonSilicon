"""Summarize a LibreLane run's signoff metrics (DRC, LVS, antenna, area, power, 9-corner STA)."""
from __future__ import annotations

import json
import os
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python tools/harden_report.py <run_dir>")
        sys.exit(1)
    run_dir = sys.argv[1]
    mpath = os.path.join(run_dir, "final", "metrics.json")
    with open(mpath) as f:
        m = json.load(f)

    def g(k, default="N/A"):
        return m.get(k, default)

    print(f"=== LibreLane Signoff Summary: {run_dir} ===")
    print(f"Die area (um^2)       : {g('design__die__area')}")
    print(f"Core area (um^2)      : {g('design__core__area')}")
    print(f"Stdcell area (um^2)   : {g('design__instance__area__stdcell')}")
    print(f"Stdcell util (%)      : {g('design__instance__utilization__stdcell')}")
    print(f"Stdcell count         : {g('design__instance__count__stdcell')}")
    print(f"Route DRC errors      : {g('route__drc_errors')}")
    print(f"Magic DRC errors      : {g('magic__drc_error__count')}")
    print(f"KLayout DRC errors    : {g('klayout__drc_error__count')}")
    print(f"LVS errors            : {g('design__lvs_error__count')}")
    print(f"Antenna net/pin vio   : {g('antenna__violating__nets')} / {g('antenna__violating__pins')}")
    print(f"IR drop worst (V)     : {g('ir__drop__worst')}")
    print(f"Total power TT (W)    : {g('power__total__corner:nom_tt_025C_1v80')}")

    corners = [
        "nom_tt_025C_1v80", "min_tt_025C_1v80", "max_tt_025C_1v80",
        "nom_ff_n40C_1v95", "min_ff_n40C_1v95", "max_ff_n40C_1v95",
        "nom_ss_100C_1v60", "min_ss_100C_1v60", "max_ss_100C_1v60",
    ]
    print("\nCorner                 | Hold WNS  | Hold Vio | Setup WNS | Setup R2R | Setup Vio | MaxCap")
    print("-----------------------+-----------+----------+-----------+-----------+-----------+-------")
    all_setup_ok = True
    all_hold_ok = True
    for c in corners:
        hw = g(f"timing__hold__ws__corner:{c}", None)
        hv = g(f"timing__hold_vio__count__corner:{c}", 0)
        sw = g(f"timing__setup__ws__corner:{c}", None)
        sr = g(f"timing__setup_r2r__ws__corner:{c}", None)
        sv = g(f"timing__setup_vio__count__corner:{c}", 0)
        mc = g(f"design__max_cap_violation__count__corner:{c}", 0)
        if sv and int(sv) > 0:
            all_setup_ok = False
        if hv and int(hv) > 0:
            all_hold_ok = False
        hws = f"{hw:+8.3f}" if isinstance(hw, (int, float)) else f"{str(hw):>8s}"
        sws = f"{sw:+8.3f}" if isinstance(sw, (int, float)) else f"{str(sw):>8s}"
        srs = f"{sr:+8.3f}" if isinstance(sr, (int, float)) else f"{str(sr):>8s}"
        print(f"{c:22s} | {hws}  | {int(hv):8d} | {sws}  | {srs}  | {int(sv):9d} | {int(mc):6d}")

    print(f"\nALL 9 CORNERS HOLD CLEAN : {all_hold_ok}")
    print(f"ALL 9 CORNERS SETUP CLEAN: {all_setup_ok}")


if __name__ == "__main__":
    main()
