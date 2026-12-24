# SKY130 sizing and equivalence trials

## Results from December 23, 2026 UTC

The local [trial dashboard](../build/sizing/trials.html) compares five estimates.
Build artifacts are local. Regenerate the report using the commands below.
All trials replayed the baseline on nine corners and used its extracted wires.
Setup and hold are minimum slack in ns. Counts are maxima across corners.

| Baseline or trial | Setup | Hold | Slew | Cap | Fanout |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector repair7 | +1.860 | +0.171 | 61 | 0 | 1 |
| Vector v2, 14 drivers | +1.975 | +0.171 | 7 | 0 | 1 |
| Vector v3, plus _2212_ | +1.975 | +0.171 | 0 | 0 | 1 |
| RMSNorm repair5 | -0.481 | +0.170 | 0 | 0 | 5 |
| RMSNorm v1, launch flop | -0.645 | +0.170 | 0 | 0 | 5 |
| RMSNorm path1, three cells | -0.246 | +0.170 | 0 | 0 | 5 |
| RMSNorm path2, six cells | -0.213 | +0.170 | 0 | 0 | 5 |

Vector v3 and RMSNorm path2 passed baseline-to-trial netlist equivalence on
35/35 and 66/66 output bits respectively using TT Liberty. The separate
RTL-to-routed runs left 34 and 65 internal Yosys equivalence cells unproven.
The checker conservatively leaves all outputs unknown on an incomplete proof.
Neither trial is ready for signoff. Legalization, clock fanout repair, rerouting,
new extraction, nine-corner timing and physical verification remain open.

## Resolve local PDK inputs

Use Python 3.11 or newer under WSL. The resolver reads PDK_ROOT or the local
Ciel tree. Use --root to select a specific PDK directory if multiple versions
exist. The standard profiles are SKY130 HD, GF180D 9-track 5 V and IHP 1.2 V.
Verify that the selected library matches the design. The resolver checks file
presence and nonzero size for those profiles. A verification file path does
not establish that the deck executes or covers every rule. The ASAP7 cache
is checked against tools/asap7_assets.sha256. It has no bundled signoff decks.

    python3 tools/neon_pdk.py sky130A --require magic
    python3 tools/neon_pdk.py gf180mcuD --require klayout
    python3 tools/neon_pdk.py ihp-sg13g2
    python3 tools/neon_pdk.py asap7

## Screen edits on copies

Use only trusted netlists, Tcl constraints and PDK views. OpenSTA must be on
PATH or supplied via --sta. Each output directory must be new. The snapshot
uses flat TOP.nl.v, TOP.sdc and TOP.{min,nom,max}.spef inputs under sta.
The optional --resolved recovers the original output load for the default
LibreLane SDC when serialization rounded it. The recorded 33.442 fF load
became 0.0334 pF in the exported SDC, hiding two vector slew violations.
The trial writes a separate precision.sdc. The original is unchanged.
RMSNorm v1 used the exported SDC and matched the baseline within tolerance.

    d=build/b5-watch/a5-snapshot
    python3 tools/neon_sizing.py vec_add_fp32 --target slew \
      --stage "$d/a5_repair7/57-openroad-stapostpnr" --metrics "$d/a5_repair7.json" \
      --inputs "$d/sta" --resolved "$d/sta/vec_add_fp32.resolved.json" \
      --def "$d/vec_add_fp32.def" --out build/sizing/vector-new

The default selects a single output driver per failing net and the next
numeric drive variant present in all three Liberty files. It skips unresolved
outputs. Naming alone cannot establish equivalence. Repeat --instance NAME
to override the automatic set with an explicit list. Vector v3 used the v2
edits plus _2212_. RMSNorm path1 used place1690, place1689 and _05718_.
Path2 added place1701, _05692_ and _05694_. Use --target setup for RMSNorm.

The tool requires matching baseline counts and worst slack within 0.00001 ns.
The regressions list flags new or deeper negative slack and increased counts.
Inspect the dashboard for reduced positive slack as well. Physical checks,
layout legality and changes in wire delay are outside the estimate.

    python3 tools/neon_trial_report.py build/sizing/*/result.json --out build/sizing/new-report.html

## Check the changed netlist

Source env.sh for Yosys. Use the TT library path from the PDK resolver.
Each run stores its input digests and proof files in a fresh directory.
The equiv engine cleans internal aliases, merges identical logic and uses
Yosys equiv_simple with short cones and undefined-state modeling. It requires
equiv_status -assert and matching output coverage. It uses the existing
flattening, physical-cell removal and async2sync preparation in neon_lec.py.
A timeout, an unresolved bit or a port mismatch cannot pass. See coverage.json
when the gold design was successfully elaborated.

    source env.sh
    python3 tools/neon_lec.py --engine equiv --top vec_add_fp32 \
      --rtl "$d/sta/vec_add_fp32.nl.v" --liberty "$TT_LIB" \
      --netlist build/sizing/vec_add_fp32-v3/vec_add_fp32.trial.v

For RTL-to-routed comparison use the original .sv file as gold and .nl.v as
the gate netlist. Include --param PIPE_STAGES=2 for this vector configuration.
The split-net EQY trial timed out in partitioning at 150 seconds.

## GF180D status

The c2_resume_render metrics and Magic report are saved under build/b5-watch
as gf-resume-final.json and gf-resume.magic.rpt. KLayout, route DRC, LVS and
XOR reported zero. Magic reported 32 M3.1 width markers and 58 V3.3i - V3.3
overlap markers. Check their coordinates against actual metal and macro
boundaries before deciding whether any are abstraction artifacts. No waiver
was applied. Worst slew count was 46 and worst cap count was 16.

