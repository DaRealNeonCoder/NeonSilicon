# Local ASIC analysis and recovery

Run commands from the repository root with Python 3.11 or newer.

## Rank post-route failures

Pass a single LibreLane post-PnR STA stage containing one directory per corner.
Each directory must include checks.rpt and violator_list.rpt. Use --metrics
to verify the corner set and raw row counts against the matching final metrics.

    python tools/neon_triage.py RUN/57-openroad-stapostpnr --metrics RUN/final/metrics.json --top 10
    python tools/neon_triage.py RUN/57-openroad-stapostpnr --metrics RUN/final/metrics.json --def RUN/final/def/TOP.def --lef cells.lef --json > findings.json

Rows are ranked within each check by worst slack in native report units.
Timing identity is the launch and capture pin pair. Two internal paths with
the same pair are grouped. Electrical identity is the pin within one check.
JSON retains the worst occurrence per corner with the source file and line.
The text view limits each check to --top rows. Success means the report
was parsed. Use [corner comparison](corner-diff.md) for pass/fail gates.

The optional connectivity reader supports OpenROAD COMPONENTS and NETS
and standard cell MACRO/PIN directions from one LEF. It excludes SPECIALNETS.
Only explicit cell OUTPUT pins appear in outputs. Missing directions, input
ports or unresolved names can leave outputs empty. Use the same run and
library for all inputs. A shared launch pin alone does not establish root cause.

### SKY130 repair targets

The local snapshot in build/b5-watch/a5-snapshot has two 57-openroad-stapostpnr
directories under a5_repair5 and a5_repair7, matching JSON files, hd.lef and
the two routed DEF files. The reports matched all five check counts in every
corner. All reported pins mapped to nets.

| Run | Finding | Next experiment |
| --- | --- | --- |
| RMSNorm repair5 | All 48 distinct setup pairs launch at _10843_/Q on sel_xy2_q. Worst slack is -0.480561 ns to _10774_/D. | Compare launch delay, select distribution and downstream logic delay before choosing buffering or RTL changes. |
| RMSNorm repair5 | Five fanout pins fail across nine corners. Worst is place1895/X at 11 loads against 8. | Inspect the five affected nets after placement. |
| Vector repair7 | 61 distinct slew pins span 14 nets. Worst is _2726_/A on _0145_, driven by _2723_/Y, at 1.052043 ns against 0.75 ns. | Inspect the driver's strength, load and extracted wire RC before sizing. |
| Vector repair7 | clkbuf_0_clk/X on clknet_0_clk exceeds fanout by 10 in every corner. | Check the clock tree branching and recheck skew and hold after any CTS change. |

## Recover an ASAP7 global checkpoint

Use a completed global-route directory with cts.sha256 and global.sha256.
Run pack in the producing environment before changing tools or flow inputs.
The manifest captures the top, reported OpenROAD version, and hashes of the
flow scripts, constraint script and pinned ASAP7 asset list at pack time.
The archive holds both ODBs, route guides and CTS/global metrics.
It does not bundle a PDK or attest to the original tool installation.

    python tools/neon_checkpoint.py pack tile.tgz RUN --top mxdot_gemm_tile
    python tools/neon_checkpoint.py verify tile.tgz --top mxdot_gemm_tile
    python tools/neon_checkpoint.py restore tile.tgz NEW_DIR --top mxdot_gemm_tile
    bash tools/route_checkpoint.sh mxdot_gemm_tile --resume-global NEW_DIR

Use --openroad PATH if the executable is outside PATH. Verification without
--top checks the archive contents only. Use trusted archives and compare
a separately stored transfer digest when moving between machines. Restore
requires a new directory under an existing parent. Interrupted detailed
route and STA logs are excluded so stale completion markers cannot skip
those steps. The existing route script locks the local checkout during replay.
Check remote jobs separately before restarting in another workspace.

The older Colab backup uses backup.sha256 and has no environment record.

    python tools/neon_checkpoint.py verify build/b5-watch/neon-global2.tgz --legacy

This archive was restored to build/b5-watch/recovered-global and both
checksum lists passed independently. The original OpenROAD build and flow
compatibility remain unverified. Detailed routing still needs a replay.

## Assess incremental ECO runtime

The neon_eco.py JSON report records selected_nets and retained_nets before
routing. Detailed routing can change additional nets. These counters alone
cannot establish that every other wire stayed fixed.

turnaround_fraction is elapsed OpenROAD time divided by the baseline full
PnR runtime. turnaround_under_10pct uses a strict comparison before rounding.
These fields are null without a successful run, positive baseline and elapsed
times, at least one selected net, fresh ODB and extracted SPEF, and a fresh
clean detailed-route report. A timing or physical signoff failure must still
be reviewed separately. A failed process has no speedup. File freshness uses
file identity, timestamps and size, so use separate directories for concurrent jobs.

## Regression tests in WSL

    source env.sh
    python3 -m pytest -q model/test_neon_triage.py model/test_neon_checkpoint.py model/test_neon_eco.py model/test_neon_corner_diff.py

