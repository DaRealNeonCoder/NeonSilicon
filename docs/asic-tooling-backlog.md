# ASIC tooling backlog

Use local development time while Colab runs physical design. Start with the
three P0 items. Extend existing tools where possible.

| Priority | Work | First acceptance test |
| --- | --- | --- |
| P0 | Timing violation analyzer | Parse OpenSTA reports, rank failing paths and drivers by slack, and group recurring slew, cap and fanout violations across corners without counting a pin twice. Trace results back to report lines. |
| P0 | Incremental ECO (C4) | Replay the scoped global router in neon_eco.py. Compare changed and untouched nets after detailed routing, recheck timing and physical gates, and measure ECO wall time against the same full PnR run. Target under 10%. |
| P0 | PnR checkpoint manager | Save ODB, guides, constraints, tool and PDK versions, and checksums. Test interrupted ASAP7 recovery, reject mismatched inputs and resume without duplicating live jobs. |
| P1 | Automated timing closure (A5) | Try targeted buffering, cell sizing and placement changes on a copy. Compare all nine corners and physical checks against baseline before promotion. |
| P1 | Formal partitioning (B1) | Extend neon_lec.py with per-bit or combinational partitions for routed vector addition. Require proof coverage of every output and report unknown partitions separately. |
| P1 | PDK abstraction | Resolve and validate libraries, corners and available verification decks for SKY130, GF180, IHP and ASAP7. Report unsupported checks explicitly. |
| P2 | ASIC dashboard | Display stage progress, PPA, corner failures and evidence links with run identifiers. Distinguish stale results from active retries. |
| P2 | Design-space exploration (D2) | Extend the existing Pareto search to repeatable multi-design runs. Compare like-for-like PPA and record failed trials and constraints. |

## Available locally

[Physical replay and Colab recovery](asic-replay.md) records the vector
placement fix, global-route audit, isolated GEMM synthesis experiment and
GF180D marker comparison.

[Sizing and equivalence trials](asic-sizing.md) covers the PDK resolver, nine-corner sizing estimates, per-bit proof coverage and the local trial dashboard. Physical replay, RTL equivalence and live dashboard integration remain open.

[Local ASIC analysis and recovery](asic-local-tools.md) covers the three P0 tools,
commands, regression tests and the specific A5 nets to investigate.

* Timing triage passed count checks on both nine-corner SKY130 runs. It also
  parsed the three-corner IHP GPT-OSS run. Optional DEF and LEF tracing maps
  the SKY130 vector slew failures to 14 nets.
* The ASAP7 global checkpoint was restored and verified locally. The old
  archive lacks environment metadata. Routing replay and cross-machine
  duplicate-job prevention remain open.
* ECO reporting rejects stale artifacts and tracks the strict runtime target.
  Detailed-route locality and the measured under-10% gate remain open.

[Corner comparison](corner-diff.md) compares two LibreLane final metrics files.
The initial and margin vector archives exercise nine corners. Run
`python -m unittest model.test_neon_corner_diff` for the five regression tests.
Use tools/neon_triage.py for path and pin detail beyond these aggregate metrics.

## Colab snapshot, 2026-12-23 01:36 UTC

Nine corners per SKY130 run. Slack is the minimum in ns. Counts are maxima
across corners. Both runs reported zero route, Magic and KLayout DRC errors,
XOR differences, LVS errors and antenna violations. Neither cleared all gates.

| Candidate | Setup | Hold | Slew | Cap | Fanout |
| --- | ---: | ---: | ---: | ---: | ---: |
| vec_add_fp32 a5_repair7 | +1.860 | +0.171 | 61 | 0 | 1 |
| rmsnorm_lut a5_repair5 | -0.481 | +0.170 | 0 | 0 | 5 |

Both worst setup results and the vector worst slew count occurred at
`max_ss_100C_1v60`. Inspect vector drivers and RMSNorm setup paths first.
Source files on b5tile were under `/content/signoff_vec6/vec_add_fp32/runs/a5_repair7/final/metrics.json`
and `/content/signoff_sky5/rmsnorm_lut/runs/a5_repair5/final/metrics.json`.

