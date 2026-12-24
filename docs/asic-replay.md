# Physical replay and queue recovery

## Monitor routing and control concurrency

    python tools/neon_route_watch.py build/sizing/vec-replay2 build/sizing/vec-replay3 build/sizing/vec-replay4

Use --json for per-iteration history and log age. Last and best count
completed detailed-route iterations only. Step % applies to the current
iteration. A plateau means three or more completed iterations without
improving a positive best count. The monitor does not stop jobs. Log age
alone cannot establish whether a process is alive or hung.

New detailed replays under Linux take a lock in the parent output directory.
The launcher also checks /proc for older sibling OpenROAD replay processes.
Use --min-free-mib 1024 to wait until MemAvailable reaches 1 GiB, or choose
a value appropriate to the top. This checks admission only and reserves no
memory. --parallel explicitly bypasses serialization. Global-only replays
do not take the detailed-route lock. The process.json duration excludes
queue time. An exit code of zero alone cannot establish route cleanliness.

## Post-route timing

With OpenROAD and OpenSTA on PATH, use a fresh output directory and the
constraints for this exact routed database. For example, after replay6
finishes successfully, run the following from the repository root.

    python3 tools/neon_postroute.py extract vec_add_fp32 build/sizing/vec-replay6/routed.odb \
      build/sizing/vec_add_fp32-v3/precision.sdc build/sizing/vec-replay6/timing

The extract command generates a Verilog netlist and three new SPEFs from
the ODB. It checks the top, routing completeness and matching SPEF net sets.
It runs nine STA corners and records input hashes, corner metrics and worst
values in electrical.json. Exit 0 means the five electrical checks pass,
1 means a measured violation, and 2 indicates an input or tool error.
Review antenna and DRC reports independently. Matching SPEF inventories
cannot establish complete parasitic annotation or foundry signoff.

The archive command checks existing baseline logs, Tcl input names and
final metrics. It does not rerun extraction or verify the original file
contents against historical hashes. Exit 0 indicates agreement even if
the matched baseline has violations.

    d=build/b5-watch/a5-snapshot
    python tools/neon_postroute.py archive vec_add_fp32 "$d/sta" build/sizing/vec_add_fp32-v3 \
      "$d/a5_repair7.json" build/sizing/vec-baseline-check.json

The repair7 vector and repair5 RMSNorm archives matched nine corners each.
Their SPEFs contained 2,687 and 7,453 distinct nets respectively in each
extraction. The saved reports are build/sizing/vec-archive.json and
build/sizing/rms-archive.json. These results describe the original layouts.

## Vector repair7 sizing replay

The input is a copy of the original SKY130 DEF plus the 15 edits from
[vector v3](asic-sizing.md). Use Python 3.11+ in WSL and put OpenROAD on PATH.

    python3 tools/neon_replay.py build/sizing/vec_add_fp32-v3 \
      build/b5-watch/a5-snapshot/vec_add_fp32.def build/sizing/fresh-global --global-only

Omit --global-only and use a new output directory for a detailed routing trial.
The original layout remains unchanged. The replay checks the old cell master
and drive family, removes fillers, changes the selected masters, legalizes,
and compares signal endpoints before and after placement. It requires a
fresh output directory.

| Experiment | Nets selected | Nets retained |
| --- | ---: | ---: |
| Original detailed placement | 2,036 | 651 |
| Preserve mirrors of stationary cells | 72 | 2,615 |

OpenROAD normalized 1,100 stationary cell orientations during legalization.
The ECO flow now restores left/right mirrors on stationary placed instances
before checking placement. The previous name-based global route selection
also missed the escaped bus net g_pipe2.mid_sum_28[27]. OpenROAD build
dcf36133 provides grt::add_net_to_route, which accepts the OpenDB object
directly. The corrected trial in build/sizing/vec-replay5 matched all
72 selected names to the guide with no extras. The detailed replay is
queued as vec-replay6. Earlier detailed experiments used the old bus lookup.

The replay writes audit.json after checking guide coverage. For detailed
runs the audit compares the NETS sections from the same OpenROAD DEF writer.
It ignores branch order and whitespace. This is a comparison of serialized
routes, not a geometric XOR. Check route.drc, antenna.rpt and the log even
when the replay exits successfully. The experiment does not refill, run
extraction, or perform final signoff. The C4 turnaround gate remains open.

## Colab recovery on 2026-12-23

Both earlier runtimes were gone when checked. No GEMM final metrics were recovered.
Replacement CPU sessions use LibreLane source 64ef80802d3d189b476636d2a6b17888c03304ee.
The original synthesize.py invokes the SAT share pass unconditionally.
The experiment patches a private copy to honor SYNTH_SHARE_RESOURCES,
sets that option false, and keeps opt_share. This changes synthesis and
may increase area. Keep results separate from the verified benchmark set.

    python3 tools/neon_gemm_trial.py ihp-sg13g2 --source /content/librelane \
      --repo /content/q23 --pdk-root /root/.ciel --out /content/q23/fresh-trial

Run with the LibreLane development shell Python. The output directory must
be new. trial.json records the command and input hashes. NEON_SKIP_SAT_SHARE
in the flow log verifies that the experiment reached the patched branch.

* neon23tile runs IHP GEMM, followed by SKY130 after /content/q23/gemm.exit
  exists. Check /content/q23/sky/status and /content/q23/sky/gemm.log.
* neon23gf runs GF180D GEMM and the MBIST continuation. The original MBIST
  reached KLayout render and failed with multiple top cells. The resume uses
  the step 57 state, starts at KLayout.StreamOut, and selects KLayout as
  the primary GDS writer. Check /content/q23/mbist/resume.log and resume.exit.
* Both sessions use /content/q23/gemm.log and gemm.exit. Exit files indicate
  termination. Inspect their values and final metrics before accepting results.

## GF180D Magic diagnosis

The MBIST simulation printed AUTOMBIST_ALL_PASS. The resumed step 07 state
shows zero route DRC and XOR differences, 14 slew violations, one cap
violation, zero fanout violations and two M3.1 markers. Pending downstream
checks are not implied by those intermediate metrics.

The two adjacent MBIST width markers form one rectangle from (118.435, 30.995)
to (206.985, 31.165) micrometers relative to the macro origin (110, 110).
All 16 north-facing SRAM banks have that same rectangle after merging
their two adjacent M3.1 markers and subtracting the configured origins
(55 + 475 * column, 75 + 285 * row). This accounts for 32 cluster markers.
See build/queue23/m3-offsets.json and build/queue23/mbist-magic.rpt.
Confirm the source by checking the isolated macro view against the top-level
routing before considering a waiver. The 58 Via3 overlap markers are separate.


## December 23 evidence and replay diagnostics

Run the optimizer audit with a fresh output path.

    python tools/neon_autotune.py audit build/d2_colab_pareto2 build/d2_live_retry --output build/queue23/d2-review.json

Only SKY130 e2m1_mul_asic trial 3 qualified in the recovered three-trial
study. Trial 1 had 11 slew violations and trial 2 lacked metrics. The
separate GF180 retry lacked required KLayout evidence.

The saved vec_add_fp32 A5_next database matched the earlier logs in all
nine corners after fresh extraction. Worst setup was +1.099771 ns and
hold +0.175082 ns with seven slew violations. Replay 6 stopped during
pin access. On the Linux host, check visible stdout writers with

    python3 tools/neon_route_watch.py --check-local build/sizing/vec-replay6

A missing writer can also mean the process is outside the visible namespace.

## GEMM failure diagnostics

    python3 tools/neon_flow_log.py /content/q23/gemm.log /content/q23/sky/gemm.log

The reader checks the last MiB and a sibling .exit marker. Missing or
stale markers leave state unknown. Zero exit alone cannot verify a benchmark.
IHP and SKY130 both recorded ABC killed with code 137 and driver exit 2.
GF180 exited 2 in synthesis. Its session was unavailable for further diagnosis.

Future Linux GEMM trials write resources.json on driver return. The child
peak RSS includes earlier children such as preflight. The cgroup counter
deltas can include other jobs. Neither metric establishes the cause of a kill.

The physical MBIST run ended with clean KLayout, LVS and XOR, two Magic
markers, 14 slew violations and one capacitance violation. Signoff remains open.

## GEMM fast mapping queue

Use a fresh output directory and the matching LibreLane 3.0.17 sources.

    python3 tools/neon_gemm_trial.py ihp-sg13g2 --fast-map --source /content/librelane --out trial_fast --pdk-root /root/.ciel

The isolated copy uses Yosys ABC -fast for library mapping in place of
the generated DELAY 2 script. LibreLane still generates the script and
logs its path. Check the patched synthesize.py and trial.json to identify
the mapping mode. Timing and area can change. Keep the experiment separate
from verified evidence until the full flow and benchmark checks pass.

On neon23tile the /content/q24 queue runs ihp-sg13g2 then sky130A, even
if the first trial fails. On neon24gf the same directory holds gf180mcuD
after tool and PDK setup. Check status and each PDK's gemm.log, gemm.exit
and trial/resources.json. The GF180 recovery script only retries setup if
the first launcher exits before creating the design run directory.

## Inspect intermediate LibreLane metrics

    python3 tools/neon_flow_log.py /content/q24/*/gemm.log /content/q24/*/trial/asic/*/runs/*

The highest numbered directory identifies the latest step seen on disk.
The report takes all metrics from one readable state_out.json and records
its path. A partially written state appears under unreadable. A missing
exit marker leaves the driver state unknown. Check process activity separately.
The state can carry estimates from earlier steps, so timing before placement
or routing is provisional.

The log report includes log_age_s and last_buffer_progress. For OpenROAD
buffering tables it reports the latest complete row, including counts of
pins remaining, buffers inserted and removed, and area change within that
pass. A new table resets the counts. This describes one buffering pass
only. A quiet log alone cannot establish that a process has stopped.

pins_processed_pct is calculated from the initial and remaining pins in a
single table. It is omitted when the denominator is missing or zero.
last_odb_progress reports one import milestone. Multiple steps can reload the
same design, so these counts are never summed. The placement field reports
the latest complete GPL-0101 row from the current step and its own log age.

Compare two saved reports in chronological order with

    python tools/neon_flow_log.py --compare earlier.json later.json

Changed fields show the previous and current values. The comparison ignores
log ages and matches exact paths. Keep distinct run tags for retries and use
reports from the same session. The tool cannot detect path reuse across VMs.

The GF180 OpenROAD run reported out of memory at global placement iteration
608 despite zero kernel OOM kills. The retry uses the step 27 state_out.json
with a separate gemm_light_placement tag. For fresh experiments pass
--light-placement to neon_gemm_trial.py to turn off timing and routability
optimization during global placement. This may change congestion and slack.
Keep results provisional until routing and signoff finish.

## Preserve a completed LibreLane step outside Colab

Run the packer inside the VM with a fresh output directory. It reads the
state and referenced files, including corner maps. Use the trial root that
contains the run and a completed state from that same trial.

    python3 tools/neon_colab_pack.py "$trial" "$state_out" /content/save
    # On the local machine with the authenticated Colab CLI
    mkdir -p build/save
    colab download -s "$session" /content/save/manifest build/save/manifest
    python3 tools/neon_colab_fetch.py "$session" /content/save build/save
    (cd build/save && sha256sum -c manifest && cat part-?? | tar tzf -)

Retry the fetch command to reuse verified parts. Use a fresh local folder
for each checkpoint. Backups are explicit and only survive VM loss once
downloaded. They do not include LibreLane dependencies or PDK installations.

The December GF180 step 27 backup is in build/rescue27 with the corner SDF
and step configuration in build/rescue27/sdf. Verify both manifests before
restoring. Extract each stream into the same fresh trial directory at
/content/q24/gf180mcuD/trial because the state uses absolute paths. Restore
LibreLane 3.0.17 and GF180MCU 54435919abffb937387ec956209f9cf5fd2dfbee.
The resume command is in build/queue23/neon24gf_retry25.py. Use only the
LibreLane command with a new run tag on a restored VM.

## Automatic Colab checkpoint collection

Run from the local Linux environment with the authenticated colab CLI.

    python3 tools/neon_colab_watch.py neon24gf \
      'q24/gf180mcuD/trial/asic/*/runs/gemm_light_placement' \
      'q26/*/trial/asic/*/runs/gemm_no_sat_share' --hours 6 --interval 240

The collector reads completed floorplan, global placement, detailed placement,
CTS, global routing and detailed routing states. Customize the exact step
names with --milestones. A poll can start one background archive. Later
polls fetch completed manifests. The verified marker records the state path
after all local chunks pass SHA-256 checks. Earlier snapshots stay intact.
Use --exclude-state with the absolute path for a separately saved checkpoint.

The local machine and process must stay up. The watcher stops after five
consecutive poll errors and reserves 6 GiB locally by default. Check the
watch log for failures. A remote directory without a manifest can indicate
an unfinished or failed pack. Inspect /content/neon_saved/<key>.log before
retrying. A successful download does not prove that a new VM can resume.

The GF180 global placement archive is in build/colab-saved/neon24gf/gf-placement.
Use its state_out.json in gemm_light_placement/01-openroad-globalplacement
to resume at Odb.WriteVerilogHeader with a new run tag and the same
placement settings. The earlier step 27 archive remains available.

## Check progress between milestones

The Colab watcher saves timestamped JSON snapshots under
`build/colab-saved/<session>/progress/` whenever it finds run directories.
These contain the latest step seen and selected metrics from the most recent
readable completed state. A poll can save progress even if no archive is ready.
Use `python tools/neon_flow_log.py --compare earlier.json later.json` on two
snapshots from the same session. Progress JSON cannot restart a run.

The neon28run queue resumes GF180 and SKY130 from global placement with a
single slow corner for resizer operations and the configured STA corners.
The queue then runs IHP from RTL. Check `/content/q27/move.status` on that
VM. The collector runs separately from the interactive terminal for up to
11 hours. It also watches post-placement repair. Its local log is
`build/colab-saved/watch28.log`. The host must remain awake and online.
