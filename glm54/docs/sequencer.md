# WP-2.2 · Stage loop sequencer

[stage_loop_sequencer.sv](../rtl/ctrl/stage_loop_sequencer.sv) controls
one visit to a physical stage. Set MINI=1 for the three-stage model.
An active-low asynchronous reset cancels the visit. Each valid/ready
pair transfers once on a rising edge. Present the request fields with
valid and hold them until ready. Start and acceptance readiness depend
on the payload.

1. Supply stage_i, pass2_i, count_i (1–4), the current exclusive KV tail,
   the commit epoch to broadcast, and draft_k_i (0–3) for the next bundle.
   Invalid stages, pass two outside the core, counts outside 1–4 and
   bundles whose exclusive end exceeds 0xfffff are refused. The host
   must reset or rebase before the 20-bit tail would wrap.
2. Accept each op_valid request with op_ready. Pulse done_i on a later
   edge when the work completes. Only one operation may be outstanding.
   Each stage visits layers 2s and 2s+1. Dense selection uses the physical
   layer number. Tokens occupy the low count_i mask bits.
3. At the loop entry save the residual on the first layer of each pass.
   Pass two requests index replay. The exit issues a separate gate
   operation after its second layer using the same layer ID. Scratchpad
   transport and beta selection belong to the datapath.
4. The sampler waits for accept_valid with accepted_i in 1..count_i.
   It holds the packed [KV rollback command](SPEC.md) until the broadcast
   interface accepts it, including on full acceptance. The command uses
   epoch_i and tail_i + accepted_i. It then issues draft_k_i serial,
   single-token draft operations with zero-based indices.
5. Accept route_valid to finish. packet_o, destination_o, next_phase_o
   and next_count_o describe the next visit. Stage 26 returns to 13 on
   pass one and advances to 27 on pass two. Stage 38 returns to zero
   with draft_k_i + 1 tokens. Mini uses 1 → 1, 1 → 2 and 2 → 0.
   The sequencer supplies control metadata. Packet framing, KV storage
   and generation of the acceptance decision are separate blocks.

## Reproduce

```bash
source env.sh
SIM=icarus python3 -m pytest -q glm54/tb/test_stage_loop_sequencer.py
SIM=verilator python3 -m pytest -q glm54/tb/test_stage_loop_sequencer.py
mkdir -p build
(cd glm54/formal && sby -f --prefix ../../build/glm54_ctrl sequencer.sby)
bash tools/bench_asap7.sh glm54-sequencer
```

Both simulators traversed full and Mini schedules for all ten legal
width/acceptance pairs with stalls. Formal checks cover output stability,
control exclusivity, legal layer ranges, rollback counts and return routes.
Progress requires downstream acknowledgments. The full controller mapped
to 59.85 µm² with 246.56 ps estimated delay on ASAP7 RVT TT before routing.
