# NeonGrid

See the [SRAM variant and updated HBM performance comparison](NEONGRID_SRAM.md) for the optional resident memory path, dual activation writes, 256-wide scatter and cost estimates. The original configuration below remains available.

[64/128-tile fabric](../rtl/top/neongrid_fabric.sv) · [Cluster RTL](../rtl/top/gpt_oss_grid_top.sv) · [Source list](../rtl/top/neongrid_fabric.f) · [Roadmap](ASIC_ARCHITECTURE_ROADMAP.md)

NeonGrid is a host-scheduled SystemVerilog cluster for batched GPT-OSS-20B decode. A batch holds up to 128 streams. The default cluster processes eight activations against 16 rows, has 64 vector lanes and 64 query heads, and can address a 32,768-token context per stream. External logic supplies the projection schedule, block-quantized activations, normalized routing probabilities and memory responses.

## Run verification

From the repository root in WSL with the OSS CAD Suite installed, run

```sh
source env.sh
make neongrid
```

The target elaborates both fabric sizes with Slang and lints the default cluster and adapters with Verilator. It suppresses mixed timescale, unused output pin and mixed synchronous/asynchronous reset warnings across the existing IP. Hold active-low reset through a rising clock edge. The tests require cocotb, pytest, Icarus and Verilator. Full-fabric elaboration checks wiring and parameter expansion. Numerical simulation covers the components and reduced clusters.

| Test | Scope |
|---|---|
| [Tile](../tb/test_grid_tile.py) | 8 and 16 tokens × 16 rows × 32 elements, E8M0 alignment, held and changing weights, signed extrema, masks and bubbles |
| [Dispatcher](../tb/test_grid_dispatch.py) | 64 and 128 streams, eight and sixteen lanes, random routing, concentrated routing, backpressure and reuse |
| [Integration](../tb/test_neongrid.py) | 2 tokens × 4 rows, 2 KV heads × 2 queries, 2 vector lanes, 16 full pages, all 128 stream IDs. Checks four-channel DMA with skew and replay, routing through FP32 scatter, cache allocation, quantization and attention against Python references. |
| [Interfaces and accumulator](../tb/test_grid_interfaces.py) | Host queue backpressure, multicast rendezvous, skewed AXI bursts, response faults and interleaved FMA against the integer golden model |
| [Schedule](../model/test_grid_perf.py) | Traffic conservation, padding, context scaling and bandwidth floor |

## Projection interface

1. Write activation blocks with `act_write`. The address is bank, stream, then block number. Store 32 signed INT8 elements in low-element-first order and a positive FP32 scale. Use 90 blocks for 2,880 inputs or 128 for 4,096. Avoid writes to an active operand. Two activation banks and the scatter array together hold 4.25 MiB before physical banking.
2. For MoE, pulse `router_clear` and submit 32 FP32 logits in ascending expert ID order. Set `use_router` to select its IDs or supply `route_ids` directly. Submit one route per distinct stream with four distinct IDs and four normalized FP32 probabilities in matching rank order. Assert `route_last` on the last transfer. The 128th transfer automatically ends collection. The dispatcher emits stable groups in ascending expert order. Only lanes in `group_mask` are live. `batch_done` follows the last group and any trailing empty buckets.
3. Submit a descriptor with 1–256 reduction blocks. Each stripe contains `ROWS * TILES` rows. Each row packs 16 bytes of MXFP4 codes (element j low, j+16 high), then one E8M0 byte. Channel c starts at `desc_base + c * stripe_bytes / 4` and steps by a stripe. The four logical channels accept requests independently and must return one ordered response per accepted request. The DMA buffers two descriptors and tracks each channel's completion separately. Prefetch the next descriptor during compute.
4. Assert `run_valid` with the bank and projection controls until `run_ready`. In dense mode supply `dense_stream` and `dense_mask`. Otherwise the current expert group selects the streams. Set `run_replay` to retain a descriptor for another group. Set `run_release` only on the last projection for this group. For example, run gate/up, process the outputs through the vector ports, requantize into the second activation bank, then run down projections. Each run starts with zero FP32 accumulators.
5. Results are token-major then row-major, with a sticky overflow bit per output. Hold `result_ready` low to retain results. For MoE down projections, set `run_scatter` and `run_channel` to weight and accumulate the rows at that channel offset. Keep the row range within 0–4095. The first expert for a stream initializes its sums. Later experts add in ascending ID order. Capture each `sum_valid` write at `sum_addr = (stream << 12) | channel`. The last write per address is the final mixture. Complete each contribution once per stream and channel before advancing its group.

## KV and attention

The lifecycle port queues 128 commands. Use op 0 to open a stream, 1 to reserve one position across all layers and 2 to retire. Completions are ordered. Wait for `cmd_done` and check `cmd_error` before using the new length. Quiesce outstanding accesses before retiring a stream. Address lookups proceed independently. A lookup on the same edge as a lifecycle update sees the previous state.

Odd layers share a physical page allocation per 16 positions, with separate data for each of the 12 layers. The default pool holds 262,144 such pages. Even layers reuse eight reserved pages per stream modulo the 128-position window. Older lookups miss. A background walker releases full pages after retirement. The command FIFO may wait for the walker when retiring another stream, reopening the same ID or waiting on a depleted pool. `kv_byte_offset` is relative to the external cache base and valid only with `lookup_done && lookup_hit`.

Each cached position holds 1,024 bytes. The KV store converter rounds signed Q8.8 to INT8 in units of 1/32 with ties away from zero and saturation. Supply queries in that same INT8 format. Start an attention frame with a positive context length, stream ID, queries and FP32 sink logits. Present one ordered key/value vector per KV channel per position. Channels can arrive independently and prefetch one position across frame boundaries. Keep the same stream order on all channels. Eight queries share each KV head at default width.

Scores use the exact signed dot divided by 8,192. Each query has an independent FP32 online softmax with sink. The value path truncates coefficients to 24 fractional bits and uses signed 48-bit accumulators. Each output handshake returns eight Q8.8 elements per head. Chunks 0 through 7 cover the 64 dimensions. [The reference](../model/neongrid.py) specifies rounding. End-to-end model accuracy for this INT8 choice still needs evaluation.

## Fabric and tensor layout

`neongrid_fabric` uses one or two 64-tile clusters (`C=1/2`). Each has eight token lanes, 1,024 physical rows, three interleaved row groups and 128 FP32 scatter banks. Each cluster has its own lifecycle table and vector engine. Allocate disjoint KV regions and split streams evenly. Each of the `ENGINES` attention engines handles one independent frame. The default is eight per cluster. A 16-engine configuration trades more area for lower attention latency.

For each K block, store three consecutive stripes in row order. Each stripe contains 1,024 rows × 17 bytes. Pad output rows to 3,072 with zero weights. `desc_blocks` counts K blocks before interleaving. Results are token-major and then group-major. `sum_addr` names the first channel of a 128-wide aligned write. Keep the first 2,880 channels of each expert output. The single-tile cluster retains a one-group, scalar-scatter compatibility mode.

Each cluster issues identical weight descriptors, even when route loads differ. For each expert and projection, step through its token groups with `run_release=1`, keeping `run_replay=1` until the last group. On the last group of gate or up, set `run_rewind=1` to revisit that expert for the next matrix. On the last group of down, leave rewind low and advance. An empty local expert consumes the corresponding descriptor with a masked dense run. Both clusters must participate. Mismatched addresses latch a fault and stop that stack until reset.

The read bridge maps a 17,408-byte aligned stripe across four stack interfaces. Stack s receives offset s × 4,352. It has 17 logical read ports with 512-bit beats. Port p stores bytes p × 256 through p × 256 + 255 of the stack fragment. All ports issue four-beat INCR reads at the same local byte address, stripe index × 256. The ports use one ordered ID. Skew between returns is allowed. Discard results and reset on a fault. These are digital controller-side ports. A physical memory controller must map the logical ports to the HBM channels.

The 32-entry command FIFO per cluster accepts one 128-bit ready/valid beat. Bits 127:126 select the opcode. The following fields are listed from least to most significant. Zero unused bits.

| Opcode | Payload |
|---|---|
| 0 | stream [6:0], lifecycle operation [8:7] |
| 1 | stripe-aligned base [37:0], K blocks [46:38], layer [51:47] |
| 2 | dense, bank, replay, release, scatter, rewind [5:0] in ascending bit order, first channel [17:6], dense mask [25:18], eight stream IDs [81:26] |
| 3 | Reserved, raises invalid_cmd |

Keep descriptors ahead of dependent runs in the FIFO. The controller rejects invalid descriptor lengths or alignment and invalid scatter offsets. Keep activation data stable throughout the run. Bulk data paths are internal interfaces for local tensor storage and forwarding.

## Throughput and limits

Run `python tools/grid_perf.py --context 2048` for the current schedule. Add `--engines 16` to evaluate the wider attention option. The roadmap baseline of 10,180.3 aggregate tok/s is reproduced by `python tools/perf_sim.py --batch-sweep --all-mxfp4 --scalar-lanes 64 --seq-len 2048`. That older model treats arrays as ideal GEMV units. The following projections use a new schedule and different hardware. Use the cycle measurements below for a direct RTL comparison.

| 2,048 context, INT8 KV, all-MXFP4 | 64 streams | 128 streams |
|---|---:|---:|
| 64 tiles, 8 attention engines | 12,399 | 16,764 |
| 128 tiles, 8 engines per cluster | 15,758 | 24,784 |
| 128 tiles, 16 engines per cluster | 17,291 | 28,815 |

The model assumes 1.5 GHz, 4.224 TB/s shared bandwidth and 100 ns startup per descriptor. It charges padded weights, a seeded top-four routing workload, the slower shard per expert, DMA double buffering, activation writes, KV reads and writes, vector work and the longer softmax branch. Weight sharing saves a second read. It does not multiply bandwidth. At batch 64 the step moves 11.53 GB of weights and 1.71 GB of KV, which alone limit throughput to about 20,421 tok/s. The model assumes local tensor forwarding, ready commands and no additional stalls for quantization, routing logits, KV translation, crossbars, sampling or host synchronization. It excludes prefill.

Verilator measured 1,800 → 275 cycles for K=2,880 and 2,560 → 389 for K=4,096, from accepted launch to the first valid result with weights already buffered. Three row groups take 277 and 391 cycles respectively. The feedback stages preserve FP32 block order. The new attention path overlaps the previous eight weighted-value chunks with the next dot and softmax recurrence.

With the cached ASAP7 RVT TT libraries, `bash tools/bench_grid.sh` maps the old FMA at 495.56 µm² and 2,123 ps and the three-context accumulator at 636.20 µm² and 2,374 ps. These are single-block ABC estimates. There is no 1.5 GHz timing closure. At a hypothetical 421 MHz based only on the latter delay, `--context 2048 --engines 16 --ghz 0.421` gives 10,463 aggregate tok/s at batch 128. Neither clock is a measured full-chip frequency.

Remaining work includes the physical PCIe Gen6 endpoint and HBM3E controller/PHY, macro banking and interconnect, autonomous tensor scheduling, model-quality validation with quantized KV, and full-chip placement, routing, timing and power signoff. The fabric has no demonstrated silicon throughput.
