# NeonLoop-54 Frozen Interface & CSR Specification (`v1.0.0`)

> **AUTO-GENERATED** by `tools/glm54_specgen.py` from [`glm54/docs/spec.json`](spec.json).  
> Do not edit by hand. Modify `spec.json` and run `python3 tools/glm54_specgen.py`.

* **Target Model:** `zai-org/GLM-5.4` (`GlmLoopForConditionalGeneration (Loop-MoE-MLA-DSA)`)
* **Generated SV Package:** [`glm54/rtl/glm54_pkg.sv`](../rtl/glm54_pkg.sv)
* **Generated Python Types:** [`glm54/model/glm54_types.py`](../model/glm54_types.py)

---

## 1. Model & Pod Constants

| Parameter | Full `GLM-5.4` (`MODEL_*`) | `GLM-5.4-Mini` (`MINI_*`) |
| :--- | ---: | ---: |
| `hidden_size` | `6144` | `192` |
| `vocab_size` | `154880` | `1024` |
| `num_hidden_layers` | `78` | `6` |
| `loop_prelude_layers` | `26` | `2` |
| `loop_layers` | `28` | `2` |
| `loop_cycles` | `2` | `2` |
| `loop_coda_layers` | `24` | `2` |
| `effective_layers` | `106` | `8` |
| `first_k_dense_replace` | `3` | `1` |
| `intermediate_size` | `12288` | `384` |
| `moe_intermediate_size` | `2048` | `128` |
| `n_routed_experts` | `256` | `16` |
| `num_experts_per_tok` | `8` | `2` |
| `n_shared_experts` | `1` | `1` |
| `num_attention_heads` | `64` | `8` |
| `q_lora_rank` | `2048` | `64` |
| `kv_lora_rank` | `512` | `32` |
| `qk_nope_head_dim` | `192` | `16` |
| `qk_rope_head_dim` | `64` | `16` |
| `v_head_dim` | `256` | `32` |
| `index_n_heads` | `32` | `4` |
| `index_head_dim` | `128` | `32` |
| `index_topk` | `2048` | `16` |
| `loop_swa_window` | `128` | `4` |
| `max_context_len` | `1048576` | `256` |
| `mtp_layers` | `1` | `—` |
| `routed_scaling_factor_x10` | `25` | `—` |

### All-SRAM Pod Parameters (`POD_*`)

| Parameter | Value |
| :--- | ---: |
| `pp_stages` | `39` |
| `tp_dies` | `32` |
| `total_dies` | `1248` |
| `layers_per_stage` | `2` |
| `prelude_stages` | `13` |
| `loop_stages` | `14` |
| `coda_stages` | `12` |
| `loop_entry_stage` | `13` |
| `loop_exit_stage` | `26` |
| `sampler_stage` | `38` |
| `torus_x` | `8` |
| `torus_y` | `4` |
| `d2d_ports_per_die` | `4` |
| `mtp_max_tokens` | `4` |
| `tiles_per_die` | `64` |
| `tile_rows` | `16` |
| `vec_simd_lanes` | `64` |
| `sram_total_mb_per_die` | `400` |
| `sram_weight_mb_per_die` | `338` |
| `sram_kv_mb_per_die` | `48` |
| `sram_act_mb_per_die` | `14` |
| `sram_banks_per_die` | `512` |
| `sram_bank_width_bits` | `512` |
| `local_kv_slots_per_die` | `32768` |
| `local_swa_slots_per_die` | `4` |
| `target_clock_mhz` | `1500` |

### Numeric Constants (`NUM_*`)

| Parameter | Value |
| :--- | ---: |
| `mx_block_size` | `32` |
| `mxfp4_elem_bits` | `4` |
| `mxfp4_block_bytes` | `17` |
| `mxfp8_elem_bits` | `8` |
| `mxfp8_block_bytes` | `33` |
| `scale_e8m0_bits` | `8` |
| `scale_nan_code` | `255` |
| `mla_kv_elems_per_tok` | `576` |
| `dsa_kidx_elems_per_tok` | `128` |
| `fp32_bits` | `32` |
| `bf16_bits` | `16` |

---

## 2. Frozen Enums

### `mx_mode_e` (`1` bits)
Compute precision mode for Dual-Mode MXFP4/MXFP8 2D tiles.

| Enumerator | Value | Meaning |
| :--- | ---: | :--- |
| `MX_MODE_FP4` | `0` | MXFP4 E2M1 + UE8M0 (2x weight bandwidth, default for MoE experts) |
| `MX_MODE_FP8` | `1` | MXFP8 E4M3 + UE8M0 (1x weight bandwidth, Attention/Dense/Router/MTP or full-FP8 CSR mode) |

### `layer_phase_e` (`3` bits)
Execution phase within GLM-5.4's 106-effective-layer Loop Transformer.

| Enumerator | Value | Meaning |
| :--- | ---: | :--- |
| `PHASE_PRELUDE` | `0` | Prelude layers 0..25 (Stages 0..12) |
| `PHASE_LOOP_PASS1` | `1` | Looped core layers 26..53 Pass 1 (Stages 13..26; populates Pass-1 DSA Index Cache) |
| `PHASE_LOOP_PASS2` | `2` | Looped core layers 26..53 Pass 2 (Stages 13..26; replays Pass-1 DSA indices + 128-tok SWA) |
| `PHASE_CODA` | `3` | Coda layers 54..77 (Stages 27..38) |
| `PHASE_MTP_DRAFT` | `4` | Local Stage-38 Layer-78 MTP drafting (3x tight loop) |

### `stage_role_e` (`3` bits)
Static pipeline stage role configured via CSR_STAGE_ROLE on each identical die.

| Enumerator | Value | Meaning |
| :--- | ---: | :--- |
| `ROLE_PRELUDE_DENSE` | `0` | Stages 0..1 containing dense FFN layers 0..2 |
| `ROLE_PRELUDE_MOE` | `1` | Stages 2..12 containing prelude MoE layers |
| `ROLE_LOOP_ENTRY` | `2` | Stage 13: buffers entry residual x_0 and accepts Stage-26 Pass-1 loopback |
| `ROLE_LOOP_MID` | `3` | Stages 14..25: interior looped MoE core stages |
| `ROLE_LOOP_EXIT` | `4` | Stage 26: routes Pass 1 back to Stage 13 and Pass 2 forward to Stage 27 |
| `ROLE_CODA_MOE` | `5` | Stages 27..37: coda MoE layers |
| `ROLE_CODA_SAMPLER` | `6` | Stage 38: coda + LM Head + Layer-78 MTP + autonomous Hardware Sampler |

### `d2d_port_e` (`3` bits)
Cardinal + local router ports on the 8x4 planar 2D-Torus wafer-tile.

| Enumerator | Value | Meaning |
| :--- | ---: | :--- |
| `PORT_NORTH` | `0` | Cardinal North D2D link (y - 1 mod 4) |
| `PORT_SOUTH` | `1` | Cardinal South D2D link (y + 1 mod 4) |
| `PORT_EAST` | `2` | Cardinal East D2D link (x + 1 mod 8) |
| `PORT_WEST` | `3` | Cardinal West D2D link (x - 1 mod 8) |
| `PORT_LOCAL` | `4` | Local die injection/ejection port |

### `d2d_vc_e` (`2` bits)
Virtual channels on short-reach D2D flit links.

| Enumerator | Value | Meaning |
| :--- | ---: | :--- |
| `VC_ALLREDUCE` | `0` | Pipelined TP=32 FP32 All-Reduce traffic |
| `VC_DSA_TOPK_LSE` | `1` | SP=32 Global Top-2048 threshold merge & FlashDecoding LSE merge |
| `VC_CTRL_ROLLBACK` | `2` | MTP commit/rollback broadcasts and sync barriers |
| `VC_DATELINE_ESC` | `3` | Deadlock-freedom escape virtual channel across torus wraparound links |

### `coll_op_e` (`2` bits)
Hardware collective operation tag carried in D2D flit headers.

| Enumerator | Value | Meaning |
| :--- | ---: | :--- |
| `COLL_ALLREDUCE_SUM` | `0` | Deterministic fixed-order FP32 vector sum across TP=32 |
| `COLL_SOFTMAX_LSE` | `1` | FlashDecoding split-KV online softmax log-sum-exp merge |
| `COLL_DSA_TOPK` | `2` | Distributed Global Top-2048 threshold/histogram selection |
| `COLL_BARRIER` | `3` | Stage-wide synchronization barrier |

### `intertile_pkt_e` (`2` bits)
Packet classes carried across inter-stage optical/copper links.

| Enumerator | Value | Meaning |
| :--- | ---: | :--- |
| `PKT_ACT_FORWARD` | `0` | Forward T=1..4 hidden activation shard from Stage k to Stage k+1 |
| `PKT_LOOP_RETURN` | `1` | Pass-1 exit activation loopback from Stage 26 to Stage 13 |
| `PKT_MTP_RETURN` | `2` | Autonomous Stage-38 -> Stage-0 return carrying T=1..4 token IDs |
| `PKT_ROLLBACK_BCAST` | `3` | MTP accept/rollback commit broadcast updating KV/SWA tails across stages |

---

## 3. Frozen Packed Wire Structs (MSB-First)

### `mxfp4_block_t` (`136` bits)
OCP MXFP4 32-element weight block (136 bits = 17 bytes).

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `scale_e8m0` | `8` | `[135:128]` | Shared UE8M0 power-of-two exponent (0xFF = NaN) |
| `elems` | `128` | `[127:0]` | 32 packed 4-bit E2M1 weights (element 0 in bits [3:0]) |

### `mxfp8_block_t` (`264` bits)
OCP MXFP8 32-element weight/activation block (264 bits = 33 bytes).

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `scale_e8m0` | `8` | `[263:256]` | Shared UE8M0 power-of-two exponent (0xFF = NaN) |
| `elems` | `256` | `[255:0]` | 32 packed 8-bit E4M3 values (element 0 in bits [7:0]) |

### `d2d_flit_hdr_t` (`32` bits)
32-bit header for planar 8x4 2D-Torus short-reach D2D flits.

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `vc` | `2` | `[31:30]` | Virtual channel (d2d_vc_e) |
| `coll_op` | `2` | `[29:28]` | Collective operation tag (coll_op_e) |
| `dst_x` | `3` | `[27:25]` | Destination X coordinate (0..7) |
| `dst_y` | `2` | `[24:23]` | Destination Y coordinate (0..3) |
| `src_x` | `3` | `[22:20]` | Source X coordinate (0..7) |
| `src_y` | `2` | `[19:18]` | Source Y coordinate (0..3) |
| `dateline` | `1` | `[17]` | 1 after crossing torus wraparound dateline (deadlock freedom) |
| `is_head` | `1` | `[16]` | Head flit marker |
| `is_tail` | `1` | `[15]` | Tail flit marker |
| `token_mask` | `4` | `[14:11]` | Active MTP token lanes (bit i = lane i) |
| `seq_tag` | `10` | `[10:1]` | In-flight collective/tile sequence identifier (0..1023) |
| `rsvd` | `1` | `[0]` | Reserved (must be 0) |

### `d2d_flit_t` (`304` bits)
304-bit D2D wire flit (32-bit packed header + 256-bit payload + 16-bit CRC-16-CCITT).

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `hdr` | `32` | `[303:272]` | Packed d2d_flit_hdr_t |
| `payload` | `256` | `[271:16]` | 8x FP32 elements, 16x BF16 elements, or 8x dsa_index_entry_t |
| `crc16` | `16` | `[15:0]` | CRC-16-CCITT over {hdr, payload} |

### `intertile_pkt_hdr_t` (`64` bits)
64-bit header for 32-lane parallel inter-stage optical/copper links.

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `pkt_type` | `2` | `[63:62]` | Packet class (intertile_pkt_e) |
| `src_stage` | `6` | `[61:56]` | Source pipeline stage ID (0..38) |
| `dst_stage` | `6` | `[55:50]` | Destination pipeline stage ID (0..38) |
| `layer_phase` | `3` | `[49:47]` | Active GLM-5.4 loop phase (layer_phase_e) |
| `die_id` | `5` | `[46:42]` | Parallel die lane index within stage (0..31) |
| `mtp_count` | `3` | `[41:39]` | Active tokens in bundle (1..4) |
| `token_pos` | `20` | `[38:19]` | Base global token position (0..1,048,575) |
| `payload_beats` | `10` | `[18:9]` | Number of 256-bit payload beats following header |
| `flags` | `9` | `[8:0]` | bit0=force_mxfp8, bit1=local_top64_mode, bit2=rollback_valid, bits8:3=rsvd |

### `moe_route_entry_t` (`40` bits)
40-bit deduplicated expert dispatch descriptor emitted by moe_union_sched.

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `expert_id` | `8` | `[39:32]` | Routed expert ID (0..255); ignored when is_shared=1 |
| `is_shared` | `1` | `[31]` | 1 = GLM-5.4 shared expert, 0 = routed expert |
| `token_mask` | `4` | `[30:27]` | Bitmask of MTP lanes (0..3) routed to this expert |
| `weight_bf16` | `16` | `[26:11]` | Primary lane normalized sigmoid affinity * 2.5 (BF16) |
| `weight_slot` | `6` | `[10:5]` | Index into 4x8 per-lane router weight table |
| `last_expert` | `1` | `[4]` | 1 on final unique expert in layer union schedule |
| `rsvd` | `4` | `[3:0]` | Reserved (must be 0) |

### `dsa_index_entry_t` (`32` bits)
32-bit Pass-1 DSA Index Cache entry (8 entries pack per 256-bit D2D flit payload).

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `valid` | `1` | `[31]` | 1 when slot holds a selected Top-2048 entry |
| `score_bf16` | `16` | `[30:15]` | Lightning Indexer relevance score (BF16) for Global Top-2048 merge |
| `local_kv_addr` | `15` | `[14:0]` | Local KV SRAM address (0..32,767 for round-robin pos % 32) |

### `kv_rollback_cmd_t` (`32` bits)
32-bit MTP acceptance/rollback command broadcast from Stage 38.

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `flush_all` | `1` | `[31]` | 1 = reset KV/SWA pointers for a new sequence |
| `commit_epoch` | `8` | `[30:23]` | Wrapping verification epoch counter |
| `new_kv_tail` | `20` | `[22:3]` | Authoritative committed global token position (0..1,048,575) |
| `accepted_count` | `3` | `[2:0]` | Number of accepted tokens from last step (1..4) |

### `sampler_cfg_t` (`64` bits)
64-bit configuration word for Stage-38 autonomous Hardware Sampler + MTP controller.

| Field | Bits | Slice `[MSB:LSB]` | Description |
| :--- | ---: | :---: | :--- |
| `greedy_argmax` | `1` | `[63]` | 1 = deterministic argmax, 0 = temperature + top-p sampling |
| `mtp_draft_k` | `2` | `[62:61]` | Draft count K in 0..3 (total verified bundle T = K + 1) |
| `inv_temp_bf16` | `16` | `[60:45]` | Reciprocal temperature (1/T) in BF16 |
| `top_p_bf16` | `16` | `[44:29]` | Nucleus top-p cutoff in BF16 |
| `prng_seed` | `29` | `[28:0]` | Deterministic PRNG seed |

---

## 4. Frozen Byte-Addressed CSR Map

| Register | Address | Access | Width | Reset | Description |
| :--- | :---: | :---: | ---: | :---: | :--- |
| `CSR_DIE_ID` | `0x0000` | `RO` | `32` | `0x00000000` | Die coordinates {rsvd[26:0], y[1:0], x[2:0]} within 8x4 stage tile |
| `CSR_STAGE_ID` | `0x0004` | `RW` | `32` | `0x00000000` | Pipeline stage index (0..38) |
| `CSR_STAGE_ROLE` | `0x0008` | `RW` | `32` | `0x00000000` | Stage role enum (stage_role_e) |
| `CSR_PRECISION_MODE` | `0x000C` | `RW` | `32` | `0x00000000` | 0 = Hybrid MXFP4 (MoE) + MXFP8 (Attn/Dense/MTP); 1 = Force 100% MXFP8 |
| `CSR_DSA_MODE` | `0x0010` | `RW` | `32` | `0x00000000` | 0 = Exact Global Top-2048 D2D merge; 1 = Local Top-64 per-die fast mode |
| `CSR_MTP_WIDTH` | `0x0014` | `RW` | `32` | `0x00000004` | Max active speculative token lanes T (1..4) |
| `CSR_SAMPLER_CFG_LO` | `0x0018` | `RW` | `32` | `0x00000000` | Lower 32 bits of sampler_cfg_t (Stage 38 only) |
| `CSR_SAMPLER_CFG_HI` | `0x001C` | `RW` | `32` | `0x80000003` | Upper 32 bits of sampler_cfg_t (default greedy=1, draft_k=3) |
| `CSR_KV_TAIL_POS` | `0x0020` | `RO` | `32` | `0x00000000` | Committed global token position (0..1,048,575) |
| `CSR_PERF_CYCLES_LO` | `0x0024` | `RO` | `32` | `0x00000000` | Free-running cycle counter [31:0] |
| `CSR_PERF_CYCLES_HI` | `0x0028` | `RO` | `32` | `0x00000000` | Free-running cycle counter [63:32] |
| `CSR_FAULT_FLAGS` | `0x002C` | `RW1C` | `32` | `0x00000000` | Sticky fault bits: [0]=D2D CRC, [1]=InterTile CRC, [2]=KV overflow, [3]=NaN scale |

---

## 5. Module Boundary Handshake & Determinism Contract

1. **Elastic `ready/valid`:** Once `valid` is asserted, `valid` and payload bits MUST stay constant until `valid && ready`.
2. **Reset Policy:** Synchronous active-low `rst_n` on datapath and FSM registers; explicit synchronizers for any async crossing (`tools/neon_lint_cdc.py` clean).
3. **Deterministic Multi-Die Reduction Order:** `d2d_collective_engine` MUST reduce partial vectors in canonical `(y, x)` coordinate order so FP32 bit outputs never vary with link skew.
4. **Pass-1 → Pass-2 Loop Invariant:** Loop Pass 2 (`PHASE_LOOP_PASS2`) MUST reuse the Pass-1 surviving local indices stored in `dsa_topk_cache` with zero Lightning Indexer SRAM reads.
