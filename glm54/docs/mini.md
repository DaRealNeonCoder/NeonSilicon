# WP-0.4 · GLM-5.4-Mini golden vectors

Download `glm54-mini` from a successful Tier 1 run or generate it from the repo root.

```sh
python -m pip install "numpy>=2,<3" pytest
python glm54/model/glm54_mini.py
python -m pytest -q glm54/model
```

The default seed 54 and token 1 produce `build/glm54-mini/manifest.json` and
`die_00.json` through `die_11.json`. The manifest SHA-256 is
`1420c29aed2842d97d863769503f55fc836bead22438f5a15e9f83864756dd0d`.
It covers each die's file hash. Files use compact sorted JSON and one LF.
Use a separate `--out` for custom `--seed`, `--token` or draft inputs.

The default local draft layer proposes 431, 568 and 568. The verifier predicts
379 after the committed input, so the controller keeps one token. To exercise
full acceptance or partial rollback, supply the drafts directly.

```sh
python glm54/model/glm54_mini.py --drafts 379 906 609 --out build/accept
python glm54/model/glm54_mini.py --drafts 379 906 0 --out build/partial
```

## Reading format 1

Each file records one die, numbered `4*stage + 2*y + x`. The four ranks
in a stage execute matching rows in order. Each verification position runs
layers 0–1, 2–3 twice with shared weights, then 4–5. Phase numbers follow
[LayerPhase](SPEC.md). Stage 2 also executes layer 6 three times after the
initial prediction unless drafts were supplied. Draft positions are local
to that layer. All four verification positions remain visible after rollback.
The packed KvRollbackCmd uses an exclusive tail, counting the committed input.
The first mismatch ends acceptance. The prediction from the last accepted
position becomes the next token.

* FP32 strings concatenate eight hex digits per lane, most significant digit
  first, starting at lane 0. Decode with `np.frombuffer(bytes.fromhex(s), dtype=">f4")`.
  Each input_norm_mx8 word is a packed Mxfp8Block with lane 0 in the low byte.
* Add attention_partial across ranks 0 through 3 in FP32, then add input.
  Repeat with ffn_partial and that intermediate result. At each loop exit
  apply `residual + beta * (result - residual)` with separate FP32 operations.
  Compare with output. The two synthetic betas are 0.5 and 0.75.
* Only rank `pos % 4` receives kv and rope_key. Slot is the logical local
  address. Indices are global positions in descending score order, ties by
  earliest position. Pass 2 replays pass 1 indices and replaces the recent
  window with causal pass 2 KV. The default bundle fits entirely in that window.
* Routes list expert ID and FP32 weight pairs. The shared expert is implicit.
  Selection uses sigmoid plus bias, breaking ties by smaller ID. Normalize
  the two unbiased affinities and scale by 2.5. Concatenate logits by rank
  for greedy sampling, taking the first maximum.

## Reference scope

Bit equality applies to this synthetic functional fixture. Checkpoint
accuracy, cycle timing, link traffic and RTL equivalence require separate
validation. Mini dimensions come from the generated spec. Format 1 fixes
the remaining choices in [glm54_mini.py](../model/glm54_mini.py).

Weights use SHAKE-256 of UTF-8 `seed/name`, one byte per row-major element.
MoE uses signed E2M1 magnitudes from the low three bits and sign bit 3,
scaled by 1/64. Other matrices use exactly representable E4M3 values
`((byte & 31) - 16) / 128`. Embeddings multiply these by eight.
Activations use 32-lane E4M3FN blocks with power-of-two scaling, saturation
and ties to even. Dot products round each block to FP32 then accumulate in
order. Output and down projections split contiguous input columns across
ranks. RMSNorm uses unit gain and epsilon 1e-6. RoPE uses base 10000.
The index score sums rectified head dots. Nonlinear functions use scalar
math rounded to FP32. The pinned digest detects platform or model drift.
