# WP-3.1 · Partial rotary embedding for text MLA

[mla_rope_unit.sv](../rtl/attn/mla_rope_unit.sv) accepts four beats per
256-channel query or key head. Each production beat contains 64 binary32
words, least significant lane first. Supply the beat index, absolute
20-bit text position, profile and 8-bit tag on every transaction.
Hold them and the data steady until in_valid and in_ready are both high.

| beat_i | Channels | Operation |
| --- | --- | --- |
| 0–2 | 0–191 | Copy every bit, including signed zeros and NaN payloads |
| 3 | 192–255 | Rotate 32 adjacent pairs and assert last_o on retirement |

Each beat reserves one of 32 queue entries. With out_ready high, the
corresponding tag, beat and result transfer 22 clocks after acceptance.
The shared [SIMD queue](simd.md) permits one beat per clock and preserves
order through stalls. Active-low reset discards all outstanding work.

## Profiles and precision

The [published GLM-5.4 text configuration](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json)
uses default RoPE, theta 8,000,000, interleaved pairs and a maximum of
1,048,576 positions. Drive yarn_i low for that profile. The interface uses
one text position for all pairs. It does not implement separate multimodal
position axes.

Drive yarn_i high for an experimental YaRN profile with the same theta,
32× extension from 32,768 positions and fast/slow beta values of 32 and 1.
These are local choices for the roadmap's YaRN mode. It applies frequency
interpolation only. No attention-score scaling is applied in this block.

The ROM stores turns per token in Q0.72. Three 24-bit chunks multiply
the position in parallel. Carry propagation and ties-to-even rounding
produce a wrapping 16-bit phase after seven stages. The next 14 stages
use the repository's piecewise-linear trig approximation, FTZ input
handling and round-to-nearest-even packing. Rotation of a pair containing
NaN or infinity returns canonical quiet NaNs. Agreement with the phase
reference does not imply checkpoint-level equivalence.

## Reproduction

Regenerate the ROM from the repository root with
`python -m glm54.model.mla_rope_unit`. CI checks for drift.

```bash
python -m glm54.model.mla_rope_unit --check
python -m pytest -q glm54/model/test_glm54_mla.py
source env.sh
SIM=icarus python3 -m pytest -q glm54/tb/test_mla_rope_unit.py
SIM=verilator python3 -m pytest -q glm54/tb/test_mla_rope_unit.py
mkdir -p build
(cd glm54/formal && sby -f --prefix ../../build/mla mla_rope.sby)
bash tools/bench_asap7.sh glm54-rope
```

The model checks all 67,108,864 position, pair and profile combinations
against direct binary64 phase computation. Icarus exercises all 32 pairs
and Verilator uses two pairs. Both test reset, stalls, profile changes,
the last position and the rounding boundary at position 733,816.
Formal checks prove bypass data alignment and rotation selection in one
lane. The queue has a separate proof. Arithmetic is checked by simulation.

Full-width hierarchical ASAP7 RVT TT mapping estimated 217,316.15 µm².
The slowest separately mapped module was the 25-bit multiplier at
597.38 ps. Cross-module paths and routed timing remain unverified.
