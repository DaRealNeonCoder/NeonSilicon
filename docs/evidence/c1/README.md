# SKY130 clock-gating evidence

The block reports use Yosys 0.71+77, the Slang frontend, ABC and the SKY130 HD TT 25 °C 1.80 V library. Both mapped variants use the same synthesis recipe. The formal scripts lower memories on both sides before comparing the ungated RTL with the behavioral clock-gate model.

| Top | Before (µm²) | Gated (µm²) | Proven equivalence cells | Unproven |
| --- | ---: | ---: | ---: | ---: |
| weight_dma | 4317.8912 | 3618.4704 | 365 | 0 |
| sdram_ctrl | 11641.1648 | 11061.8592 | 1253 | 0 |
| rmsnorm_lut | 27874.2336 | 25260.4768 | 1668 | 0 |

The area values come from Yosys Liberty statistics. Each block passed the induction check. The analytical clock savings fields in the block JSON files assume 30% enable activity and do not enter the power comparison.

## Full GPT-OSS top

OpenSTA 2.7.0 used the same 700 ns Verilator trace of the two-layer token-pass test for both mapped netlists. The test exercises control handshakes and residual addition. Several datapaths receive stage completions from the testbench, so this workload can leave them idle. The result does not establish savings during sustained inference.

| Variant | Internal (mW) | Switching (mW) | Dynamic (mW) | Directly annotated pins | Other pins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 19.200519 | 1.824341 | 21.024860 | 1,025 | 141,943 |
| 35 clock gates | 13.285030 | 2.168023 | 15.453052 | 1,025 | 137,047 |

Dynamic power is internal plus switching power and excludes leakage. The **26.501% reduction** exceeds the 25% target on this trace. Internal power fell while switching power rose. OpenSTA propagates activity for pins without direct RTL VCD annotations. The clock period is 10 ns. These are post-synthesis estimates with no routed clock tree or extracted parasitics. Full-top equivalence remains inconclusive. The local induction pass exhausted its memory allocation. A separate induction-only replay in Colab with Yosys 0.62 reached the 1,800 s timeout. The archived report records both attempts. Running the power command alone reports `not_run` for equivalence.

The JSON records SHA-256 hashes for the trace and both netlists. The two OpenSTA reports retain the source numbers.

## Reproduction

Run from the repository root in Linux with OpenSTA on PATH. Set SKY130_TT to sky130_fd_sc_hd__tt_025C_1v80.lib.

```bash
source env.sh
for top in weight_dma sdram_ctrl rmsnorm_lut; do
  python3 tools/neon_clock_gate.py --top "$top" --rtl rtl/*/"$top".sv \
    --liberty "$SKY130_TT" --out-dir "build/c1/$top" --output "build/c1/$top.json"
done
python3 tools/neon_icg_power.py --liberty "$SKY130_TT" --output build/c1/gpt_oss_power.json
```

The power command runs simulation, mapping and OpenSTA. It emits the separate full-top proof script under build/c1/gpt_oss_power and skips running that proof. A separate invocation uses `yosys -s build/c1/gpt_oss_power/gpt_oss_top_icg_lec.ys`.
