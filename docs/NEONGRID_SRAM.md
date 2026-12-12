# NeonGrid with resident SRAM

The [fabric](../rtl/top/neongrid_fabric.sv) supports HBM and a distributed SRAM configuration. Both retain INT8 KV, MXFP4 weights and FP32 accumulation. The SRAM configuration holds the projection weights and KV data in inferred synchronous memories. It shares a single copy of the weights across clusters. This is a multi-die design study. It needs physical SRAM macros, clock and power distribution, a die-to-die fabric, local tensor storage and a host scheduler before system-level validation.

## Reproduce the comparisons

From the repository root run

```sh
python tools/grid_perf.py --compare --context 2048 --engines 16
python tools/grid_perf.py --compare --context 2048 --engines 16 --ghz 0.421
python tools/neon_cost.py
source env.sh
make neongrid-sram
make neongrid
```

The last two commands use the WSL toolchain. The SRAM target elaborates the two- and four-cluster configurations, lints the new bank interfaces and tests weight programming, reads, faults, KV translation, quantization, output stalls, capacity and schedule constraints. The broader target includes the SRAM target, HBM checks and reduced-size cluster simulation. Full-fabric elaboration checks structural connectivity. It does not simulate generation.

## Configurations and projected rates

| Memory and I/O | Tiles | Streams at 2,048 context | Aggregate tok/s | Tok/s per stream |
|---|---:|---:|---:|---:|
| Original HBM | 128 | 64 | 17,291 | 270 |
| Paired HBM | 128 | 64 | 17,656 | 276 |
| Paired SRAM | 128 | 64 | 43,716 | 683 |
| Paired SRAM | 256 | 64 | 65,465 | 1,023 |
| Original HBM | 128 | 128 | 28,815 | 225 |
| Paired HBM | 128 | 128 | 29,859 | 233 |
| Original I/O on SRAM | 128 | 128 | 40,727 | 318 |
| Paired SRAM | 128 | 128 | 47,163 | 368 |
| Paired SRAM | 256 | 128 | 84,755 | 662 |

All rows assume a 1.5 GHz clock and 16 attention engines per cluster. The [schedule](../tools/grid_perf.py) retains the original padded descriptors and seed. HBM uses the prior shared 4.224 TB/s assumption. The SRAM path can issue 17,408 bytes per clock across four slices, or 26.112 TB/s at 1.5 GHz. KV uses a separate 1 KiB port per cluster. The schedule allows round-robin issue across engines, accounts for refills, stores and drain time, and charges the slower shard for each expert. Heavily skewed routes, memory bank conflicts, synchronization and physical wiring may reduce throughput. The activation path assumes a local producer supplies the paired blocks. No additional host, quantization or inter-die stalls are modeled.

Switching from paired HBM to paired SRAM at fixed tile count improves projected batch-128 throughput by 58%. Doubling the number of clusters adds compute, attention engines and KV ports. The 256-tile improvement includes those extra resources. The 1.5 GHz clock remains a design target. Using 421 MHz as a sensitivity case based on one ASAP7 block gives 13,237 tok/s at 128 tiles or 23,788 tok/s at 256 tiles. Neither rate is a chip measurement.

## Programming and integration

Use the source list [neongrid_fabric.f](../rtl/top/neongrid_fabric.f). Set `ALL_SRAM=1`, `C=2` or `4`, `ENGINES=16` and `WIDTH=256`. The default HBM controls remain supported. Tie SRAM-only inputs low for HBM. The [cluster interface](NEONGRID.md) retains the existing descriptor, replay and routing conventions.

* Each accepted activation write at an even block with `act_pair=1` writes that block and the next odd one from `act_xq_hi` and `act_dx_hi`. Single writes continue to work at either parity. The 64-lane producer can now supply two INT8 blocks per beat. With `WIDTH=256` each scatter write covers 256 adjacent FP32 values. Align the first channel to 256. A 3,072-row output takes 12 scatter beats per stream.
* Program [weight SRAM](../rtl/mem/grid_weight_sram.sv) after reset and before submitting descriptors. For each 17,408-byte stripe s, write all four slices p and all 17 bank words b. Set `weight_load`, `load_stripe=s`, `load_stack=p`, `load_bank=b` and supply the 256 bytes beginning at byte `17408*s + 4352*p + 256*b` on `load_data`, lowest byte first. Provision 662,076 stripes for 24 layers of 32 experts and the LM head. This stores 11,525,419,008 bytes including row padding. Initialization is the loader's responsibility. No HBM request is issued in SRAM mode. The former HBM burst buffers still handle replay. A fault requires reset and a valid image.
* A valid page lookup transfers when `lookup_ready` is high. Hold the request and its payload until transfer. `kv_store=1` writes the quantized input on a hit. Pack all eight key vectors first, then all eight value vectors. A read sends the pair to `kv_engine` in the requesting cluster. Issue one ordered sequence per engine, interleaving engines to keep the port active. The [KV store](../rtl/mem/grid_kv_sram.sv) holds its response if the engine stalls. All eight channels advance together. Use `lookup_done && lookup_ready` for completion and check `lookup_hit`. Do not retire or reuse a stream until outstanding operations drain.
* Default full-layer capacity is 16,384 pages globally, evenly divided among clusters. Each page holds 16 positions across 12 full layers. At 128 streams the pool supports 2,048 positions per stream with balanced assignment. Each cluster also reserves 128 sliding rings. For 128 streams at 8,192 positions, set `KV_PAGES=65536/C` and use `--pages 65536` in the schedule. Weight and KV interfaces are implemented here. Embedding lookup, normalization parameter storage, scheduling and token sampling remain system integration tasks.

## Rough production cost

[neon_cost.py](../tools/neon_cost.py) estimates USD per good accelerator package in volume. It excludes architecture and mask development, software, board, power delivery, cooling, server and margin. These are hypothetical chiplet economics. The low and high cases stress several assumptions together and do not represent confidence intervals.

| Package for 2,048 context | SRAM budget | Aggregate die area | Low | Base | High |
|---|---:|---:|---:|---:|---:|
| NeonBolt SRAM, one stream | 13.85 GB | 3,563 mm² | $2,000 | $3,240 | $7,190 |
| NeonGrid HBM, 128 tiles | 0.10 GB | 425 mm² | $2,820 | $4,000 | $5,770 |
| NeonGrid SRAM, 128 tiles | 17.52 GB | 4,681 mm² | $2,610 | $4,250 | $9,520 |
| NeonGrid SRAM, 256 tiles | 18.03 GB | 5,107 mm² | $2,800 | $4,640 | $10,500 |

For the SRAM designs the default model allocation is the roadmap's 13.8 GB, including space beyond the padded matrix store for other parameters and reserve. Grid adds the actual page and sliding allocations plus an allowance of 50 MB per cluster for local RAM. Bolt uses BF16 KV. With 128 streams provisioned at 8,192 positions the 256-tile package estimate rises to $6,840. The physical SRAM pool must grow to serve that context.

The base case uses 32 Mbit/mm² as a macro density assumption informed by [WikiChip's N5 estimate](https://chipswiki.org/TSMC_N5) and a $17,000 wafer assumption informed by the [Georgetown CSET summary](https://cset.georgetown.edu/article/analysts-believe-that-a-single-tsmc-5nm-wafer-costs-17000/). It assumes 84% usable 300 mm wafer area and 78% good die yield for screened chiplets. The assumed logic allowances are 100 mm² for Bolt, 150 mm² per SRAM Grid cluster and 400 mm² for the HBM design including its interfaces. These are planning allowances pending floorplans.

[Epoch AI's B200 cost model](https://epoch.ai/data-insights/b200-cost-breakdown) provides reference points for $15/GB HBM3E and $1,100 advanced packaging. It does not price NeonSilicon. The scenario uses 144 GB HBM, an 80% assembly yield, and a packaging allowance per good unit equal to the larger of $1,100 or $0.45 per mm² of total die area. The area multiplier is an engineering assumption for large assemblies. The model divides die and stack cost by assembly yield and then adds the packaging allowance. Package feasibility and cost at several thousand square millimeters are the largest uncertainties. A custom interconnect, lower yield or non-contract HBM pricing can change the ordering.
