# WP-3.2 DSA Lightning Indexer

Each instance scores one index head. Load a query, its signed FP32 weight
and an 8-bit tag on a query handshake. The query persists until replaced
or synchronously reset (`rst_n=0`). Keys accepted during a reload use
the previous query. Key addresses identify local KV slots (0 through
32767). The caller supplies the key and address together and marks the
final key with `key_last`. Pass two suppresses both input handshakes.
Previously accepted scores can still drain. Reset discards pending work.

## Numerical contract

A 264-bit block holds 32 E4M3FN lanes below an 8-bit UE8M0 scale.
Lane and block zero occupy the low bits. Production uses four blocks
and Mini uses one with three zero partial sums. Each WP-1.2 row
produces an exact signed integer and binary exponent. Convert each to
FP32 with gradual underflow and round to nearest, ties to even. Add
as (0 + 1) + (2 + 3), rounding at each node. Apply ReLU to the sum,
propagate NaNs and multiply by the weight with the vector FTZ multiplier.

`score_o` preserves the FP32 contribution for subsequent cross-head
reduction. `entry_o` packs the local result as a DsaIndexEntry with
a valid bit, BF16 score rounded to nearest even and 15-bit address.
NaNs occupy a stream slot with entry valid cleared and BF16 0x7fc0.
Use the reduced FP32 score before rounding for global ranking.
Cross-head communication, Top-K and cache storage are separate work.

## Throughput and checks

With no stalls, the output transfers 43 clocks after key acceptance.
The 64 reserved slots include all keys still in flight. Full occupancy
allows simultaneous retirement and issue. The result, tag and last flag
remain stable during output stalls. One stream at a hypothetical 1.5 GHz
takes about 21.85 microseconds for 32,768 keys plus pipeline drain.
Meeting a 0.13 microsecond scan budget requires additional parallelism.

From the repository root, run the following in the project environment.

```sh
python -m pytest -q glm54/model
SIM=icarus python3 -m pytest -q glm54/tb/test_dsa*.py
SIM=verilator python3 -m pytest -q glm54/tb/test_dsa*.py
(cd glm54/formal && sby -f --prefix /tmp/dsa54 dsa_indexer.sby)
bash tools/bench_asap7.sh glm54-indexer
```

The queue proof abstracts arithmetic and checks occupancy, pointer
alignment, stalled-slot protection and pass isolation. Simulation checks
the actual arithmetic and cycle alignment. The synthesis benchmark
maps modules separately and cannot establish routed frequency.
