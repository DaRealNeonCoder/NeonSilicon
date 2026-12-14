# Layer sequencer routed gate-level simulation

`tb/test_layer_sequencer.py` runs the existing independent `LayerSequencerModel`
scenarios against either the RTL (default) or a supplied routed SKY130 netlist.
The netlist path is selected with `LAYER_SEQUENCER_NETLIST`; this selects Icarus
automatically and uses the common `SKY130_MODELS` directory. Missing model files
or a missing netlist fail before simulation starts.

## Reproduce

Run from the NeonSilicon root in WSL after sourcing `env.sh`:

```bash
source env.sh
export LAYER_SEQUENCER_NETLIST="$PWD/asic/layer_sequencer/runs/RUN_2026-12-10_16-58-01/final/nl/layer_sequencer.nl.v"
export SKY130_MODELS="$HOME/.ciel/ciel/sky130/versions/8afc8346a57fe1ab7934ba5a6056ea8b43078e71/sky130A/libs.ref/sky130_fd_sc_hd/verilog"
python3 -m pytest -q tb/test_layer_sequencer.py
```

The test builds under pytest's private `/tmp/pytest-of-*/...` directory. It
compiles `primitives.v`, `sky130_fd_sc_hd.v`, and the routed netlist with
Icarus, then runs all four existing cocotb scenarios (zero, one, eight, and 24
layers, including randomized ready/done backpressure) against the independent
Python golden model. On 2026-12-14 the no-define invocation passed:
`1 passed in 4.46s`. The matching default RTL test also passed under Verilator:
`1 passed in 30.76s`.

The netlist used was LibreLane run
`asic/layer_sequencer/runs/RUN_2026-12-10_16-58-01`, generated from
`rtl/ctrl/layer_sequencer.sv`. Its SHA-256 is
`ee68e0ebbe0a05bc4c32b106276735113e10b2b88c7922abdf35fc169a03878c`.
The simulator was Icarus Verilog 14.0 (devel); cocotb was 2.1.0.dev0.

This is functional gate-level simulation of the post-route cell netlist. It
does not annotate the run's SDF, so it checks mapped gate behavior and routed
connectivity but does not test path delays or timing checks. The existing
physical flow reports remain the source for timing and physical signoff.
