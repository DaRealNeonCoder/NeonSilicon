# NeonSilicon checks. Run inside WSL after `source env.sh`.
#
#   make all      lint + test + formal + synth + fpga
#   make test     golden-model unit tests + cocotb simulation (SIM=verilator|icarus)
#   make formal   SymbiYosys proofs for e2m1_mul, weight_dma_burst, grid_multicast and the SRAM DMA path
#   make synth    generic Yosys gate count (until the PDK flow exists)
#   make fpga     Yosys + nextpnr for ECP5-85F: real fmax and LUT numbers, no board
#   make asic     LibreLane RTL -> GDS (PDK=sky130A|gf180mcuD|ihp-sg13g2), slow, not in `all`

RTL   := rtl/mx/e2m1_mul.sv
BUILD := build
SIM   ?= verilator

.PHONY: all lint lint-cdc lint-cdc-grid test formal synth fpga asic clean neongrid neongrid-sram grid-lint grid-sram-lint grid-test benchmark

all: lint grid-lint test formal synth fpga

benchmark:
	python3 tools/neonbench.py $(BENCH_ARGS)

.PHONY: explore explore-asap7 route-grid explore-routed explore-global explore-sta
explore-sta:
	STA_ONLY=1 GLOBAL_ONLY=0 bash tools/route_grid.sh
	python3 tools/neon_explore.py --routed-dir build/route --output build/explore-routed.json $(EXPLORE_ARGS)

explore-global:
	GLOBAL_ONLY=1 bash tools/route_grid.sh
	python3 tools/neon_explore.py --global-dir build/global-route --output build/explore-global.json $(EXPLORE_ARGS)

route-grid:
	GLOBAL_ONLY=0 bash tools/route_grid.sh

explore-routed: route-grid
	python3 tools/neon_explore.py --routed-dir build/route --output build/explore-routed.json $(EXPLORE_ARGS)

explore:
	python3 tools/neon_explore.py --output build/explore.json $(EXPLORE_ARGS)

explore-asap7:
	bash tools/bench_grid.sh
	python3 tools/neon_explore.py --asap7-dir build/grid --output build/explore-asap7.json $(EXPLORE_ARGS)

# Lint the full cluster. Test the two deployment tile widths separately
# from the smaller multi-block simulation to keep Verilator memory bounded.
grid-sram-lint:
	slang --timescale 1ns/1ps --top neongrid_fabric -f rtl/top/neongrid_fabric.f -G C=2 -G ALL_SRAM=1 -G ENGINES=16 -G WIDTH=256
	slang --timescale 1ns/1ps --top neongrid_fabric -f rtl/top/neongrid_fabric.f -G C=4 -G ALL_SRAM=1 -G ENGINES=16 -G WIDTH=256
	verilator --lint-only -Wall -Wno-MULTITOP rtl/mem/grid_weight_sram.sv rtl/mem/grid_kv_sram.sv

neongrid-sram: grid-sram-lint
	python3 -m pytest -q tb/test_grid_sram.py model/test_grid_sram.py

grid-lint: grid-sram-lint
	slang --timescale 1ns/1ps --top neongrid_fabric -f rtl/top/neongrid_fabric.f -G C=1
	slang --timescale 1ns/1ps --top neongrid_fabric -f rtl/top/neongrid_fabric.f -G C=2
	verilator --lint-only -Wall -Wno-MULTITOP rtl/mem/grid_axi_read.sv rtl/ctrl/grid_commands.sv rtl/mem/grid_multicast.sv
	verilator --lint-only -Wall -Wno-PINCONNECTEMPTY -Wno-TIMESCALEMOD -Wno-SYNCASYNCNET \
	  --top-module gpt_oss_grid_top -f rtl/top/neongrid.f

grid-test:
	python3 -m pytest -q model/test_grid_perf.py model/test_grid_sram.py model/test_neonbench.py \
	  tb/test_grid_cache.py tb/test_grid_sram.py tb/test_grid_interfaces.py tb/test_grid_tile.py \
	  tb/test_grid_dispatch.py tb/test_neongrid.py model/test_grid_multicast.py tb/test_grid_multicast.py \
	  model/test_grid_dma_sram.py tb/test_grid_dma_sram.py

neongrid: grid-lint grid-test

.PHONY: frontier
FRONTIER_PYTHON ?= python3
FRONTIER_INPUT ?= build/explore.json
FRONTIER_OUT ?= build/frontier
frontier:
	"$(FRONTIER_PYTHON)" tools/neon_frontier.py "$(FRONTIER_INPUT)" \
	  --output "$(FRONTIER_OUT).json" --html "$(FRONTIER_OUT).html"

.PHONY: study
STUDY_PREFIX ?= build/study
study:
	"$(FRONTIER_PYTHON)" tools/neon_study.py --db "$(STUDY_PREFIX).sqlite3" \
	  --output "$(STUDY_PREFIX).json" $(STUDY_ARGS)
	"$(FRONTIER_PYTHON)" tools/neon_frontier.py "$(STUDY_PREFIX).json" \
	  --html "$(STUDY_PREFIX).html"

.PHONY: regression
MAX_DROP_PCT ?= 0
regression:
	python3 tools/grid_snapshot.py --output build/grid-snapshot.json
	python3 tools/neon_compare.py docs/frontier-example.json build/grid-snapshot.json \
	  --max-drop-pct "$(MAX_DROP_PCT)" --output build/grid-comparison.json

.PHONY: bench-sim-cache
bench-sim-cache:
	python3 tools/bench_sim_cache.py --output build/sim-cache.json

.PHONY: bench-sim-suite
bench-sim-suite:
	python3 tools/bench_sim_cache.py --suite

# Static lint / CDC / RDC engine (pyslang elaborated AST). Dead-module warnings
# are expected and exit 0; real CDC/RDC/latch/width errors exit non-zero.
lint-cdc:
	python3 tools/neon_lint_cdc.py rtl/common/async_fifo.sv --top async_fifo
	python3 tools/neon_lint_cdc.py $$(find rtl neon_mxdot/rtl -name '*.sv' | sort) --top gpt_oss_soc

# Full cluster top (~3 min); opt-in, not part of `make all`.
lint-cdc-grid:
	python3 tools/neon_lint_cdc.py $$(find rtl neon_mxdot/rtl -name '*.sv' | sort) --top neongrid_fabric

lint: lint-cdc
	verilator --lint-only -Wall --top-module weight_dma_burst rtl/mem/weight_dma_burst.sv
	verilator --lint-only -Wall --top-module e2m1_mul $(RTL)

test:
	SIM=$(SIM) python3 -m pytest -q model tb

formal:
	mkdir -p $(BUILD)/formal
	cd formal && sby -f --prefix ../$(BUILD)/formal/e2m1_mul e2m1_mul.sby
	cd formal && sby -f --prefix ../$(BUILD)/formal/weight_dma_burst weight_dma_burst.sby
	cd formal && sby -f --prefix ../$(BUILD)/formal/grid_multicast grid_multicast.sby
	cd formal && sby -f --prefix ../$(BUILD)/formal/grid_dma_sram grid_dma_sram.sby

synth:
	mkdir -p $(BUILD)
	yosys -q -l $(BUILD)/synth_generic.log \
	  -p "read_verilog -sv $(RTL); synth -top e2m1_mul; abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; tee -o $(BUILD)/synth_generic.txt stat"
	@grep -E ' cells$$|\$$_' $(BUILD)/synth_generic.txt | uniq

fpga:
	mkdir -p $(BUILD)
	yosys -q -l $(BUILD)/synth_ecp5.log \
	  -p "read_verilog -sv $(RTL) synth/ecp5_top.sv; synth_ecp5 -top ecp5_top -json $(BUILD)/ecp5_top.json"
	nextpnr-ecp5 --85k --package CABGA381 --json $(BUILD)/ecp5_top.json \
	  --lpf-allow-unconstrained --freq 100 --quiet \
	  --report $(BUILD)/ecp5_report.json --log $(BUILD)/nextpnr_ecp5.log
	python3 tools/fpga_report.py $(BUILD)/ecp5_report.json

# ASIC flow: RTL -> GDS with LibreLane (Nix) on SKY130. Not part of `all`,
# it takes minutes. Run from WSL; no `source env.sh` needed, the script enters
# the Nix shell itself.
PDK ?= sky130A
asic:
	asic/librelane.sh librelane --pdk $(PDK) --run-tag latest asic/e2m1_mul/config.json

clean:
	rm -rf $(BUILD) tb/__pycache__ model/__pycache__ .pytest_cache asic/*/runs

.PHONY: lec
lec:
	python3 tools/neon_lec.py $(LEC_ARGS) $(if $(BLOCK),--top "$(BLOCK)") $(if $(RUN_DIR),--run-dir "$(RUN_DIR)") $(foreach src,$(LEC_RTL),--rtl "$(src)") $(if $(NETLIST),--netlist "$(NETLIST)") $(foreach lib,$(LEC_LIBERTY),--liberty "$(lib)")

.PHONY: gls-sdf glm54-check
gls-sdf:
	bash tools/run_routed_gls.sh --run-dir "$(RUN_DIR)" $(GLS_SDF_ARGS) "$(BLOCK)"

glm54-check:
	python3 tools/glm54_specgen.py --check
	verilator --lint-only -Wall glm54/rtl/glm54_pkg.sv
	slang --timescale 1ns/1ps -Wno-missing-top glm54/rtl/glm54_pkg.sv
	python3 -m pytest -q glm54/model
	python3 tools/glm54_perf_sim.py
