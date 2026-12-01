# NeonSilicon checks. Run inside WSL after `source env.sh`.
#
#   make all      lint + test + formal + synth + fpga
#   make test     golden-model unit tests + cocotb simulation (SIM=verilator|icarus)
#   make formal   SymbiYosys proof that the RTL matches the spec table
#   make synth    generic Yosys gate count (until the PDK flow exists)
#   make fpga     Yosys + nextpnr for ECP5-85F: real fmax and LUT numbers, no board
#   make asic     LibreLane RTL -> GDS (PDK=sky130A|gf180mcuD|ihp-sg13g2), slow, not in `all`

RTL   := rtl/mx/e2m1_mul.sv
BUILD := build
SIM   ?= verilator

.PHONY: all lint test formal synth fpga asic clean

all: lint test formal synth fpga

lint:
	verilator --lint-only -Wall --top-module e2m1_mul $(RTL)

test:
	SIM=$(SIM) python3 -m pytest -q model tb

formal:
	mkdir -p $(BUILD)/formal
	cd formal && sby -f --prefix ../$(BUILD)/formal/e2m1_mul e2m1_mul.sby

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
