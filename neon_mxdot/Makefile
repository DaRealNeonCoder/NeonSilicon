# neon_mxdot flow (run inside WSL Ubuntu from hw/neon_mxdot). Tools: scripts/install_tools.sh.
TOOLS    ?= $(HOME)/tools
OSS      := $(TOOLS)/oss-cad-suite
VENV     := $(TOOLS)/mxdot-venv
PDK_ROOT ?= $(TOOLS)/pdk
LIB_DIR  := $(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib
LIB_TT   := $(LIB_DIR)/sky130_fd_sc_hd__tt_025C_1v80.lib
LIB_SS   := $(LIB_DIR)/sky130_fd_sc_hd__ss_100C_1v60.lib
LIB_FF   := $(LIB_DIR)/sky130_fd_sc_hd__ff_n40C_1v95.lib
export PATH := $(VENV)/bin:$(OSS)/bin:$(PATH)
export PDK_ROOT

RTL := rtl/mxdot_lane.sv rtl/mxdot_dotpath.sv rtl/mxdot_fma.sv rtl/mxdot_core.sv rtl/tt_um_neon_mxdot.sv
PY  := $(VENV)/bin/python

.PHONY: model lint test formal syn equiv gls regress clean

model:                                   ## M1 / V1: golden model tests
	$(PY) -m pytest model -q

lint:                                    ## verilator -Wall, warnings are errors
	verilator --lint-only -Wall --top-module tt_um_neon_mxdot $(RTL)

test:                                    ## V2, V3: cocotb on Verilator
	$(PY) -m pytest tb/run_tests.py -q

formal:                                  ## V4: SymbiYosys
	cd formal && sby -f lane.sby && sby -f core.sby

syn: build/syn/tt_um_neon_mxdot.v        ## M4: Yosys to sky130_fd_sc_hd (tt, ss, ff libraries)
build/syn/tt_um_neon_mxdot.v: $(RTL) syn/synth.tcl
	mkdir -p build
	LIB=$(LIB_TT) OUT=build/syn yosys -l build/syn_tt.log -c syn/synth.tcl
	LIB=$(LIB_SS) OUT=build/syn_ss yosys -l build/syn_ss.log -c syn/synth.tcl
	LIB=$(LIB_FF) OUT=build/syn_ff yosys -l build/syn_ff.log -c syn/synth.tcl

equiv: syn                               ## M4: RTL == netlist
	LIB=$(LIB_TT) NETLIST=build/syn/tt_um_neon_mxdot.v yosys -l build/equiv.log -c syn/equiv.tcl

gls: syn                                 ## V6: top test on the netlist, Icarus + sky130 cell models
	GLS=1 NETLIST=$(abspath build/syn/tt_um_neon_mxdot.v) $(PY) -m pytest tb/run_tests.py -q -k gls

regress: model lint test formal syn equiv gls

clean:
	rm -rf build formal/lane formal/core_*
