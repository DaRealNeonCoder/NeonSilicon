# neon_mxdot flow (run inside WSL Ubuntu from neon_mxdot). Tools: scripts/install_tools.sh.
TOOLS    ?= $(HOME)/tools
OSS      := $(TOOLS)/oss-cad-suite
VENV     := $(TOOLS)/mxdot-venv
PDK_ROOT ?= $(firstword $(wildcard $(TOOLS)/pdk $(HOME)/.ciel) $(TOOLS)/pdk)
LIB_DIR  := $(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib
LIB_TT   := $(LIB_DIR)/sky130_fd_sc_hd__tt_025C_1v80.lib
LIB_SS   := $(LIB_DIR)/sky130_fd_sc_hd__ss_100C_1v60.lib
LIB_FF   := $(LIB_DIR)/sky130_fd_sc_hd__ff_n40C_1v95.lib
ifneq ($(wildcard $(OSS)/bin),)
export PATH := $(OSS)/bin:$(PATH)
unexport VERILATOR_ROOT
endif
ifneq ($(wildcard $(VENV)/bin),)
export PATH := $(VENV)/bin:$(PATH)
PY := $(VENV)/bin/python
else
PY := python3
endif
export PDK_ROOT

RTL := rtl/mxdot_lane.sv rtl/mxdot_dotpath.sv rtl/mxdot_fma.sv rtl/mxdot_core.sv rtl/mxdot_bist.sv rtl/tt_um_neon_mxdot.sv

.PHONY: model lint test formal syn equiv gls harden gls-routed regress clean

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

EXPAT_PRELOAD := $(if $(and $(wildcard $(OSS)/bin),$(wildcard /lib/x86_64-linux-gnu/libexpat.so.1)),LD_PRELOAD=/lib/x86_64-linux-gnu/libexpat.so.1,)

gls: syn                                 ## V6: top test on the synthesized netlist, Icarus + sky130 cell models
	$(EXPAT_PRELOAD) GLS=1 NETLIST=$(abspath build/syn/tt_um_neon_mxdot.v) $(PY) -m pytest tb/run_tests.py -q -k gls

PDK        ?= sky130A
HARDEN_DIR ?= $(HOME)/neonsilicon-runs/neon_mxdot
RUN_TAG    ?= m5

harden:                                  ## M5: LibreLane RTL -> GDS + DRC/LVS/STA/antenna on sky130
	mkdir -p $(HARDEN_DIR) build/harden
	../asic/librelane.sh librelane --pdk $(PDK) --run-tag $(RUN_TAG) --save-views-to build/harden ../asic/neon_mxdot/config.json

gls-routed:                              ## V6: top test on the post-PnR routed netlist
	$(EXPAT_PRELOAD) GLS=1 NETLIST=$(abspath build/harden/nl/tt_um_neon_mxdot.nl.v) $(PY) -m pytest tb/run_tests.py -q -k gls

regress: model lint test formal syn equiv gls

clean:
	rm -rf build formal/lane formal/core_*
