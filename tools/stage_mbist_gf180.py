"""Package AutoMBIST with one physical GF180D 64x8 bank for Colab or local use."""
import base64
import json
from pathlib import Path
import zlib

from neon_dft import generate_mbist_sv, generate_mbist_tb

macro = "gf180mcu_fd_ip_sram__sram64x8m8wm1"
name = "sram_64x8_sp"
sv = generate_mbist_sv(name, 64, 8)
sv = sv.replace("`timescale 1ns/1ps", "`ifdef MBIST_FAULT_INJECT\n`timescale 1ns/1ps\n`endif")
sv = sv.replace("r_i[0:0]", "r_i[0]").replace("spare_cnt[0:0]", "spare_cnt[0]")
start = sv.index("    sram_64x8_sp #(")
end = sv.index(");", start) + 2
sv = sv[:start] + f"""    // The foundry model samples inputs on its internally delayed clock.
    wire cen, gwen;
    wire [5:0] address;
    wire [7:0] data;
`ifdef MBIST_FAULT_INJECT
    // Model nonzero clock-to-Q and interconnect in the RTL test only.
    assign #5 {{cen, gwen, address, data}} = {{!mux_ce, !mux_we, mux_addr, mux_wd}};
`else
    assign {{cen, gwen, address, data}} = {{!mux_ce, !mux_we, mux_addr, mux_wd}};
`endif
    {macro} u_sram (
        .CLK(clk), .CEN(cen), .GWEN(gwen), .WEN(8'h00),
        .A(address), .D(data), .Q(sram_rd_raw)
    );""" + sv[end:]
tb = generate_mbist_tb(name, 64, 8).replace("always #5 ", "always #50 ")
source = Path("asic/sram16_gf180")
files = {p.name: p.read_text() for p in (source/"prepare.py", source/"pdn_m3_only.tcl")}
files.update({"mbist.sv": sv, "tb.sv": tb})
files["configure.py"] = '''
from pathlib import Path
import json
p = Path("config.json")
c = json.loads(p.read_text())
bank, = c["MACROS"].values()
bank["instances"] = {"u_sram": {"location": [110, 110], "orientation": "N"}}
c.update(DESIGN_NAME="mbist_sram_64x8_sp", VERILOG_FILES=["dir::mbist.sv"],
         PRIMARY_GDSII_STREAMOUT_TOOL="klayout", MAX_FANOUT_CONSTRAINT=6,
         CTS_SINK_CLUSTERING_SIZE=6, CTS_SINK_CLUSTERING_MAX_DIAMETER=100,
         PDN_MACRO_CONNECTIONS=["u_sram VDD VSS VDD VSS"],
         DIE_AREA=[0, 0, 680, 500], CORE_AREA=[15, 15, 665, 485])
p.write_text(json.dumps(c, indent=2))
'''
files["run.sh"] = f'''#!/bin/bash
set -eu
pdk=${{PDK_ROOT:-$HOME/.ciel}}
views=$pdk/gf180mcuD/libs.ref/gf180mcu_fd_ip_sram
python3 prepare.py "$views"
python3 configure.py
iverilog -g2012 -DMBIST_FAULT_INJECT -s tb_mbist_sram_64x8_sp -o sim \
    "$views/verilog/{macro}.v" mbist.sv tb.sv
timeout 60 vvp sim >simulation.log
grep AUTOMBIST_ALL_PASS simulation.log
if [[ -n ${{AFTER_GF:-}} ]]; then
    echo waiting >status
    until grep -qx finished "$AFTER_GF/status"; do sleep 30; done
fi
echo routing >status
librelane --manual-pdk --pdk-root "$pdk" -p gf180mcuD -j 2 --run-tag d1_mbist config.json
'''
out = Path("build/mbist_gf180")
out.mkdir(parents=True, exist_ok=True)
for key, data in files.items():
    (out/key).write_bytes(data.encode())
payload = base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
(out/"dispatch.py").write_text(f'''
from pathlib import Path
import base64,zlib,json,os,subprocess
root=Path("/content/mbist_gf180_v2")
root.mkdir()
for key,data in json.loads(zlib.decompress(base64.b64decode("{payload}"))).items():
    (root/key).write_text(data)
env=dict(os.environ, AFTER_GF="/content/signoff_gf3",
         PATH=str(next(Path("/nix/store").glob("*devshell-dir/bin/librelane")).parent)+":"+os.environ["PATH"])
p=subprocess.Popen(["bash","-c","bash run.sh; echo $? >exit"],env=env,cwd=root,
    stdout=open(root/"flow.log","w"),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(root,p.pid)
''')
