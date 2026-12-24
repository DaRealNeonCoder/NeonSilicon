from pathlib import Path, PurePosixPath
import json
import sys

directory = Path(__file__).parent
views = PurePosixPath(sys.argv[1])
macro = "gf180mcu_fd_ip_sram__sram64x8m8wm1"
ports = [
    "input clk",
    "input enable",
    "input write_enable",
    "input [3:0] bank",
    "input [5:0] address",
    "input [7:0] write_data",
    "output [7:0] read_data",
]
rtl = [
    "module sram16_cluster(\n`ifdef USE_POWER_PINS\n  inout VDD, inout VSS,\n`endif\n  " + ", ".join(ports) + ");",
    "  reg [3:0] read_bank;",
    "  wire [127:0] bank_data;",
    "  always @(posedge clk) if (enable) read_bank <= bank;",
    "  assign read_data = bank_data[read_bank*8 +: 8];",
]
for i in range(16):
    rtl.extend([
        f"  {macro} bank_{i:02d} (",
        f"    .CLK(clk), .CEN(!(enable && bank == 4'd{i})), .GWEN(!write_enable),",
        "`ifdef USE_POWER_PINS",
        "    .VDD(VDD), .VSS(VSS),",
        "`endif",
        f"    .WEN(8'h00), .A(address), .D(write_data), .Q(bank_data[{i*8} +: 8])",
        "  );",
    ])
rtl.append("endmodule")
(directory / "top.v").write_text("\n".join(rtl) + "\n")
(directory / "sram.vh").write_text(f"(* blackbox *) module {macro}(input CLK, CEN, GWEN, input [7:0] WEN, input [5:0] A, input [7:0] D, output [7:0] Q, inout VDD, VSS); endmodule\n")
config = {
    "DESIGN_NAME": "sram16_cluster",
    "VERILOG_FILES": ["dir::top.v"],
    "CLOCK_PORT": "clk",
    "CLOCK_PERIOD": 100,
    "USE_SLANG": True,
    "FP_SIZING": "absolute",
    "DIE_AREA": [0, 0, 2000, 1240],
    "CORE_AREA": [15, 15, 1985, 1225],
    "PL_TARGET_DENSITY_PCT": 30,
    "DRT_THREADS": 1,
    "PDN_MACRO_CONNECTIONS": ["bank_[0-9]+ VDD VSS VDD VSS"],
    "MACROS": {
        macro: {
            "lef": [str(views / "lef" / f"{macro}.lef")],
            "vh": ["dir::sram.vh"],
            "gds": [str(views / "gds" / f"{macro}.gds")],
            "lib": {
                f"*_{corner}": [str(views / "lib" / f"{macro}__{corner}.lib")]
                for corner in ("tt_025C_5v00", "ss_125C_4v50", "ff_n40C_5v50")
            },
            "spice": [str(views / "spice" / f"{macro}.spice")],
            "instances": {
                f"bank_{i:02d}": {"location": [55 + 475 * (i % 4), 75 + 285 * (i // 4)], "orientation": "N"}
                for i in range(16)
            },
        },
    },
    "EXTRA_SPICE_MODELS": [str(views / "spice" / f"{macro}.spice")],
}
# Preserve the successful Metal3 macro hookup. Abstract only the SRAM
# interiors for Magic DRC. KLayout and LVS still see the full stream.
pdk = views.parent.parent
deck = pdk / "libs.tech/klayout/tech/drc/gf180mcu.drc"
maglef = views / "maglef" / f"{macro}.mag"
for path in (deck, maglef):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
config.update(
    PDN_CFG="dir::pdn_m3_only.tcl",
    PL_MAX_DISPLACEMENT_X=500, PL_MAX_DISPLACEMENT_Y=400,
    MAGIC_DRC_MAGLEFS=[str(maglef)],
    KLAYOUT_DRC_RUNSET=str(deck),
    KLAYOUT_DRC_DEFINES=dict(
        metal_top="11K", metal_level="5LM", mim_option="B",
        feol="true", beol="true", offgrid="true", conn_drc="true",
        density="true", split_deep="false", slow_via="false", verbose="false",
    ),
    DESIGN_REPAIR_MAX_WIRE_LENGTH=300,
    GRT_DESIGN_REPAIR_MAX_WIRE_LENGTH=300,
    DESIGN_REPAIR_MAX_SLEW_PCT=35, DESIGN_REPAIR_MAX_CAP_PCT=35,
    GRT_DESIGN_REPAIR_MAX_SLEW_PCT=30, GRT_DESIGN_REPAIR_MAX_CAP_PCT=30,
    CTS_CLK_MAX_WIRE_LENGTH=300,
)
(directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
