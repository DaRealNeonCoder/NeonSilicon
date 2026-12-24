"""Generate self-contained Colab exec files from the local candidate sources."""
import base64
import json
from pathlib import Path
import zlib

out = Path("build/signoff_queue")
out.mkdir(parents=True, exist_ok=True)
sky = {}
for top in ("vec_add_fp32", "rmsnorm_lut"):
    vec = top.startswith("vec")
    src = Path("rtl/norm" if vec else "build/rms_early_select") / (top + ".sv")
    config = json.loads(Path(f"asic/{top}/config.json").read_text())
    assert config["CLOCK_PERIOD"] == 20
    config.update(VERILOG_FILES=["dir::" + src.name],
                  RUN_POST_GRT_DESIGN_REPAIR=True,
                  GRT_DESIGN_REPAIR_MAX_SLEW_PCT=30,
                  GRT_DESIGN_REPAIR_MAX_CAP_PCT=25,
                  DESIGN_REPAIR_MAX_SLEW_PCT=30,
                  MAX_FANOUT_CONSTRAINT=8 if vec else 12,
                  PL_RESIZER_SETUP_SLACK_MARGIN=1.0,
                  GRT_RESIZER_SETUP_SLACK_MARGIN=2.5)
    sky[top + "/" + src.name] = src.read_text()
    sky[top + "/config.json"] = json.dumps(config, indent=2)

gf = {str(p.as_posix()): p.read_text() for p in Path("asic/sram16_gf180").glob("*")
      if p.suffix in (".py", ".sh", ".tcl")}
for name, files, commands in [
    ("sky", sky, [f"librelane --manual-pdk --pdk-root /root/.ciel -p sky130A -j 2 --run-tag a5_repair3 {t}/config.json"
                  for t in ("vec_add_fp32", "rmsnorm_lut")]),
    ("gf", gf, ["bash asic/sram16_gf180/run.sh -j 2 --run-tag c2_repair3"]),
]:
    payload = base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
    script = f'''import base64,json,zlib,subprocess
from pathlib import Path
root=Path("/content/signoff_{name}3")
root.mkdir()
for key,data in json.loads(zlib.decompress(base64.b64decode("{payload}"))).items():
    dest=root/key
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(data)
worker="""set -eu
cd $1
echo waiting >status
while ps -p {62124 if name == "sky" else 16818} -o stat= | grep -qv '^Z' || ps -eo stat=,comm= | grep -Ev '^Z' | grep -Eq 'openroad|librelane|klayout|magic|netgen|yosys'; do sleep 30; done
bins=(/nix/store/*devshell-dir/bin/librelane)
export PATH=$(dirname "${{bins[0]}}"):$PATH
which librelane
"""
for i,cmd in enumerate({commands!r}):
    worker+=f"echo running-{{i}} >status\\n{{cmd}} >job{{i}}.log 2>&1 && rc=0 || rc=$?\\necho $rc >job{{i}}.exit\\n"
worker+="echo finished >status\\n"
(root/'run.sh').write_text(worker)
proc=subprocess.Popen(['bash','run.sh',str(root)],cwd=root,start_new_session=True,
    stdout=open(root/'queue.log','w'),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
print(root,proc.pid)
'''
    (out / (name + ".py")).write_text(script)
