#!/usr/bin/env bash
# M0 toolchain for neon_mxdot, installed under ~/tools in WSL Ubuntu 24.04 (no root needed).
# 1. OSS CAD Suite (Yosys, SymbiYosys + solvers, EQY, Icarus, Verilator, GTKWave)
# 2. Python venv with cocotb, pytest, numpy (+ zstandard to unpack the PDK)
# 3. sky130 PDK: common + sky130_fd_sc_hd only, from the ciel release used by LibreLane
set -euo pipefail
OSS_TAG=2026-11-29
OSS_FILE=oss-cad-suite-linux-x64-20261129.tgz
PDK_TAG=sky130-ff08c23db8359afce3f134c454e7930586d0641c
T=$HOME/tools
mkdir -p "$T"

# A marker file, not bin/yosys, says the unpack finished: an interrupted unpack leaves a
# partial tree (2026-11-29: the host disk filled up mid-unpack).
if [ ! -f "$T/oss-cad-suite/.mxdot-complete" ]; then
  mkdir -p "$T/dl-oss" && cd "$T/dl-oss"
  want=$(curl -fsSLI "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/$OSS_TAG/$OSS_FILE" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
  have=$(stat -c %s "$OSS_FILE" 2>/dev/null || echo 0)
  if [ "$have" != "$want" ]; then
    curl -fsSL -o "$OSS_FILE" "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/$OSS_TAG/$OSS_FILE"
  fi
  rm -rf "$T/oss-cad-suite"
  tar -xzf "$OSS_FILE" -C "$T"
  touch "$T/oss-cad-suite/.mxdot-complete"
  rm -f "$OSS_FILE"
fi
echo "oss-cad-suite: $("$T/oss-cad-suite/bin/yosys" -V)"

if [ ! -x "$T/mxdot-venv/bin/python" ]; then
  python3 -m venv "$T/mxdot-venv"
fi
"$T/mxdot-venv/bin/pip" install -q --upgrade pip
"$T/mxdot-venv/bin/pip" install -q cocotb pytest numpy zstandard
"$T/mxdot-venv/bin/pip" install -q cocotb-coverage || echo "cocotb-coverage: not installable with this cocotb (coverage is collected by tb/coverage.py instead)"
"$T/mxdot-venv/bin/python" -c "import cocotb, numpy; print('cocotb', cocotb.__version__, 'numpy', numpy.__version__)"

if [ ! -d "$T/pdk/sky130A/libs.ref/sky130_fd_sc_hd" ]; then
  mkdir -p "$T/pdk/dl" && cd "$T/pdk/dl"
  base="https://github.com/fossi-foundation/ciel-releases/releases/download/$PDK_TAG"
  [ -f common.tar.zst ] || curl -fsSL -O "$base/common.tar.zst"
  [ -f sky130_fd_sc_hd.tar.zst ] || curl -fsSL -O "$base/sky130_fd_sc_hd.tar.zst"
  # unpack with tarfile's "data" filter: no absolute paths, no escapes from the target folder
  "$T/mxdot-venv/bin/python" -I - "$T/pdk/dl" "$T/pdk" <<'PY'
import os, sys, tarfile, zstandard
src, dst = sys.argv[1], sys.argv[2]
for name in ("common.tar.zst", "sky130_fd_sc_hd.tar.zst"):
    with open(os.path.join(src, name), "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
        with tarfile.open(fileobj=r, mode="r|") as t:
            t.extractall(dst, filter="data")
    print("unpacked", name)
PY
  rm -rf "$T/pdk/dl"
fi
ls "$T/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib" | head -3
echo "install_tools: downloads done"
