#!/usr/bin/env bash
# One-time toolchain install for WSL Ubuntu 24.04. Free and open source only.
# Installs a pinned OSS CAD Suite build to /opt/oss-cad-suite.
# Run as root (the WSL default here): bash setup_wsl.sh
set -euo pipefail

OCS_DATE="${OCS_DATE:-2026-11-21}"
OCS_FILE="oss-cad-suite-linux-x64-${OCS_DATE//-/}.tgz"
OCS_URL="https://github.com/YosysHQ/oss-cad-suite-build/releases/download/${OCS_DATE}/${OCS_FILE}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# Verilator compiles its models with the system C++ compiler.
apt-get install -y -qq build-essential make git

if [ -x /opt/oss-cad-suite/bin/yosys ]; then
    echo "OSS CAD Suite already in /opt/oss-cad-suite; delete it to reinstall."
else
    mkdir -p /opt/ocs-dl
    curl -sSL -o "/opt/ocs-dl/${OCS_FILE}" "$OCS_URL"
    tar -xzf "/opt/ocs-dl/${OCS_FILE}" -C /opt
    rm -f "/opt/ocs-dl/${OCS_FILE}"
fi

source /opt/oss-cad-suite/environment
python3 -c "import numpy" 2>/dev/null || /opt/oss-cad-suite/py3bin/python3 -m pip install --no-cache-dir -q numpy
yosys -V
verilator --version
python3 -c "import cocotb, numpy; print('cocotb', cocotb.__version__, 'numpy', numpy.__version__)"
