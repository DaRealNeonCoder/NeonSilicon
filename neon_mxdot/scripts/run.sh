#!/usr/bin/env bash
# Run a command in hw/neon_mxdot with the toolchain on PATH (Linux paths only: the Windows
# entries WSL appends contain spaces and parentheses, and some shadow Linux tools).
export PATH="$HOME/tools/mxdot-venv/bin:$HOME/tools/oss-cad-suite/bin:/usr/local/bin:/usr/bin:/bin"
export PDK_ROOT="${PDK_ROOT:-$HOME/tools/pdk}"
cd "$(dirname "$0")/.." || exit 1
exec "$@"
