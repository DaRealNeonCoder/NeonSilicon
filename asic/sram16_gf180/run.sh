#!/usr/bin/env bash
# Execute inside the LibreLane environment from the repository root.
set -euo pipefail
root=${PDK_ROOT:-$HOME/.ciel}
if [[ ! -d "$root/gf180mcuD" ]]; then
    root="$root/ciel/gf180mcu/versions/54435919abffb937387ec956209f9cf5fd2dfbee"
fi
root=$(realpath "$root")
test -d "$root/gf180mcuD/libs.ref/gf180mcu_fd_ip_sram" || { echo "Missing gf180mcuD under $root" >&2; exit 1; }
out=${GF180_OUT:-build/c2_sram16_maglef}
mkdir -p "$out"
cp "$(dirname "$0")"/{prepare.py,pdn_m3_only.tcl} "$out/"
python3 "$out/prepare.py" "$root/gf180mcuD/libs.ref/gf180mcu_fd_ip_sram"
exec librelane --manual-pdk --pdk-root "$root" --pdk gf180mcuD "$@" "$out/config.json"
