#!/usr/bin/env bash
# Run a command inside the pinned LibreLane Nix environment (WSL).
#
#   asic/librelane.sh librelane asic/e2m1_mul/config.json     harden a design
#   asic/librelane.sh librelane --smoke-test                  check the install
#   asic/librelane.sh                                         interactive shell
#
# The environment has OpenROAD, OpenSTA, Yosys, Magic, KLayout and Netgen.
# PDKs are fetched by ciel into ~/.ciel on first use.
# Run dirs go to ~/neonsilicon-runs (WSL ext4), because /mnt/c is slow and
# OpenROAD writes many small files.

set -euo pipefail
source /nix/var/nix/profiles/default/etc/profile.d/nix-daemon.sh
export LOCALE_ARCHIVE=/usr/lib/locale/locale-archive
LIBRELANE_DIR="${LIBRELANE_DIR:-$HOME/tools/librelane}"
cd "$LIBRELANE_DIR"

# Shell state does not cross into nix-shell --pure, so pass the caller's cwd
# and arguments through explicitly.
WORK="$OLDPWD"
if [ "$#" -eq 0 ]; then
    exec nix-shell --pure --keep DISPLAY --keep WAYLAND_DISPLAY --keep XDG_RUNTIME_DIR \
        --run "cd '$WORK' && exec bash"
fi
printf -v ARGS '%q ' "$@"
exec nix-shell --pure --keep DISPLAY --keep WAYLAND_DISPLAY --keep XDG_RUNTIME_DIR \
    --run "cd '$WORK' && $ARGS"
