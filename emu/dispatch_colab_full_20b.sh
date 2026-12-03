#!/usr/bin/env bash
# Headless Colab A100/L4 GPU runner for full 24-layer openai/gpt-oss-20b ASIC verification.
set -euo pipefail

COLAB="${COLAB:-/opt/colab/bin/colab}"
GPU="${GPU:-A100}"
ROOT="/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"
OUT_JSON="$ROOT/emu/gpt_oss_20b_full_asic_report.json"
SID="${SID:-}"

if [ -z "$SID" ]; then
    echo "[colab] Provisioning fresh $GPU GPU session..."
    if ! NEW_OUT="$("$COLAB" new --gpu "$GPU" 2>&1)"; then
        echo "$NEW_OUT"
        echo "[colab] $GPU unavailable, falling back to L4..."
        GPU="L4"
        NEW_OUT="$("$COLAB" new --gpu "$GPU" 2>&1)"
    fi
    echo "$NEW_OUT"
    SID="$(printf '%s\n' "$NEW_OUT" | sed -n "s/.*Creating session '\([^']*\)'.*/\1/p" | head -n 1)"
    if [ -z "$SID" ]; then
        echo "[colab] ERROR: failed to parse session ID from colab new output" >&2
        exit 1
    fi
fi
echo "[colab] Active $GPU session: $SID"

cleanup() {
    if [ "${KEEP_SESSION:-0}" != "1" ]; then
        echo "[colab] Stopping GPU session $SID..."
        "$COLAB" stop -s "$SID" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

python3 - <<'EOF'
import zipfile
ROOT = "/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"
with zipfile.ZipFile("/tmp/neonsilicon_full20b.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{ROOT}/emu/gpt_oss_asic_emu.py", "gpt_oss_asic_emu.py")
    z.write(f"{ROOT}/neon_mxdot/model/mxdot_model.py", "mxdot_model.py")
    z.write(f"{ROOT}/neon_mxdot/model/mxfp4_ref.py", "mxfp4_ref.py")
    z.write(f"{ROOT}/emu/run_20b_full_gen_gpu.py", "run_20b_full_gen_gpu.py")
EOF

cat > /tmp/colab_boot_20b.py <<'EOF'
import os, subprocess, sys, zipfile
os.makedirs("/content/neonsilicon_emu", exist_ok=True)
zipfile.ZipFile("/content/neonsilicon_full20b.zip").extractall("/content/neonsilicon_emu")
p = subprocess.Popen(
    [sys.executable, "-u", "/content/neonsilicon_emu/run_20b_full_gen_gpu.py"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
for line in p.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
code = p.wait()
if code != 0:
    sys.exit(code)
EOF

echo "[colab] Uploading neonsilicon_full20b.zip..."
"$COLAB" upload -s "$SID" /tmp/neonsilicon_full20b.zip /content/neonsilicon_full20b.zip
echo "[colab] Executing full 24-layer openai/gpt-oss-20b verification on $GPU GPU..."
"$COLAB" exec -s "$SID" -f /tmp/colab_boot_20b.py
echo "[colab] Downloading full 24-layer ASIC verification report..."
"$COLAB" download -s "$SID" /content/gpt_oss_20b_full_asic_report.json "$OUT_JSON"
ls -la "$OUT_JSON"
