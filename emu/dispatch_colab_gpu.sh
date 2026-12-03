#!/usr/bin/env bash
# Headless Colab GPU runner for NeonSilicon (uses /opt/colab/bin/colab in WSL, zero browser UI).
set -euo pipefail

COLAB="${COLAB:-/opt/colab/bin/colab}"
GPU="${GPU:-T4}"
ROOT="/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"
OUT_NPZ="$ROOT/neon_mxdot/tb/gpt_oss_20b_real_vectors.npz"
SID="${SID:-}"

if [ -z "$SID" ]; then
    echo "[colab] Provisioning fresh $GPU GPU session..."
    NEW_OUT="$("$COLAB" new --gpu "$GPU" 2>&1)"
    echo "$NEW_OUT"
    SID="$(printf '%s\n' "$NEW_OUT" | sed -n "s/.*Creating session '\([^']*\)'.*/\1/p" | head -n 1)"
    if [ -z "$SID" ]; then
        echo "[colab] ERROR: failed to parse session ID from colab new output" >&2
        exit 1
    fi
fi
echo "[colab] Active GPU session: $SID"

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
with zipfile.ZipFile("/tmp/neonsilicon_emu.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{ROOT}/emu/gpt_oss_asic_emu.py", "gpt_oss_asic_emu.py")
    z.write(f"{ROOT}/neon_mxdot/model/mxdot_model.py", "mxdot_model.py")
    z.write(f"{ROOT}/neon_mxdot/model/mxfp4_ref.py", "mxfp4_ref.py")
    z.write(f"{ROOT}/emu/run_20b_asic_gpu.py", "run_20b_asic_gpu.py")
EOF

cat > /tmp/colab_boot.py <<'EOF'
import os, subprocess, sys, zipfile
os.makedirs("/content/neonsilicon_emu", exist_ok=True)
zipfile.ZipFile("/content/neonsilicon_emu.zip").extractall("/content/neonsilicon_emu")
p = subprocess.Popen(
    [sys.executable, "-u", "/content/neonsilicon_emu/run_20b_asic_gpu.py"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
for line in p.stdout:
    if not line.startswith("REAL_20B_VEC_B64") and len(line) < 400:
        sys.stdout.write(line)
        sys.stdout.flush()
code = p.wait()
if code != 0:
    sys.exit(code)
EOF

echo "[colab] Uploading neonsilicon_emu.zip..."
"$COLAB" upload -s "$SID" /tmp/neonsilicon_emu.zip /content/neonsilicon_emu.zip
echo "[colab] Executing run_20b_asic_gpu.py on $GPU GPU..."
"$COLAB" exec -s "$SID" -f /tmp/colab_boot.py
echo "[colab] Downloading real openai/gpt-oss-20b Layer 0 vectors..."
"$COLAB" download -s "$SID" /content/gpt_oss_20b_real_vectors.npz "$OUT_NPZ"
ls -la "$OUT_NPZ"
