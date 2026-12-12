"""Real-track emotional music score for the NeonSilicon GPT-OSS-20B ASIC explainer.

Run from video/, after make_explainer_timeline.py:
  python -I scripts/make_music_explainer.py

Reads pulled 48 kHz stereo WAV tracks from volcore/marketing/edit/volcore-explainer/music/,
RMS-matches every segment (~-14.5 dBFS), applies DSP transitions (vinyl/tape stops,
dynamic low-pass muffle sweeps), and writes:
  - public/explainer/music.wav     full stereo score synced to timeline.json
  - src/explainer/music_beats.json per-segment BPM, mood style, and timestamps for visualizers
"""

import json
import math
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TIMELINE = ROOT / "src" / "explainer" / "timeline.json"
MUSIC_DIR = Path(r"C:\Users\ZyBros\Documents\GitHub\volcore\marketing\edit\volcore-explainer\music")
OUT_WAV = ROOT / "public" / "explainer" / "music.wav"
OUT_BEATS = ROOT / "src" / "explainer" / "music_beats.json"
SR = 48000
TARGET_RMS_DB = -14.5

TRACKS = {
    "chill_day": ("01_lakey_inspired_chill_day.wav", 80.0, 10.0, 70.0),
    "lemon_tea": ("02_gyvus_lemon_tea.wav", 90.2, 25.0, 70.0),
    "blossom": ("03_lakey_inspired_blossom.wav", 137.9, 30.0, 80.0),
    "the_process": ("04_lakey_inspired_the_process.wav", 87.0, 35.0, 80.0),
    "twelve_speed": ("05_slynk_twelve_speed.wav", 173.9, 30.0, 80.0),
    "doctor_momentum": ("06_slynk_doctor_momentum.wav", 133.3, 195.0, 70.0),
    "arpy": ("07_dan_henig_arpy.wav", 116.5, 25.0, 70.0),
    "dont_leave": ("08_artificial_music_dont_leave_me_here_alone.wav", 90.9, 25.0, 70.0),
    "classique": ("09_francis_preve_classique.wav", 122.4, 15.0, 70.0),
    "copycat": ("10_rlumr_copycat.wav", 111.1, 40.0, 80.0),
}

_CACHE: dict[str, tuple[np.ndarray, float]] = {}


def load_track(key: str) -> tuple[np.ndarray, float]:
    if key in _CACHE:
        return _CACHE[key]
    fn, _bpm, ref0, ref_dur = TRACKS[key]
    p = MUSIC_DIR / fn
    if not p.exists():
        raise FileNotFoundError(f"Missing music track: {p}")
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == SR, f"{fn}: expected {SR} Hz, got {w.getframerate()}"
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if nch == 1:
        x = np.stack([x, x], axis=1)
    else:
        x = x.reshape(-1, nch)[:, :2]
    i0 = min(x.shape[0] - 1, int(ref0 * SR))
    i1 = min(x.shape[0], int((ref0 + ref_dur) * SR))
    ref = x[i0:i1] if i1 > i0 else x
    rms = float(np.sqrt(np.mean(ref ** 2) + 1e-12))
    target_lin = 10.0 ** (TARGET_RMS_DB / 20.0)
    gain = target_lin / rms
    _CACHE[key] = (x, gain)
    return x, gain


def slice_track(key: str, src_start: float, dur: float, gain_mul: float = 1.0) -> np.ndarray:
    x, base_gain = load_track(key)
    n = max(1, int(round(dur * SR)))
    i0 = max(0, int(round(src_start * SR)))
    if i0 + n <= x.shape[0]:
        out = x[i0 : i0 + n].copy()
    else:
        avail = x.shape[0] - i0
        out = np.zeros((n, 2), dtype=np.float64)
        out[:avail] = x[i0:]
        rem = n - avail
        out[avail:] = x[:rem]
    return out * (base_gain * gain_mul)


def lp_stereo_fft(st: np.ndarray, cutoff: float) -> np.ndarray:
    n = st.shape[0]
    if n < 16 or cutoff >= 20000.0:
        return st
    nfft = 1 << (n - 1).bit_length()
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    H = 1.0 / np.sqrt(1.0 + (f / max(cutoff, 30.0)) ** 4)
    out = np.empty_like(st)
    for ch in range(2):
        out[:, ch] = np.fft.irfft(np.fft.rfft(st[:, ch], nfft) * H, n=nfft)[:n]
    return out


def apply_muffle_sweep(st: np.ndarray, start_hz: float, end_hz: float, t0_frac: float = 0.0, t1_frac: float = 1.0) -> np.ndarray:
    n = st.shape[0]
    if n < 64:
        return st
    lo = min(start_hz, end_hz)
    hi = max(start_hz, end_hz)
    cutoffs = np.geomspace(max(80.0, lo), min(18000.0, hi), 6)
    tiers = [lp_stereo_fft(st, float(c)) for c in cutoffs]
    u = np.linspace(0.0, 1.0, n)
    w = np.clip((u - t0_frac) / max(1e-6, t1_frac - t0_frac), 0.0, 1.0)
    cur_log = np.log(start_hz) + (np.log(end_hz) - np.log(start_hz)) * w
    log_c = np.log(cutoffs)
    pos = np.interp(cur_log, log_c, np.arange(len(cutoffs), dtype=np.float64))
    idx0 = np.clip(np.floor(pos).astype(int), 0, len(cutoffs) - 2)
    frac = (pos - idx0)[:, None]
    out = np.zeros_like(st)
    for k in range(len(cutoffs) - 1):
        mask = idx0 == k
        if np.any(mask):
            out[mask] = tiers[k][mask] * (1.0 - frac[mask]) + tiers[k + 1][mask] * frac[mask]
    return out


def make_tape_stop(key: str, src_at: float, dur: float = 0.45, gain_mul: float = 0.92) -> np.ndarray:
    n = max(16, int(round(dur * SR)))
    u = np.linspace(0.0, 1.0, n)
    speed = (1.0 - u) ** 1.65
    src_offsets = np.cumsum(speed) / SR
    need = float(src_offsets[-1]) + 0.1
    src = slice_track(key, src_at, need, gain_mul=gain_mul)
    pos = np.clip(src_offsets * SR, 0.0, src.shape[0] - 1.001)
    i0 = pos.astype(int)
    frac = (pos - i0)[:, None]
    y = src[i0] * (1.0 - frac) + src[i0 + 1] * frac
    env = ((1.0 - u) ** 0.7)[:, None]
    fade_in = min(int(0.01 * SR), n)
    env[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    return y * env


def add_stereo(buf: np.ndarray, start_s: float, clip: np.ndarray, fade_in: float = 0.04, fade_out: float = 0.06):
    n_tot = buf.shape[0]
    i0 = int(round(start_s * SR))
    if i0 >= n_tot or clip.shape[0] == 0:
        return
    m = clip.shape[0]
    env = np.ones((m, 1), dtype=np.float64)
    fi = min(m // 2, max(1, int(round(fade_in * SR))))
    fo = min(m // 2, max(1, int(round(fade_out * SR))))
    if fade_in > 0:
        env[:fi, 0] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fi))
    if fade_out > 0:
        env[-fo:, 0] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo))
    shaped = clip * env
    if i0 < 0:
        shaped = shaped[-i0:]
        i0 = 0
    take = min(shaped.shape[0], n_tot - i0)
    if take > 0:
        buf[i0 : i0 + take] += shaped[:take]


def main():
    tl = json.loads(TIMELINE.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in tl["scenes"]}
    total = math.ceil(tl["duration"] * 30) / 30
    n_tot = int(round(total * SR))
    master = np.zeros((n_tot, 2), dtype=np.float64)
    beat_meta = []

    def cue(sid: str, idx: int) -> float:
        return by_id[sid]["lines"][idx]["start"]

    def place(start_s: float, end_s: float, track: str, src_start: float, style: str, energy: float = 0.85, gain: float = 1.0, fade_in: float = 0.05, fade_out: float = 0.08, post=None):
        dur = max(0.05, end_s - start_s)
        clip = slice_track(track, src_start, dur, gain_mul=gain)
        if post is not None:
            clip = post(clip)
        add_stereo(master, start_s, clip, fade_in=fade_in, fade_out=fade_out)
        bpm = TRACKS[track][1]
        beat_meta.append({"start": round(start_s, 3), "end": round(end_s, 3), "style": style, "bpm": bpm, "energy": energy})

    def stop_at(t_s: float, track: str, src_at: float, dur: float = 0.45):
        ts = make_tape_stop(track, src_at, dur=dur)
        add_stereo(master, t_s, ts, fade_in=0.005, fade_out=0.04)

    # Act 1: Hook (Twelve Speed DnB drop) -> vinyl tape-stop -> Deadpan ZeroDollar + Honest WhatIsAsic (Chill Day)
    t_hook_end = by_id["hook"]["end"]
    place(0.0, t_hook_end - 0.12, "twelve_speed", 31.0, "hype_neon", energy=0.98, gain=1.02, fade_in=0.02, fade_out=0.03)
    stop_at(t_hook_end - 0.12, "twelve_speed", 31.0 + (t_hook_end - 0.12), dur=0.44)
    beat_meta.append({"start": round(t_hook_end - 0.12, 3), "end": round(t_hook_end + 0.55, 3), "style": "deadpan_idle", "bpm": 0, "energy": 0.1})

    place(by_id["zerodollar"]["start"] + 0.55, by_id["zerodollar"]["end"], "chill_day", 10.0, "deadpan_idle", energy=0.45, gain=0.82, fade_in=0.25, fade_out=0.05)
    place(by_id["whatisasic"]["start"], by_id["whatisasic"]["end"], "chill_day", 10.0 + (by_id["zerodollar"]["end"] - by_id["zerodollar"]["start"] - 0.55), "honest_warm", energy=0.68, gain=0.92, fade_in=0.05, fade_out=0.18)

    # Act 2: GPT-OSS, MoE Hospital, MXFP4 Palette (Lemon Tea)
    place(by_id["gptoss"]["start"], by_id["mxfp4"]["end"], "lemon_tea", 25.0, "curious_chill", energy=0.78, gain=0.95, fade_in=0.15, fade_out=0.20)

    # Act 3: $0 Stack, Memory Highway, Zero-Multiplier, Brick #1 (The Process)
    place(by_id["stack"]["start"], by_id["brick1"]["end"], "the_process", 35.0, "honest_warm", energy=0.82, gain=0.96, fade_in=0.15, fade_out=0.20)

    # Act 4: RTL, Formal, Place & Route (Lemon Tea fresh slice)
    place(by_id["rtl"]["start"], by_id["pnr"]["end"], "lemon_tea", 68.0, "curious_chill", energy=0.76, gain=0.92, fade_in=0.15, fade_out=0.15)

    # Act 5: "Easy, right?" (Classique) -> Tape-stop -> GRT-0116 + 100C Sauna (Dont Leave muffled acoustic) -> Breakthrough beat bloom!
    t_wrong = cue("easy", 1) - 0.10
    place(by_id["easy"]["start"], t_wrong, "classique", 2.0, "easy_irony", energy=0.85, gain=0.94, fade_in=0.04, fade_out=0.02)
    stop_at(t_wrong, "classique", 2.0 + (t_wrong - by_id["easy"]["start"]), dur=0.42)

    t_bloom = cue("sauna", 2)
    place(
        t_wrong + 0.45,
        t_bloom - 0.05,
        "dont_leave",
        0.5,
        "pain_crimson",
        energy=0.55,
        gain=0.90,
        fade_in=0.10,
        fade_out=0.06,
        post=lambda st: apply_muffle_sweep(st, 6500.0, 380.0, 0.05, 0.85),
    )
    # Full beat blooms open on carry-select breakthrough through BIST!
    place(t_bloom, by_id["bist"]["end"], "dont_leave", 29.0, "triumph_gold", energy=0.90, gain=1.00, fade_in=0.03, fade_out=0.18)

    # Act 6: Norm & SwiGLU (Arpy) + Attention Trio & SDRAM/SoC (Copycat)
    place(by_id["normswiglu"]["start"], by_id["normswiglu"]["end"], "arpy", 25.0, "sleek_eng", energy=0.84, gain=0.96, fade_in=0.12, fade_out=0.15)
    place(by_id["attntrio"]["start"], by_id["sdramsoc"]["end"], "copycat", 40.0, "sleek_eng", energy=0.88, gain=0.96, fade_in=0.12, fade_out=0.15)

    # Act 7: Scale-up + 20B A100 Climax (Doctor Momentum clean instrumental synthwave)
    place(by_id["scale"]["start"], by_id["climax"]["end"], "doctor_momentum", 195.0, "hype_neon", energy=0.98, gain=1.02, fade_in=0.08, fade_out=0.25)

    # Act 8: Outro GDS Gallery (Blossom warm Rhodes + choir swell)
    place(by_id["outro"]["start"], total, "blossom", 30.0, "triumph_gold", energy=0.72, gain=0.92, fade_in=0.25, fade_out=1.60)

    # Soft limiter to prevent any clip before Remotion mix
    peak = float(np.max(np.abs(master)))
    if peak > 0.92:
        master *= 0.92 / peak
    pcm = np.clip(master * 32767.0, -32768, 32767).astype(np.int16)
    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT_WAV), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    beat_meta.sort(key=lambda x: x["start"])
    OUT_BEATS.write_text(json.dumps({"segments": beat_meta}, indent=1), encoding="utf-8")
    print(f"ok {OUT_WAV.name}: {total:.2f}s ({len(beat_meta)} segments), peak={peak:.3f}")


if __name__ == "__main__":
    main()
