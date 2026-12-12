// NeonSilicon GPT-OSS-20B ASIC Explainer (1920x1080, 30 fps)
// Captions-driven, real SKY130 GDS artifacts, beat-reactive mood palettes, DSP music & room-convolved SFX.
import React from "react";
import { AbsoluteFill, Audio, Sequence, interpolate, random, staticFile, useCurrentFrame } from "remotion";
import timeline from "./timeline.json";
import musicBeats from "./music_beats.json";
import { C, clamp, ease, FPS, INTER, prog, SceneData, SceneProvider, TempoBars, TIGHT } from "./kit";
import * as A from "./scenesA";
import * as B from "./scenesB";

export const EXPLAINER_FPS = FPS;
const SCENES = timeline.scenes as SceneData[];
export const EXPLAINER_FRAMES = Math.ceil(timeline.duration * FPS);
const sec = (s: number) => Math.round(s * FPS);

type BeatSeg = { start: number; end: number; style: string; bpm: number; energy: number };
const BEATS = (musicBeats as { segments: BeatSeg[] }).segments;

const VIEWS: Record<string, React.FC> = {
  HookSilicon: A.HookSilicon,
  ZeroDollar: A.ZeroDollar,
  WhatIsAsic: A.WhatIsAsic,
  GptOssIntro: A.GptOssIntro,
  MoeHospital: A.MoeHospital,
  Mxfp4Palette: A.Mxfp4Palette,
  ZeroDollarStack: A.ZeroDollarStack,
  MemoryHighway: A.MemoryHighway,
  ZeroMultiplier: A.ZeroMultiplier,
  BrickOne: A.BrickOne,
  RtlVsSoftware: A.RtlVsSoftware,
  FormalProof: B.FormalProof,
  PlaceAndRoute: B.PlaceAndRoute,
  EasyRight: B.EasyRight,
  TimingSauna: B.TimingSauna,
  BistInspector: B.BistInspector,
  NormAndSwiglu: B.NormAndSwiglu,
  AttentionTrio: B.AttentionTrio,
  SdramAndSoc: B.SdramAndSoc,
  WideArrayScale: B.WideArrayScale,
  TwentyBClimax: B.TwentyBClimax,
  OutroGallery: B.OutroGallery,
};

const cuesOf = (s: SceneData) => s.lines.map((l) => sec(l.start - s.start));
const span = (s: SceneData) => [sec(s.start), sec(s.end)] as const;

const MOOD_PALETTE: Record<string, { g1: string; g2: string; base: string; gridOp: number; bar1: string; bar2: string; hi: string }> = {
  hype_neon: { g1: "rgba(0,229,255,0.24)", g2: "rgba(167,121,255,0.22)", base: "#080A14", gridOp: 0.85, bar1: C.cyan, bar2: C.purple, hi: C.cyan },
  deadpan_idle: { g1: "rgba(100,118,145,0.10)", g2: "rgba(65,75,95,0.08)", base: "#090B10", gridOp: 0.35, bar1: "#7B8BA6", bar2: "#556075", hi: C.red },
  honest_warm: { g1: "rgba(251,191,36,0.18)", g2: "rgba(0,229,255,0.12)", base: "#0D0C12", gridOp: 0.58, bar1: C.yellow, bar2: C.cyan, hi: C.yellow },
  curious_chill: { g1: "rgba(20,184,166,0.20)", g2: "rgba(108,124,255,0.16)", base: "#090D14", gridOp: 0.68, bar1: C.green, bar2: C.blue, hi: C.cyan },
  easy_irony: { g1: "rgba(52,211,153,0.28)", g2: "rgba(140,255,200,0.14)", base: "#081310", gridOp: 0.72, bar1: C.green, bar2: "#9BFFD0", hi: C.green },
  pain_crimson: { g1: "rgba(255,62,70,0.28)", g2: "rgba(140,32,48,0.22)", base: "#12090C", gridOp: 0.82, bar1: C.red, bar2: C.orange, hi: C.red },
  sleek_eng: { g1: "rgba(108,124,255,0.22)", g2: "rgba(0,229,255,0.16)", base: "#0A0C16", gridOp: 0.76, bar1: C.blue, bar2: C.cyan, hi: C.hot },
  triumph_gold: { g1: "rgba(251,191,36,0.22)", g2: "rgba(52,211,153,0.20)", base: "#0B0E14", gridOp: 0.72, bar1: C.yellow, bar2: C.green, hi: C.yellow },
};

const activeBeatAt = (t: number): BeatSeg => {
  for (let i = BEATS.length - 1; i >= 0; i--) {
    if (t >= BEATS[i].start - 0.001) return BEATS[i];
  }
  return BEATS[0] ?? { start: 0, end: 10, style: "hype_neon", bpm: 120, energy: 0.8 };
};

const Background: React.FC = () => {
  const f = useCurrentFrame();
  const t = f / FPS;
  const seg = activeBeatAt(t);
  const pal = MOOD_PALETTE[seg.style] ?? MOOD_PALETTE.hype_neon;
  const beatPos = seg.bpm > 0 ? (t - seg.start) * (seg.bpm / 60) : 0;
  const pulse = seg.bpm > 0 ? Math.exp(-((beatPos % 1) * 5.5)) * seg.energy : 0;
  const speed = seg.bpm > 120 ? 0.58 : seg.bpm > 0 ? 0.30 : 0.06;
  const x1 = 22 + Math.sin(f / 85) * 14;
  const y1 = 25 + Math.cos(f / 105) * 10;
  const x2 = 78 + Math.cos(f / 95) * 14;
  const y2 = 75 + Math.sin(f / 115) * 10;
  const rad1 = 1050 + pulse * 145;
  const rad2 = 1050 + pulse * 125;

  return (
    <AbsoluteFill style={{ background: pal.base }}>
      <AbsoluteFill
        style={{
          background: `radial-gradient(${rad1.toFixed(0)}px 820px at ${x1}% ${y1}%, ${pal.g1}, transparent 70%), radial-gradient(${rad2.toFixed(0)}px 900px at ${x2}% ${y2}%, ${pal.g2}, transparent 70%)`,
        }}
      />
      <AbsoluteFill
        style={{
          backgroundImage: "radial-gradient(rgba(255,255,255,0.065) 1.5px, transparent 1.5px)",
          backgroundSize: "48px 48px",
          backgroundPosition: `${(f * speed) % 48}px 0px`,
          opacity: pal.gridOp * (0.85 + 0.25 * pulse),
        }}
      />
    </AbsoluteFill>
  );
};

const TempoAccent: React.FC = () => {
  const f = useCurrentFrame();
  const t = f / FPS;
  const seg = activeBeatAt(t);
  if (!seg || seg.bpm <= 0) return null;
  const pal = MOOD_PALETTE[seg.style] ?? MOOD_PALETTE.hype_neon;
  return (
    <div style={{ position: "absolute", right: 36, bottom: 16, opacity: 0.34, pointerEvents: "none" }}>
      <TempoBars bpm={seg.bpm} bars={14} color={pal.bar1} color2={pal.bar2} width={112} height={20} intensity={seg.energy} />
    </div>
  );
};

const Finish: React.FC = () => {
  const f = useCurrentFrame();
  return (
    <>
      <AbsoluteFill style={{ background: "radial-gradient(ellipse 85% 75% at 50% 45%, transparent 60%, rgba(0,0,0,0.62) 100%)", pointerEvents: "none" }} />
      <AbsoluteFill
        style={{
          backgroundImage: `url(${staticFile("explainer/grain.png")})`,
          backgroundSize: "512px 512px",
          backgroundPosition: `${Math.floor(random(`gx${f}`) * 512)}px ${Math.floor(random(`gy${f}`) * 512)}px`,
          opacity: 0.045,
          mixBlendMode: "overlay",
          pointerEvents: "none",
        }}
      />
    </>
  );
};

type TransKind = "cut" | "whipL" | "whipR" | "slam" | "lift";
const TRANS: Record<string, TransKind> = {
  hook: "cut",
  zerodollar: "cut",
  whatisasic: "whipR",
  gptoss: "whipL",
  moe: "lift",
  mxfp4: "whipR",
  stack: "lift",
  highway: "whipL",
  zeromul: "slam",
  brick1: "whipR",
  rtl: "whipL",
  formal: "lift",
  pnr: "whipR",
  easy: "slam",
  sauna: "whipL",
  bist: "whipR",
  normswiglu: "slam",
  attntrio: "whipL",
  sdramsoc: "whipR",
  scale: "slam",
  climax: "slam",
  outro: "lift",
};

const SceneTransition: React.FC<{ id: string; dur: number; first: boolean; children: React.ReactNode }> = ({ id, dur, first, children }) => {
  const f = useCurrentFrame();
  if (first) {
    const out = interpolate(f, [dur - 5, dur], [1, 0], clamp);
    return <AbsoluteFill style={{ opacity: out }}>{children}</AbsoluteFill>;
  }
  const kind = TRANS[id] ?? "lift";
  const out = interpolate(f, [dur - 6, dur], [1, 0], clamp);

  if (kind === "cut") {
    const punch = interpolate(f, [0, 5], [1.035, 1], { ...clamp, easing: ease });
    return <AbsoluteFill style={{ opacity: out, transform: `scale(${punch})` }}>{children}</AbsoluteFill>;
  }
  if (kind === "whipL" || kind === "whipR") {
    const dir = kind === "whipL" ? 1 : -1;
    const p = interpolate(f, [0, 9], [0, 1], { ...clamp, easing: ease });
    const dx = (1 - p) * 140 * dir;
    const skew = (1 - p) * 3.5 * dir;
    return <AbsoluteFill style={{ opacity: Math.min(prog(f, 0, 5), out), transform: `translateX(${dx.toFixed(1)}px) skewX(${skew.toFixed(2)}deg)` }}>{children}</AbsoluteFill>;
  }
  if (kind === "slam") {
    const p = interpolate(f, [0, 8], [0, 1], { ...clamp, easing: ease });
    const s = 0.94 + 0.06 * p;
    return <AbsoluteFill style={{ opacity: Math.min(prog(f, 0, 5), out), transform: `scale(${s.toFixed(4)})` }}>{children}</AbsoluteFill>;
  }
  const inn = interpolate(f, [0, 9], [0, 1], { ...clamp, easing: ease });
  const lift = (1 - inn) * 18;
  return <AbsoluteFill style={{ opacity: Math.min(inn, out), transform: `translateY(${lift.toFixed(1)}px)` }}>{children}</AbsoluteFill>;
};

const SourceCredit: React.FC = () => {
  const f = useCurrentFrame();
  const s = SCENES.find((x) => f >= sec(x.start) && f < sec(x.end));
  if (!s || !s.src) return null;
  const local = f - sec(s.start);
  const dur = sec(s.end) - sec(s.start);
  const srcO = prog(local, 10, 10) * interpolate(local, [dur - 8, dur], [1, 0], clamp);
  return (
    <div
      style={{
        position: "absolute",
        left: 36,
        bottom: 14,
        maxWidth: 960,
        fontFamily: INTER,
        fontWeight: 500,
        fontSize: 16,
        color: C.muted,
        opacity: srcO * 0.82,
        textShadow: "0 2px 8px rgba(0,0,0,0.9)",
        pointerEvents: "none",
      }}
    >
      Source: {s.src}
    </div>
  );
};

// Kinetic word-reveal captions in dedicated bottom safe zone (top: 842)
type Word = { text: string; hi: boolean };
const parseWords = (t: string): Word[] => {
  const clean = t.replace(/`/g, "");
  const out: Word[] = [];
  let hi = false;
  let cur = "";
  let curHi = false;
  for (const ch of clean) {
    if (ch === "*") {
      hi = !hi;
      if (hi) curHi = true;
      continue;
    }
    if (ch === " ") {
      if (cur) out.push({ text: cur, hi: curHi });
      cur = "";
      curHi = hi;
      continue;
    }
    if (hi) curHi = true;
    cur += ch;
  }
  if (cur) out.push({ text: cur, hi: curHi });
  return out;
};

const LINES = SCENES.flatMap((s) => s.lines.map((l) => ({ ...l, w: parseWords(l.text) })));

const Captions: React.FC = () => {
  const f = useCurrentFrame();
  const t = f / FPS;
  const l = LINES.find((x) => t >= x.start && t < x.end + 0.1);
  const seg = activeBeatAt(t);
  const hiCol = (MOOD_PALETTE[seg.style] ?? MOOD_PALETTE.hype_neon).hi;

  return (
    <>
      <AbsoluteFill style={{ background: "linear-gradient(180deg, transparent 70%, rgba(6,7,12,0.82) 86%, rgba(6,7,12,0.95) 100%)", pointerEvents: "none" }} />
      {l ? (
        <div style={{ position: "absolute", left: 0, right: 0, top: 842, display: "flex", justifyContent: "center", pointerEvents: "none" }}>
          <div
            style={{
              maxWidth: 1580,
              textAlign: "center",
              fontFamily: INTER,
              fontWeight: 700,
              fontSize: 50,
              lineHeight: 1.2,
              letterSpacing: -0.5,
              color: C.text,
              textWrap: "balance",
              opacity: interpolate(f, [sec(l.end) - 5, sec(l.end) + 3], [1, 0], clamp),
              textShadow: "0 4px 18px rgba(0,0,0,0.92)",
            }}
          >
            {l.w.map((w, i) => {
              const p = prog(f, sec(l.start) + i * 1.05, 8);
              return (
                <React.Fragment key={i}>
                  <span
                    style={{
                      display: "inline-block",
                      opacity: p,
                      transform: `translateY(${(1 - p) * 14}px)`,
                      color: w.hi ? hiCol : C.text,
                      fontFamily: w.hi ? TIGHT : INTER,
                      fontWeight: w.hi ? 800 : 700,
                    }}
                  >
                    {w.text}
                  </span>
                  {i < l.w.length - 1 ? " " : ""}
                </React.Fragment>
              );
            })}
          </div>
        </div>
      ) : null}
    </>
  );
};

// Frame-exact room-convolved SFX plan
type Fx = { at: number; src: string; vol: number };
const I = (n: string) => `idle/sfx/${n}.wav`;
const X = (n: string) => `explainer/sfx/${n}.wav`;

const PLAN: Record<string, (c: (i: number, off?: number) => number, dur: number) => [number, string, number][]> = {
  HookSilicon: (c) => [
    [2, X("impact_hall"), 0.45],
    [c(1, -30), X("riser_1s"), 0.36],
    [c(1), X("drop"), 0.54],
    [c(1), X("impact_hall"), 0.44],
    [c(2, -30), X("riser_1s"), 0.34],
    [c(2), X("drop"), 0.48],
    [c(2, 6), X("type_sentence"), 0.34],
    [c(2, 30), I("chime"), 0.28],
  ],
  ZeroDollar: (c) => [
    [0, X("scratch"), 0.42],
    [6, X("vine_boom"), 0.56],
    [c(1), X("impact_hall"), 0.42],
    [c(1, 22), X("sad_horn"), 0.24],
  ],
  WhatIsAsic: (c) => [
    [c(1), I("pop"), 0.20],
    [c(1, 16), I("pop"), 0.20],
    [c(1, 32), I("pop"), 0.20],
    [c(2), X("swish"), 0.26],
    [c(2, 4), I("chime"), 0.28],
    [c(3, 4), X("error"), 0.30],
  ],
  GptOssIntro: (c) => [
    [4, X("whip"), 0.24],
    [c(1), I("pop"), 0.22],
    [c(1, 18), I("pop"), 0.22],
  ],
  MoeHospital: (c) => [
    [c(1, 10), X("click"), 0.20],
    [c(1, 15), X("click"), 0.20],
    [c(1, 20), X("click"), 0.20],
    [c(1, 25), X("click"), 0.20],
    [c(1, 32), I("chime"), 0.24],
  ],
  Mxfp4Palette: (c) => [
    [8, X("swish"), 0.20],
    [c(1, 8), X("spinup"), 0.32],
    [c(1, 24), I("chime"), 0.24],
  ],
  ZeroDollarStack: (c) => [
    [6, X("stamp"), 0.30],
    [c(1), I("pop"), 0.18],
    [c(1, 12), I("pop"), 0.18],
    [c(1, 24), I("pop"), 0.18],
  ],
  MemoryHighway: (c) => [
    [4, X("whip"), 0.22],
    [c(1), I("clack"), 0.24],
    [c(1, 20), X("sad_horn"), 0.18],
  ],
  ZeroMultiplier: (c) => [
    [16, X("impact_hall"), 0.48],
    [c(1), X("swish"), 0.24],
    [c(2), X("stamp"), 0.34],
    [c(2, 6), I("chime"), 0.26],
  ],
  BrickOne: (c) => [
    [6, X("success"), 0.26],
    [c(1, 22), X("stamp"), 0.30],
    [c(1, 26), I("chime"), 0.26],
  ],
  RtlVsSoftware: (c) => [
    [4, I("clack"), 0.22],
    [c(1), X("whip"), 0.24],
    [c(1, 22), I("pop"), 0.22],
  ],
  FormalProof: (c) => [
    [6, X("success"), 0.24],
    [c(1), X("stamp"), 0.36],
    [c(1, 6), I("chime"), 0.26],
  ],
  PlaceAndRoute: (c) => [
    [6, I("pop"), 0.20],
    [c(1), X("swish"), 0.22],
    [c(1, 22), X("spinup"), 0.30],
    [c(1, 48), I("chime"), 0.26],
  ],
  EasyRight: (c) => [
    [18, X("click"), 0.26],
    [c(1, -2), X("scratch"), 0.44],
    [c(1), X("buzzer"), 0.46],
    [c(1, 4), X("impact_hall"), 0.42],
    [c(2), X("success"), 0.28],
  ],
  TimingSauna: (c) => [
    [c(1, 14), X("error"), 0.34],
    [c(2, -30), X("riser_1s"), 0.38],
    [c(2), X("drop"), 0.54],
    [c(2, 4), X("yay"), 0.42],
    [c(2, 10), I("chime"), 0.28],
  ],
  BistInspector: (c) => [
    [6, X("whip"), 0.22],
    [c(1), X("stamp"), 0.34],
    [c(1, 6), X("success"), 0.26],
  ],
  NormAndSwiglu: (c) => [
    [c(1, -2), X("whip"), 0.24],
    [c(2, -2), X("whip"), 0.24],
    [c(2, 6), I("chime"), 0.24],
  ],
  AttentionTrio: (c) => [
    [4, I("pop"), 0.20],
    [c(1, -2), X("whip"), 0.22],
    [c(2), X("stamp"), 0.28],
  ],
  SdramAndSoc: (c) => [
    [6, X("success"), 0.26],
    [c(1), X("whip"), 0.24],
    [c(1, 12), I("chime"), 0.24],
  ],
  WideArrayScale: (c) => [
    [4, X("impact_hall"), 0.44],
    [c(1, 4), X("spinup"), 0.34],
    [c(1, 34), X("drop"), 0.46],
    [c(1, 38), I("chime"), 0.28],
  ],
  TwentyBClimax: (c) => [
    [c(1, -30), X("riser_1s"), 0.40],
    [c(1), X("drop"), 0.56],
    [c(1, 2), X("impact_hall"), 0.48],
    [c(2), X("type_quote"), 0.30],
    [c(2, 34), X("yay"), 0.38],
  ],
  OutroGallery: (c) => [
    [4, I("chime"), 0.28],
    [c(2), I("pop"), 0.20],
  ],
};

const ALL_FX: Fx[] = SCENES.flatMap((s) => {
  const fn = PLAN[s.v];
  if (!fn) return [];
  const [a, b] = span(s);
  const cues = cuesOf(s);
  const c = (i: number, off = 0) => (cues[i] ?? b - a) + off;
  return fn(c, b - a)
    .map(([at, src, vol]) => ({ at: a + at, src, vol }))
    .filter((x) => x.at >= 0 && x.at < EXPLAINER_FRAMES - 4);
});

export const Explainer: React.FC = () => (
  <AbsoluteFill style={{ background: C.bg }}>
    <Background />
    <Audio src={staticFile("explainer/music.wav")} volume={0.82} />
    {ALL_FX.map((fx, i) => (
      <Sequence key={i} from={fx.at} durationInFrames={90}>
        <Audio src={staticFile(fx.src)} volume={fx.vol} />
      </Sequence>
    ))}
    {SCENES.map((s, idx) => {
      const [a, b] = span(s);
      const dur = Math.max(1, b - a);
      const View = VIEWS[s.v];
      if (!View) return null;
      return (
        <Sequence key={s.id} from={a} durationInFrames={dur}>
          <SceneProvider value={{ s, dur, cues: cuesOf(s) }}>
            <SceneTransition id={s.id} dur={dur} first={idx === 0}>
              <View />
            </SceneTransition>
          </SceneProvider>
        </Sequence>
      );
    })}
    <Captions />
    <SourceCredit />
    <TempoAccent />
    <Finish />
  </AbsoluteFill>
);
