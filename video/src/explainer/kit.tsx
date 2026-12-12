// Shared NeonSilicon visual kit & "juice" components (1920x1080, 30fps).
import React, { createContext, useContext } from "react";
import { Easing, Img, interpolate, staticFile, useCurrentFrame } from "remotion";
import * as InterMod from "@remotion/google-fonts/Inter";
import * as TightMod from "@remotion/google-fonts/InterTight";
import * as MonoMod from "@remotion/google-fonts/JetBrainsMono";

export const INTER = InterMod.loadFont("normal", { weights: ["400", "500", "600", "700", "800"], subsets: ["latin"] }).fontFamily;
export const TIGHT = TightMod.loadFont("normal", { weights: ["600", "700", "800"], subsets: ["latin"] }).fontFamily;
export const MONO = MonoMod.loadFont("normal", { weights: ["400", "500", "700"], subsets: ["latin"] }).fontFamily;

export const FPS = 30;
export const W = 1920;
export const H = 1080;

export const C = {
  bg: "#090B12",
  panel: "#121520",
  panel2: "#191D2C",
  line: "rgba(255,255,255,0.09)",
  line2: "rgba(255,255,255,0.18)",
  text: "#F3F6FA",
  muted: "#8C96AD",
  dim: "#525A6E",
  cyan: "#00E5FF",
  accent: "#00E5FF",
  hot: "#38BDF8",
  green: "#34D399",
  blue: "#6C7CFF",
  red: "#FF5A5F",
  yellow: "#FBBF24",
  purple: "#A779FF",
  orange: "#FF7A4D",
};

export type Line = { text: string; start: number; end: number };
export type SceneData = {
  id: string;
  v: string;
  start: number;
  end: number;
  lines: Line[];
  src?: string;
  chapter?: string;
};

type Ctx = { s: SceneData; dur: number; cues: number[] };
const SceneCtx = createContext<Ctx | null>(null);
export const SceneProvider = SceneCtx.Provider;
export const useScene = () => useContext(SceneCtx)!;
export const useCue = () => {
  const { cues, dur } = useScene();
  return (i: number, off = 0) => (cues[i] ?? dur) + off;
};

export const clamp = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
export const ease = Easing.bezier(0.16, 1, 0.3, 1);
export const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
export const prog = (f: number, a: number, len = 14, e: (t: number) => number = ease) =>
  interpolate(f, [a, a + len], [0, 1], { ...clamp, easing: e });
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const pop = (f: number, a: number, len = 16) => {
  const t = clamp01((f - a) / len);
  if (t <= 0) return 0;
  return 1 + Math.sin(t * Math.PI * 1.25) * Math.exp(-t * 4) * 0.35 - Math.exp(-t * 7) * (1 - t);
};

export const abs = (x: number, y: number, extra: React.CSSProperties = {}): React.CSSProperties => ({
  position: "absolute",
  left: x,
  top: y,
  ...extra,
});

export const Appear: React.FC<{
  at: number;
  len?: number;
  dy?: number;
  dx?: number;
  scale?: number;
  spring?: boolean;
  out?: number;
  style?: React.CSSProperties;
  children: React.ReactNode;
}> = ({ at, len = 14, dy = 24, dx = 0, scale = 1, spring = false, out, style, children }) => {
  const f = useCurrentFrame();
  const p = prog(f, at, len);
  const o = out === undefined ? 1 : 1 - prog(f, out, 10);
  const s = spring ? pop(f, at, len + 2) : lerp(scale, 1, p);
  return (
    <div
      style={{
        ...style,
        opacity: clamp01(p * o),
        transform: `${style?.transform ?? ""} translate(${(1 - p) * dx}px, ${(1 - p) * dy}px) scale(${s})`,
      }}
    >
      {children}
    </div>
  );
};

export const Panel: React.FC<{ style?: React.CSSProperties; glow?: string; children?: React.ReactNode }> = ({ style, glow, children }) => (
  <div
    style={{
      background: `linear-gradient(180deg, ${C.panel2}, ${C.panel})`,
      border: `2px solid ${glow ?? C.line}`,
      borderRadius: 24,
      boxShadow: `0 26px 70px rgba(0,0,0,0.55)${glow ? `, 0 0 42px ${glow}44` : ""}`,
      ...style,
    }}
  >
    {children}
  </div>
);

export const Chip: React.FC<{ color?: string; solid?: boolean; size?: number; style?: React.CSSProperties; children: React.ReactNode }> = ({
  color = C.cyan,
  solid,
  size = 24,
  style,
  children,
}) => (
  <div
    style={{
      display: "inline-flex",
      alignItems: "center",
      gap: 10,
      padding: `${size * 0.3}px ${size * 0.68}px`,
      borderRadius: 999,
      fontFamily: MONO,
      fontWeight: 700,
      fontSize: size,
      color: solid ? C.bg : color,
      background: solid ? color : `${color}1F`,
      border: `2px solid ${color}77`,
      whiteSpace: "nowrap",
      ...style,
    }}
  >
    {children}
  </div>
);

export const Title: React.FC<{ size?: number; color?: string; style?: React.CSSProperties; children: React.ReactNode }> = ({
  size = 68,
  color = C.text,
  style,
  children,
}) => (
  <div style={{ fontFamily: TIGHT, fontWeight: 800, fontSize: size, color, letterSpacing: -size * 0.025, lineHeight: 1.06, ...style }}>
    {children}
  </div>
);

export const Label: React.FC<{ size?: number; color?: string; weight?: number; mono?: boolean; style?: React.CSSProperties; children: React.ReactNode }> = ({
  size = 24,
  color = C.muted,
  weight = 600,
  mono = false,
  style,
  children,
}) => (
  <div style={{ fontFamily: mono ? MONO : INTER, fontWeight: weight, fontSize: size, color, lineHeight: 1.3, ...style }}>
    {children}
  </div>
);

export const Counter: React.FC<{ from?: number; to: number; at: number; len?: number; fmt?: (n: number) => string; style?: React.CSSProperties }> = ({
  from = 0,
  to,
  at,
  len = 30,
  fmt,
  style,
}) => {
  const f = useCurrentFrame();
  const v = lerp(from, to, prog(f, at, len, Easing.out(Easing.cubic)));
  return <span style={{ fontVariantNumeric: "tabular-nums", ...style }}>{fmt ? fmt(v) : Math.round(v).toLocaleString("en-US")}</span>;
};

export const Win: React.FC<{ title: string; w: number; h?: number; style?: React.CSSProperties; glow?: string; children?: React.ReactNode }> = ({
  title,
  w,
  h,
  style,
  glow,
  children,
}) => (
  <div
    style={{
      width: w,
      height: h,
      borderRadius: 22,
      overflow: "hidden",
      border: `2px solid ${glow ?? C.line2}`,
      background: "#0E111A",
      boxShadow: `0 34px 90px rgba(0,0,0,0.62)${glow ? `, 0 0 50px ${glow}44` : ""}`,
      ...style,
    }}
  >
    <div style={{ height: 48, display: "flex", alignItems: "center", gap: 10, padding: "0 18px", background: "#080A10", borderBottom: `1px solid ${C.line}` }}>
      {["#ff5f57", "#febc2e", "#28c840"].map((c) => (
        <div key={c} style={{ width: 13, height: 13, borderRadius: 7, background: c, opacity: 0.88 }} />
      ))}
      <div style={{ marginLeft: 10, fontFamily: MONO, fontWeight: 600, fontSize: 19, color: C.muted }}>{title}</div>
    </div>
    {children}
  </div>
);

export const Shot: React.FC<{
  src: string;
  w: number;
  h: number;
  zoomFrom?: number;
  zoomTo?: number;
  pos?: string;
  fit?: "cover" | "contain";
  bg?: string;
  style?: React.CSSProperties;
}> = ({ src, w, h, zoomFrom = 1, zoomTo = 1.05, pos = "50% 50%", fit = "cover", bg = "#090B12", style }) => {
  const f = useCurrentFrame();
  const { dur } = useScene();
  const s = interpolate(f, [0, dur], [zoomFrom, zoomTo], clamp);
  return (
    <div style={{ width: w, height: h, overflow: "hidden", position: "relative", background: bg, ...style }}>
      <Img
        src={staticFile(src)}
        style={{ width: "100%", height: "100%", objectFit: fit, objectPosition: pos, transform: `scale(${s})`, transformOrigin: pos, display: "block" }}
      />
    </div>
  );
};

export const Emoji: React.FC<{ name: string; size?: number; style?: React.CSSProperties }> = ({ name, size = 68, style }) => (
  <Img src={staticFile(`explainer/emojis/${name}.png`)} style={{ width: size, height: size, objectFit: "contain", display: "block", flexShrink: 0, ...style }} />
);

export const TempoBars: React.FC<{
  bpm?: number;
  bars?: number;
  color?: string;
  color2?: string;
  width?: number;
  height?: number;
  intensity?: number;
  style?: React.CSSProperties;
}> = ({ bpm = 116, bars = 16, color = C.cyan, color2 = C.purple, width = 120, height = 22, intensity = 1, style }) => {
  const f = useCurrentFrame();
  const beatPos = bpm > 0 ? (f / FPS) * (bpm / 60) : 0;
  const kick = bpm > 0 ? Math.exp(-((beatPos % 1) * 5.2)) : 0;
  const gap = Math.max(3, Math.floor((width / bars) * 0.28));
  const bw = Math.max(3, (width - gap * (bars - 1)) / bars);
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap, width, height, ...style }}>
      {Array.from({ length: bars }).map((_, i) => {
        const u = i / Math.max(1, bars - 1);
        const bell = Math.sin(u * Math.PI);
        const wave = 0.5 + 0.5 * Math.sin(beatPos * Math.PI * (2 + (i % 3)) + i * 0.85);
        const raw = (0.14 + 0.42 * wave * (0.45 + 0.55 * bell) + 0.44 * kick * (0.5 + 0.5 * bell)) * intensity;
        const h = Math.max(4, Math.min(height, height * raw));
        return (
          <div
            key={i}
            style={{
              width: bw,
              height: h,
              borderRadius: bw / 2,
              background: `linear-gradient(180deg, ${i % 2 === 0 ? color : color2}, ${color}66)`,
              opacity: 0.72 + 0.28 * kick,
            }}
          />
        );
      })}
    </div>
  );
};

export const ScreenFlash: React.FC<{ at: number; color?: string; maxOpacity?: number; len?: number }> = ({
  at,
  color = "#FFFFFF",
  maxOpacity = 0.28,
  len = 9,
}) => {
  const f = useCurrentFrame();
  if (f < at || f > at + len) return null;
  const o = maxOpacity * (1 - clamp01((f - at) / len)) ** 1.6;
  return <div style={{ position: "absolute", inset: 0, background: color, opacity: o, pointerEvents: "none" }} />;
};

export const MemeBadge: React.FC<{
  emoji: string;
  text: string;
  sub?: string;
  color?: string;
  rot?: number;
  emojiSize?: number;
  style?: React.CSSProperties;
}> = ({ emoji, text, sub, color = C.cyan, rot = -3, emojiSize = 64, style }) => (
  <div
    style={{
      display: "inline-flex",
      alignItems: "center",
      gap: 16,
      padding: "14px 24px",
      borderRadius: 22,
      background: "rgba(11,13,20,0.93)",
      border: `3px solid ${color}`,
      boxShadow: `0 22px 55px rgba(0,0,0,0.68), 0 0 36px ${color}44`,
      transform: `rotate(${rot}deg)`,
      ...style,
    }}
  >
    <Emoji name={emoji} size={emojiSize} />
    <div>
      <div style={{ fontFamily: TIGHT, fontWeight: 800, fontSize: 32, color: C.text, lineHeight: 1.08 }}>{text}</div>
      {sub ? <div style={{ fontFamily: MONO, fontWeight: 700, fontSize: 19, color, marginTop: 4 }}>{sub}</div> : null}
    </div>
  </div>
);
