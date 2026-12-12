// NeonSilicon Explainer — Scenes 1–11 (Acts 1–4 first half)
import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame } from "remotion";
import {
  abs, Appear, C, Chip, clamp, Counter, Emoji, Label, MemeBadge, MONO,
  Panel, pop, ScreenFlash, Shot, TIGHT, Title, useCue, Win,
} from "./kit";

// 1. HOOK: Real GDS macro zoom -> 3-panel silicon slam -> live 32/32 A100 Fibonacci match
export const HookSilicon: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  const fib = " 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181";
  const chars = Math.floor(interpolate(f, [c2 + 6, c2 + 54], [0, fib.length], clamp));

  return (
    <AbsoluteFill>
      {/* Phase 0: Full-bleed real GDS macro zoom */}
      <Appear at={0} len={10} out={c1 - 4} style={{ position: "absolute", inset: 0 }}>
        <div style={abs(110, 56)}>
          <Win title="klayout · tt_um_neon_mxdot.gds (SKY130 130nm · 677×226 µm)" w={1700} h={730} glow={C.cyan}>
            <Shot src="artifacts/tt_um_neon_mxdot_layout.png" w={1700} h={682} zoomFrom={1.18} zoomTo={1.0} fit="contain" bg="#07090F" />
          </Win>
        </div>
        <Appear at={12} spring style={abs(150, 128)}>
          <Chip color={C.cyan} solid size={24}>NEONSILICON · GPT-OSS-20B ASIC</Chip>
        </Appear>
      </Appear>

      {/* Phase 1: 3-panel real GDS slam */}
      <Appear at={c1 - 2} len={10} out={c2 - 4} style={{ position: "absolute", inset: 0 }}>
        <div style={{ ...abs(90, 68), display: "flex", gap: 28, width: 1740 }}>
          {[
            { name: "tt_um_neon_mxdot", sub: "12,075 cells · 4.10 mW", img: "artifacts/tt_um_neon_mxdot_layout.png", col: C.cyan },
            { name: "swiglu_pwl64", sub: "13,431 cells · 64-seg PWL", img: "artifacts/swiglu_pwl64_layout.png", col: C.purple },
            { name: "rmsnorm_lut", sub: "14,211 cells · max_ulp=2", img: "artifacts/rmsnorm_lut_layout.png", col: C.green },
          ].map((b, i) => (
            <Appear key={b.name} at={c1 + i * 7} len={10} scale={0.92} style={{ flex: 1 }}>
              <Panel glow={b.col} style={{ padding: 16 }}>
                <Shot src={b.img} w={524} h={360} zoomFrom={1.06} zoomTo={1.0} fit="contain" bg="#07090F" style={{ borderRadius: 14 }} />
                <div style={{ marginTop: 14, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <Label size={24} color={C.text} mono weight={700}>{b.name}</Label>
                  <Chip color={b.col} size={18}>0 DRC/LVS</Chip>
                </div>
                <Label size={20} color={C.muted} style={{ marginTop: 4 }}>{b.sub}</Label>
              </Panel>
            </Appear>
          ))}
        </div>
        <Appear at={c1 + 22} spring style={{ ...abs(0, 595), width: 1920, display: "flex", justifyContent: "center", gap: 26 }}>
          <Chip color={C.cyan} size={30}>12 HARDENED GDS BLOCKS</Chip>
          <Chip color={C.purple} size={30}>135,468+ STD CELLS</Chip>
          <Chip color={C.green} size={30}>0 DRC · 0 LVS · 9-CORNER 50 MHz</Chip>
        </Appear>
      </Appear>

      {/* Phase 2: Real A100 20B side-by-side Fibonacci proof */}
      <Appear at={c2 - 2} len={10} style={{ position: "absolute", inset: 0 }}>
        <div style={abs(130, 74)}>
          <Win title="emu/gpt_oss_20b_full_asic_report.json · NVIDIA A100-SXM4-40GB" w={1660} h={640} glow={C.green}>
            <div style={{ padding: 34 }}>
              <div style={{ display: "flex", gap: 24, marginBottom: 28 }}>
                <Panel glow={C.cyan} style={{ flex: 1, padding: "20px 26px" }}>
                  <Label size={20} color={C.muted} mono>201,088-VOCAB COSINE SIM</Label>
                  <Title size={60} color={C.cyan} style={{ marginTop: 6 }}>
                    <Counter from={0.99} to={0.999994} at={c2 + 4} len={26} fmt={(n) => n.toFixed(6)} />
                  </Title>
                </Panel>
                <Panel glow={C.green} style={{ flex: 1, padding: "20px 26px" }}>
                  <Label size={20} color={C.muted} mono>MOE ROUTER OVERLAP (24L)</Label>
                  <Title size={60} color={C.green} style={{ marginTop: 6 }}>96 / 96 (100%)</Title>
                </Panel>
                <Panel glow={C.yellow} style={{ flex: 1, padding: "20px 26px" }}>
                  <Label size={20} color={C.muted} mono>FREE-RUNNING TOKENS</Label>
                  <Title size={60} color={C.yellow} style={{ marginTop: 6 }}>32 / 32 EXACT</Title>
                </Panel>
              </div>
              <Panel style={{ padding: "22px 28px", background: "#0A0D14" }}>
                <Label size={20} color={C.muted} mono>PROMPT: "The Fibonacci sequence starts with 0, 1, 1, 2, 3, 5, 8, 13, 21, 34,"</Label>
                <div style={{ marginTop: 18, display: "flex", flexDirection: "column", gap: 14 }}>
                  <div style={{ fontFamily: MONO, fontSize: 27, color: C.text }}>
                    <span style={{ color: C.blue, fontWeight: 700 }}>A100 REF  ▶</span>{fib.slice(0, chars)}
                  </div>
                  <div style={{ fontFamily: MONO, fontSize: 27, color: C.green }}>
                    <span style={{ color: C.cyan, fontWeight: 700 }}>OUR ASIC  ▶</span>{fib.slice(0, chars)}
                  </div>
                </div>
              </Panel>
            </div>
          </Win>
        </div>
        <Appear at={c2 + 30} spring style={abs(1340, 595)}>
          <MemeBadge emoji="mindblown" text="BIT-EXACT SILICON" sub="0.000395 nats KL" color={C.cyan} rot={2.5} />
        </Appear>
      </Appear>

      <ScreenFlash at={c1} color={C.cyan} maxOpacity={0.28} len={8} />
      <ScreenFlash at={c2} color={C.green} maxOpacity={0.24} len={8} />
    </AbsoluteFill>
  );
};

// 2. ZERO DOLLAR CONTRAST: $10M+ vs $0.00 + Windows C: drive red bar
export const ZeroDollar: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  return (
    <AbsoluteFill>
      <div style={{ ...abs(110, 96), display: "flex", gap: 44, width: 1700 }}>
        {/* Left: Normal ASIC */}
        <Appear at={4} len={12} scale={0.94} style={{ flex: 1 }}>
          <Panel glow={C.red} style={{ padding: 40, height: 610, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <div>
              <Chip color={C.red} size={22}>INDUSTRY STANDARD</Chip>
              <Title size={96} color={C.red} style={{ marginTop: 22 }}>$10,000,000+</Title>
              <Label size={30} color={C.text} style={{ marginTop: 18 }}>Commercial EDA (Synopsys / Cadence)</Label>
              <Label size={28} color={C.muted} style={{ marginTop: 10 }}>50+ RTL, Verification & Physical Engineers</Label>
              <Label size={28} color={C.muted} style={{ marginTop: 10 }}>12–24 Months & Paid Cloud Clusters</Label>
            </div>
            <div style={{ display: "flex", gap: 18, alignItems: "center" }}>
              <Emoji name="moneywings" size={64} />
              <Label size={26} color={C.red} mono>BUDGET REQUIRED: VENTURE CAPITAL</Label>
            </div>
          </Panel>
        </Appear>

        {/* Right: Us */}
        <Appear at={c1} len={12} scale={0.94} style={{ flex: 1 }}>
          <Panel glow={C.green} style={{ padding: 40, height: 610, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <div>
              <Chip color={C.green} solid size={22}>NEONSILICON</Chip>
              <Title size={112} color={C.green} style={{ marginTop: 18 }}>$0.00</Title>
              <Label size={30} color={C.text} style={{ marginTop: 14 }}>100% Free Open-Source Tools in WSL</Label>
              {/* Windows C: drive red bar gag */}
              <Panel style={{ marginTop: 28, padding: "20px 24px", background: "#0B0E16", border: `2px solid ${C.red}88` }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <Label size={24} color={C.text} mono weight={700}>Local Disk (C:)</Label>
                  <Label size={22} color={C.red} mono weight={700}>0.89 GB free of 476 GB</Label>
                </div>
                <div style={{ marginTop: 12, height: 22, borderRadius: 8, background: "#1E2433", overflow: "hidden" }}>
                  <div style={{ width: "99.4%", height: "100%", background: `linear-gradient(90deg, ${C.red}, #FF2E43)` }} />
                </div>
              </Panel>
            </div>
            <Appear at={c1 + 22} spring style={{ alignSelf: "flex-end" }}>
              <MemeBadge emoji="skull" text="0.89 GB FREE" sub="WSL disk crying for help" color={C.red} rot={-3} />
            </Appear>
          </Panel>
        </Appear>
      </div>
      <ScreenFlash at={c1} color="#FFFFFF" maxOpacity={0.2} len={6} />
    </AbsoluteFill>
  );
};

// 3. WHAT IS AN ASIC? 4-card analogy morph + wafer paperweight
export const WhatIsAsic: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  const c3 = c(3);
  const cards = [
    { name: "CPU", analogy: "Swiss Army Knife", desc: "Runs anything, one step at a time", power: 95, col: C.muted, at: c1 },
    { name: "GPU", analogy: "1,000 Line Cooks", desc: "Fast in parallel, still reading recipes", power: 70, col: C.blue, at: c1 + 16 },
    { name: "FPGA", analogy: "Lego Kitchen", desc: "Reprogrammable wiring in seconds", power: 40, col: C.purple, at: c1 + 32 },
    { name: "ASIC", analogy: "Welded Donut Factory", desc: "Fixed silicon · 10–100× less energy", power: 8, col: C.green, at: c2 },
  ];

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 62), width: 1920, textAlign: "center" }}>
        <Title size={58}>Application-Specific Integrated Circuit (<span style={{ color: C.cyan }}>ASIC</span>)</Title>
      </Appear>

      <div style={{ ...abs(90, 165), display: "flex", gap: 26, width: 1740 }}>
        {cards.map((k) => (
          <Appear key={k.name} at={k.at} len={12} scale={0.93} style={{ flex: 1 }}>
            <Panel glow={k.name === "ASIC" ? C.green : undefined} style={{ padding: 28, height: 430, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div>
                <Chip color={k.col} solid={k.name === "ASIC"} size={24}>{k.name}</Chip>
                <Title size={36} color={C.text} style={{ marginTop: 20 }}>{k.analogy}</Title>
                <Label size={23} color={C.muted} style={{ marginTop: 12 }}>{k.desc}</Label>
              </div>
              <div>
                <Label size={18} color={C.muted} mono>ENERGY PER OP</Label>
                <div style={{ marginTop: 8, height: 18, borderRadius: 9, background: "#1A1F2E", overflow: "hidden" }}>
                  <div style={{ width: `${k.power}%`, height: "100%", background: k.name === "ASIC" ? C.green : k.col, borderRadius: 9 }} />
                </div>
              </div>
            </Panel>
          </Appear>
        ))}
      </div>

      {/* Bottom callout: The Catch */}
      <Appear at={c3} len={12} style={{ ...abs(180, 635), width: 1560, display: "flex", gap: 30, alignItems: "center" }}>
        <Panel style={{ flex: 1, padding: "20px 28px", display: "flex", alignItems: "center", gap: 20 }}>
          <Chip color={C.blue} size={22}>SOFTWARE BUG</Chip>
          <Label size={26} color={C.text}>Hit <span style={{ fontFamily: MONO, color: C.green }}>Ctrl+S</span> → 2-second recompile</Label>
        </Panel>
        <Panel glow={C.red} style={{ flex: 1.2, padding: "20px 28px", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <div>
            <Chip color={C.red} size={22}>SILICON BUG</Chip>
            <Label size={26} color={C.text} style={{ marginTop: 8 }}>Million-dollar shiny paperweight</Label>
          </div>
          <MemeBadge emoji="melting" text="NO CTRL+Z" color={C.red} rot={3} emojiSize={52} />
        </Panel>
      </Appear>
      <ScreenFlash at={c2} color={C.green} maxOpacity={0.22} len={7} />
    </AbsoluteFill>
  );
};

// 4. GPT-OSS-20B INTRO
export const GptOssIntro: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  return (
    <AbsoluteFill>
      <Appear at={4} style={abs(200, 74)}>
        <Win title="huggingface.co/openai/gpt-oss-20b · Apache 2.0" w={1520} h={340} glow={C.cyan}>
          <div style={{ padding: "30px 38px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <Title size={64} color={C.text}>openai/<span style={{ color: C.cyan }}>gpt-oss-20b</span></Title>
              <Label size={26} color={C.muted} style={{ marginTop: 12 }}>24 Layers · 128k Context · Grouped-Query Attention + Sinks</Label>
            </div>
            <div style={{ display: "flex", gap: 22 }}>
              <Panel style={{ padding: "18px 26px", textAlign: "center" }}>
                <Label size={19} color={C.muted} mono>TOTAL PARAMS</Label>
                <Title size={52} color={C.purple}>20.9B</Title>
              </Panel>
              <Panel glow={C.green} style={{ padding: "18px 26px", textAlign: "center" }}>
                <Label size={19} color={C.muted} mono>ACTIVE / TOKEN</Label>
                <Title size={52} color={C.green}>3.6B</Title>
              </Panel>
            </div>
          </div>
        </Win>
      </Appear>

      <div style={{ ...abs(200, 465), display: "flex", gap: 40, width: 1520 }}>
        <Appear at={c1} len={12} scale={0.94} style={{ flex: 1 }}>
          <Panel glow={C.cyan} style={{ padding: 34 }}>
            <Chip color={C.cyan} size={22}>TRICK #1</Chip>
            <Title size={46} style={{ marginTop: 14 }}>Mixture of Experts</Title>
            <Label size={26} color={C.muted} style={{ marginTop: 10 }}>32 specialists per layer — only 4 wake up per word</Label>
          </Panel>
        </Appear>
        <Appear at={c1 + 18} len={12} scale={0.94} style={{ flex: 1 }}>
          <Panel glow={C.yellow} style={{ padding: 34 }}>
            <Chip color={C.yellow} size={22}>TRICK #2</Chip>
            <Title size={46} style={{ marginTop: 14 }}>Native MXFP4 Weights</Title>
            <Label size={26} color={C.muted} style={{ marginTop: 10 }}>4 bits per weight + 1 shared scale per 32 weights</Label>
          </Panel>
        </Appear>
      </div>
    </AbsoluteFill>
  );
};

// 5. MOE HOSPITAL: 32 specialist rooms, 4 light up (real Layer 0: 1, 23, 28, 22)
export const MoeHospital: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const active = new Set([1, 23, 28, 22]);

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 56), width: 1920, textAlign: "center" }}>
        <Title size={56}>The <span style={{ color: C.cyan }}>32-Specialist</span> Hospital (MoE Layer 0)</Title>
      </Appear>

      {/* Router Receptionist */}
      <Appear at={c1 - 6} spring style={abs(110, 290)}>
        <Panel glow={C.cyan} style={{ width: 320, padding: 28, textAlign: "center" }}>
          <Chip color={C.cyan} solid size={20}>RECEPTIONIST</Chip>
          <Title size={40} style={{ marginTop: 14 }}>MoE Router</Title>
          <Label size={22} color={C.muted} style={{ marginTop: 10 }}>Scores 32 doctors</Label>
          <Label size={24} color={C.green} mono weight={700} style={{ marginTop: 10 }}>WAKES TOP-4</Label>
        </Panel>
      </Appear>

      {/* 4x8 Hospital Rooms Grid */}
      <div style={{ ...abs(490, 155), display: "grid", gridTemplateColumns: "repeat(8, 1fr)", gap: 16, width: 1320 }}>
        {Array.from({ length: 32 }).map((_, i) => {
          const isHot = active.has(i);
          const lit = isHot && f >= c1 + 10;
          const p = lit ? pop(f, c1 + 10 + (i % 4) * 5, 14) : 1;
          return (
            <div
              key={i}
              style={{
                height: 126,
                borderRadius: 18,
                background: lit ? "rgba(0,229,255,0.18)" : "rgba(20,24,36,0.85)",
                border: `2px solid ${lit ? C.cyan : C.line}`,
                boxShadow: lit ? `0 0 28px ${C.cyan}55` : "none",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                transform: `scale(${lit ? p : 1})`,
                opacity: f >= c1 + 12 && !isHot ? 0.42 : 1,
              }}
            >
              <Label size={20} mono color={lit ? C.cyan : C.dim} weight={700}>EXP #{i}</Label>
              <div style={{ fontSize: 28, marginTop: 6 }}>{lit ? "⚡" : "💤"}</div>
              <Label size={15} mono color={lit ? C.green : C.dim}>{lit ? "AWAKE" : "ASLEEP"}</Label>
            </div>
          );
        })}
      </div>

      <Appear at={c1 + 32} spring style={abs(110, 560)}>
        <MemeBadge emoji="fire" text="4 OF 32 AWAKE" sub="Real Layer 0: [1, 23, 28, 22]" color={C.green} rot={-2} />
      </Appear>
    </AbsoluteFill>
  );
};

// 6. MXFP4 PALETTE: 16 swatches + shared E8M0 brightness dial
export const Mxfp4Palette: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const vals = ["-6", "-4", "-3", "-2", "-1.5", "-1", "-0.5", "0", "+0", "+0.5", "+1", "+1.5", "+2", "+3", "+4", "+6"];
  const dialAngle = interpolate(f, [c1 + 8, c1 + 52], [-40, 55], clamp);

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 62), width: 1920, textAlign: "center" }}>
        <Title size={58}>MXFP4: <span style={{ color: C.yellow }}>16 Colors</span> + 1 Shared <span style={{ color: C.cyan }}>Brightness Dial</span></Title>
      </Appear>

      {/* 16 E2M1 swatches */}
      <Appear at={10} style={{ ...abs(110, 175), width: 1700 }}>
        <Label size={22} color={C.muted} mono style={{ marginBottom: 14 }}>E2M1 (4-BIT WEIGHT) — ALL 16 POSSIBLE NUMBERS IN THE UNIVERSE:</Label>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(8, 1fr)", gap: 14 }}>
          {vals.map((v, i) => {
            const neg = i < 8;
            const col = neg ? C.purple : C.cyan;
            return (
              <Panel key={i} style={{ padding: "18px 12px", textAlign: "center", borderColor: `${col}66` }}>
                <Label size={16} mono color={C.dim}>0b{i.toString(2).padStart(4, "0")}</Label>
                <Title size={38} color={col} style={{ marginTop: 4 }}>{v}</Title>
              </Panel>
            );
          })}
        </div>
      </Appear>

      {/* Shared E8M0 Brightness Dial */}
      <Appear at={c1} len={14} style={{ ...abs(110, 480), width: 1700, display: "flex", gap: 36, alignItems: "center" }}>
        <Panel glow={C.yellow} style={{ padding: "26px 36px", display: "flex", alignItems: "center", gap: 28, flex: 1 }}>
          <svg width={130} height={130} viewBox="0 0 130 130">
            <circle cx={65} cy={65} r={56} fill="#0D111A" stroke={C.yellow} strokeWidth={5} />
            <g transform={`rotate(${dialAngle} 65 65)`}>
              <line x1={65} y1={65} x2={65} y2={20} stroke={C.cyan} strokeWidth={7} strokeLinecap="round" />
              <circle cx={65} cy={65} r={10} fill={C.yellow} />
            </g>
          </svg>
          <div>
            <Chip color={C.yellow} size={22}>E8M0 SHARED SCALE (2^k)</Chip>
            <Title size={42} style={{ marginTop: 10 }}>1 Brightness Dial per 32 Weights</Title>
            <Label size={24} color={C.muted} style={{ marginTop: 6 }}>Shifts the whole 32-tile block up or down in pure powers of 2</Label>
          </div>
        </Panel>
        <Appear at={c1 + 24} spring>
          <MemeBadge emoji="lightbulb" text="16 COLORS + 1 DIAL" sub="Only 4.25 bits / weight!" color={C.yellow} rot={2.5} />
        </Appear>
      </Appear>
    </AbsoluteFill>
  );
};

// 7. $0 OPEN-SOURCE STACK
export const ZeroDollarStack: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  const tools = [
    { name: "Verilator", role: "Fast RTL Sim", col: C.cyan },
    { name: "cocotb", role: "Python Testbench", col: C.blue },
    { name: "SymbiYosys", role: "Formal Proofs", col: C.purple },
    { name: "Yosys + ABC", role: "Logic Synthesis", col: C.yellow },
    { name: "LibreLane", role: "OpenROAD P&R", col: C.green },
    { name: "Magic / KLayout", role: "SKY130 GDS", col: C.orange },
  ];
  return (
    <AbsoluteFill>
      <Appear at={4} style={{ ...abs(140, 78), width: 1640, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <Chip color={C.green} solid size={24}>PROJECT RULES</Chip>
          <Title size={64} style={{ marginTop: 14 }}>$0 · From Scratch · Bit-Exact</Title>
        </div>
        <Panel glow={C.red} style={{ padding: "18px 28px" }}>
          <Label size={26} color={C.red} mono weight={700} style={{ textDecoration: "line-through" }}>Synopsys · Cadence · Paid EDA</Label>
        </Panel>
      </Appear>

      <div style={{ ...abs(100, 310), display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 28, width: 1720 }}>
        {tools.map((t, i) => (
          <Appear key={t.name} at={c1 + i * 6} len={12} scale={0.92}>
            <Panel glow={t.col} style={{ padding: "28px 32px" }}>
              <Label size={20} mono color={t.col} weight={700}>STEP 0{i + 1} · FREE OSS</Label>
              <Title size={42} style={{ marginTop: 8 }}>{t.name}</Title>
              <Label size={24} color={C.muted} style={{ marginTop: 6 }}>{t.role}</Label>
            </Panel>
          </Appear>
        ))}
      </div>
    </AbsoluteFill>
  );
};

// 8. MEMORY HIGHWAY: ~2 GB/token traffic jam
export const MemoryHighway: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const shift = (f * 3.5) % 280;

  return (
    <AbsoluteFill>
      <Appear at={4} style={{ ...abs(0, 68), width: 1920, textAlign: "center" }}>
        <Title size={60}>LLM Decode Is <span style={{ color: C.red }}>Memory-Bandwidth Bound</span></Title>
      </Appear>

      <div style={{ ...abs(110, 195), width: 1700, display: "flex", gap: 36, alignItems: "center" }}>
        {/* Highway traffic jam */}
        <Panel glow={C.red} style={{ flex: 1.5, padding: 34, height: 470, overflow: "hidden", position: "relative" }}>
          <Chip color={C.red} size={22}>RAM HIGHWAY · BOTTLENECK</Chip>
          <Title size={48} color={C.yellow} style={{ marginTop: 14 }}>~2 GB Streamed / Token</Title>
          <Label size={24} color={C.muted} style={{ marginTop: 6 }}>3.6B active MXFP4 weights hauled for just ONE output word</Label>
          <div style={{ marginTop: 44, height: 150, borderRadius: 18, background: "#0B0E17", border: `2px dashed ${C.dim}`, position: "relative", overflow: "hidden", display: "flex", alignItems: "center" }}>
            {Array.from({ length: 7 }).map((_, i) => (
              <div
                key={i}
                style={{
                  position: "absolute",
                  left: i * 280 - shift,
                  width: 230,
                  height: 76,
                  borderRadius: 14,
                  background: `linear-gradient(90deg, ${C.red}44, ${C.orange}44)`,
                  border: `2px solid ${C.red}`,
                  display: "grid",
                  placeItems: "center",
                  fontFamily: MONO,
                  fontWeight: 700,
                  fontSize: 20,
                  color: C.text,
                }}
              >
                MXFP4 WEIGHTS
              </div>
            ))}
          </div>
        </Panel>

        {/* Idle compute box */}
        <Appear at={c1} style={{ flex: 0.9 }}>
          <Panel style={{ padding: 34, height: 470, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <div>
              <Chip color={C.muted} size={22}>GPU ALU CORES</Chip>
              <Title size={82} color={C.muted} style={{ marginTop: 22 }}>10%</Title>
              <Label size={26} color={C.muted}>Sitting idle waiting for weights to arrive</Label>
            </div>
            <Appear at={c1 + 20} spring>
              <MemeBadge emoji="yawn" text="WAITING ON RAM" sub="Compute is practically free" color={C.muted} rot={2} />
            </Appear>
          </Panel>
        </Appear>
      </div>
    </AbsoluteFill>
  );
};

// 9. ZERO MULTIPLIER HACK: Abacus bit-shift + real mxdot_lane.sv
export const ZeroMultiplier: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(110, 62), width: 1700, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <Title size={58}>The <span style={{ color: C.cyan }}>Zero-Multiplier</span> Abacus Trick</Title>
        <Appear at={16} spring>
          <MemeBadge emoji="mindblown" text="ZERO MULTIPLIERS" sub="Just shifts & adds!" color={C.cyan} rot={2.5} />
        </Appear>
      </Appear>

      <div style={{ ...abs(110, 210), width: 1700, display: "flex", gap: 36 }}>
        {/* Real RTL code window */}
        <Appear at={c1 - 6} style={{ flex: 1.1 }}>
          <Win title="neon_mxdot/rtl/mxdot_lane.sv" w={920} h={520} glow={C.cyan}>
            <pre style={{ margin: 0, padding: 30, fontFamily: MONO, fontSize: 23, lineHeight: 1.55, color: C.text }}>
{`// E2M1 weight (4 bits) × INT8 activation (x)
// NO HARDWARE MULTIPLIER NEEDED!
wire signed [10:0] x1 = x;
wire signed [10:0] x3 = x + (x <<< 1);   // 3x = x + 2x

always_comb begin
  base = mantissa ? x3 : x1;             // pick x or 3x
  mag  = base <<< shift_amt;             // slide left 0..3
  prod = sign ? -mag : mag;              // flip sign
end`}
            </pre>
          </Win>
        </Appear>

        {/* Visual abacus breakdown */}
        <Appear at={c1 + 10} style={{ flex: 0.9, display: "flex", flexDirection: "column", gap: 22 }}>
          <Panel style={{ padding: 26, borderColor: `${C.red}66` }}>
            <Label size={22} color={C.red} mono weight={700} style={{ textDecoration: "line-through" }}>8×8 HARDWARE MULTIPLIER: HUGE & HOT</Label>
          </Panel>
          <Panel glow={C.green} style={{ padding: 28 }}>
            <Chip color={C.green} size={20}>SHIFT-ADD ABACUS</Chip>
            <div style={{ marginTop: 16, display: "flex", flexDirection: "column", gap: 10, fontFamily: MONO, fontSize: 24, color: C.text }}>
              <div>× 1.0  →  <span style={{ color: C.cyan }}>x</span></div>
              <div>× 1.5  →  <span style={{ color: C.cyan }}>(x + 2x) &gt;&gt; 1</span></div>
              <div>× 3.0  →  <span style={{ color: C.cyan }}>x + (x &lt;&lt; 1)</span></div>
              <div>× 6.0  →  <span style={{ color: C.cyan }}>(x + 2x) &lt;&lt; 1</span></div>
            </div>
          </Panel>
          <Appear at={c2} spring>
            <Panel glow={C.yellow} style={{ padding: "20px 28px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <Label size={24} color={C.text} weight={700}>mxdot_lane area share:</Label>
              <Title size={48} color={C.yellow}>2.7%</Title>
            </Panel>
          </Appear>
        </Appear>
      </div>
      <ScreenFlash at={16} color={C.cyan} maxOpacity={0.24} len={7} />
    </AbsoluteFill>
  );
};

// 10. BRICK #1: e2m1_mul vs human hair
export const BrickOne: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  return (
    <AbsoluteFill>
      <Appear at={4} style={{ ...abs(0, 66), width: 1920, textAlign: "center" }}>
        <Title size={60}>Brick #1: <span style={{ color: C.cyan }}>e2m1_mul</span> — Thinner Than a Human Hair</Title>
      </Appear>

      <div style={{ ...abs(140, 195), width: 1640, display: "flex", gap: 40, alignItems: "center" }}>
        <Appear at={6} style={{ flex: 1 }}>
          <Panel glow={C.cyan} style={{ padding: 36, height: 470, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <div>
              <Chip color={C.cyan} size={22}>VERIFICATION GATE</Chip>
              <Title size={76} color={C.green} style={{ marginTop: 18 }}>4,096 / 4,096</Title>
              <Label size={28} color={C.text} style={{ marginTop: 10 }}>Every possible input tested bit-exact</Label>
              <Label size={24} color={C.muted} style={{ marginTop: 10 }}>SymbiYosys formally proven · 126 MHz ECP5 FPGA</Label>
            </div>
            <div style={{ display: "flex", gap: 16 }}>
              <Chip color={C.green} size={20}>0 DRC</Chip>
              <Chip color={C.green} size={20}>0 LVS</Chip>
              <Chip color={C.green} size={20}>0 ANTENNA</Chip>
            </div>
          </Panel>
        </Appear>

        <Appear at={c1} style={{ flex: 1 }}>
          <Panel glow={C.yellow} style={{ padding: 36, height: 470, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <Chip color={C.yellow} size={22}>PHYSICAL SCALE (SKY130)</Chip>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-around", margin: "16px 0" }}>
              <div style={{ textAlign: "center" }}>
                <div style={{ width: 150, height: 150, borderRadius: 75, background: "linear-gradient(135deg, #6B4F3B, #2E1F16)", border: `3px solid ${C.yellow}`, margin: "0 auto" }} />
                <Label size={22} color={C.yellow} mono style={{ marginTop: 14 }}>Human Hair (~75 µm)</Label>
              </div>
              <div style={{ textAlign: "center" }}>
                <div style={{ width: 144, height: 166, borderRadius: 12, background: `linear-gradient(135deg, ${C.cyan}44, ${C.purple}44)`, border: `3px solid ${C.cyan}`, boxShadow: `0 0 36px ${C.cyan}66`, display: "grid", placeItems: "center", margin: "0 auto" }}>
                  <Label size={22} mono color={C.text} weight={700}>72×83 µm</Label>
                </div>
                <Label size={22} color={C.cyan} mono style={{ marginTop: 14 }}>e2m1_mul (3,633 µm²)</Label>
              </div>
            </div>
            <Appear at={c1 + 22} spring style={{ alignSelf: "flex-end" }}>
              <MemeBadge emoji="rocket" text="BRICK #1: REAL GDS" color={C.yellow} rot={-2} emojiSize={54} />
            </Appear>
          </Panel>
        </Appear>
      </div>
    </AbsoluteFill>
  );
};

// 11. RTL VS SOFTWARE: Golden Model Answer Key + Metronome Clock
export const RtlVsSoftware: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const swLine = Math.floor(f / 14) % 4;
  const clkPulse = Math.exp(-((f % 15) * 0.45));

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 60), width: 1920, textAlign: "center" }}>
        <Title size={58}>Software Runs <span style={{ color: C.muted }}>Line by Line</span>. Hardware Runs <span style={{ color: C.cyan }}>All At Once</span>.</Title>
      </Appear>

      <div style={{ ...abs(110, 175), width: 1700, display: "flex", gap: 36 }}>
        {/* Left: Python Golden Model */}
        <Appear at={4} style={{ flex: 1 }}>
          <Win title="model/mxdot_model.py (GOLDEN ANSWER KEY)" w={830} h={530} glow={C.yellow}>
            <div style={{ padding: 30, fontFamily: MONO, fontSize: 24, display: "flex", flexDirection: "column", gap: 18 }}>
              {[
                "1. dot = sum(e2m1(w[i]) * x[i])",
                "2. scale = dw_exp + xs_exp",
                "3. acc = exact_fma_int(dot, scale, acc)",
                "4. return pack_fp32_rne(acc)",
              ].map((line, i) => (
                <div
                  key={i}
                  style={{
                    padding: "14px 20px",
                    borderRadius: 12,
                    background: swLine === i ? "rgba(251,191,36,0.18)" : "transparent",
                    border: `2px solid ${swLine === i ? C.yellow : "transparent"}`,
                    color: swLine === i ? C.yellow : C.muted,
                  }}
                >
                  {swLine === i ? "▶ " : "  "}{line}
                </div>
              ))}
              <Label size={22} color={C.muted} style={{ marginTop: 10 }}>Pure Python integers (zero floats) = exact bit-for-bit truth</Label>
            </div>
          </Win>
        </Appear>

        {/* Right: SystemVerilog Parallel Hardware */}
        <Appear at={c1 - 4} style={{ flex: 1 }}>
          <Win title="neon_mxdot/rtl/ (SYSTEMVERILOG · 50 MHz CLOCK)" w={830} h={530} glow={C.cyan}>
            <div style={{ padding: 30, display: "flex", flexDirection: "column", gap: 18 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <Chip color={C.cyan} size={22}>METRONOME: 50 MHz (20 ns)</Chip>
                <div style={{ width: 26, height: 26, borderRadius: 13, background: C.cyan, boxShadow: `0 0 ${14 + 28 * clkPulse}px ${C.cyan}`, opacity: 0.4 + 0.6 * clkPulse }} />
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18, marginTop: 10 }}>
                {["32B Rotating Buffer", "2× Shift-Add Lanes", "14-Stage FP32 FMA", "4× Row Accumulators"].map((blk) => (
                  <div
                    key={blk}
                    style={{
                      padding: "26px 20px",
                      borderRadius: 16,
                      background: `rgba(0,229,255,${(0.10 + 0.16 * clkPulse).toFixed(2)})`,
                      border: `2px solid ${C.cyan}`,
                      textAlign: "center",
                      fontFamily: TIGHT,
                      fontWeight: 800,
                      fontSize: 28,
                      color: C.text,
                    }}
                  >
                    ⚡ {blk}
                  </div>
                ))}
              </div>
              <Appear at={c1 + 22} spring style={{ alignSelf: "flex-end", marginTop: 6 }}>
                <MemeBadge emoji="eyes" text="EVERYTHING AT ONCE" color={C.cyan} rot={-2} emojiSize={52} />
              </Appear>
            </div>
          </Win>
        </Appear>
      </div>
    </AbsoluteFill>
  );
};
