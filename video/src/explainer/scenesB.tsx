// NeonSilicon Explainer — Scenes 12–22 (Acts 4–8)
import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame } from "remotion";
import {
  abs, Appear, C, Chip, clamp, Label, MemeBadge, MONO,
  Panel, prog, ScreenFlash, Shot, Title, useCue, Win,
} from "./kit";

// 12. FORMAL VERIFICATION: 1,000 roads vs infinite mathematical proof + ABC dsec
export const FormalProof: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 62), width: 1920, textAlign: "center" }}>
        <Title size={58}>Simulation Tests <span style={{ color: C.blue }}>1,000 Roads</span>. Formal Proves <span style={{ color: C.green }}>Every Road Forever</span>.</Title>
      </Appear>

      <div style={{ ...abs(110, 185), width: 1700, display: "flex", gap: 38 }}>
        <Appear at={4} style={{ flex: 1 }}>
          <Panel glow={C.blue} style={{ padding: 36, height: 510, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <div>
              <Chip color={C.blue} size={22}>COCOTB + VERILATOR</Chip>
              <Title size={52} style={{ marginTop: 18 }}>Test-Driving 1,000 Roads</Title>
              <Label size={25} color={C.muted} style={{ marginTop: 12 }}>Random streams, backpressure, stalls, hazards & real 20B weights</Label>
            </div>
            <Panel style={{ padding: "18px 22px", background: "#090D15" }}>
              <Label size={22} mono color={C.green}>✓ 6 / 6 test suites PASSED (0 mismatches)</Label>
            </Panel>
          </Panel>
        </Appear>

        <Appear at={c1} style={{ flex: 1 }}>
          <Panel glow={C.green} style={{ padding: 36, height: 510, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <div>
              <Chip color={C.green} solid size={22}>SYMBIYOSYS + ABC DSEC</Chip>
              <Title size={52} color={C.green} style={{ marginTop: 18 }}>∞ Mathematical Proof</Title>
              <Label size={25} color={C.text} style={{ marginTop: 12 }}>Proves k-induction invariants & sequential RTL == Netlist equivalence</Label>
            </div>
            <Panel glow={C.green} style={{ padding: "18px 22px", background: "#07140F" }}>
              <Label size={22} mono color={C.green} weight={700}>abc&gt; dsec -F 6</Label>
              <Label size={24} mono color={C.text} weight={700} style={{ marginTop: 6 }}>Networks are equivalent. Time = 20.3s</Label>
            </Panel>
          </Panel>
        </Appear>
      </div>
      <ScreenFlash at={c1} color={C.green} maxOpacity={0.2} len={7} />
    </AbsoluteFill>
  );
};

// 13. PLACE & ROUTE: Zero-to-ASIC 4-Stage OpenROAD Morph -> Real GDS
export const PlaceAndRoute: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  const stages = [
    { n: "01", title: "Synthesis", sub: "12,075 Lego stdcells", col: C.yellow, at: 6 },
    { n: "02", title: "Global Placement", sub: "Spring-pulled nebula", col: C.cyan, at: c1 },
    { n: "03", title: "Legalization", sub: "Snap to parking rows", col: C.blue, at: c1 + 16 },
    { n: "04", title: "Global Routing", sub: "Highway heatmap", col: C.orange, at: c1 + 32 },
    { n: "05", title: "Detailed Routing", sub: "5 copper layers → GDS", col: C.green, at: c1 + 48 },
  ];
  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 56), width: 1920, textAlign: "center" }}>
        <Title size={56}>From Code to <span style={{ color: C.cyan }}>Physical Silicon</span> (LibreLane / OpenROAD)</Title>
      </Appear>

      {/* 5-stage horizontal strip */}
      <div style={{ ...abs(90, 150), width: 1740, display: "flex", gap: 18 }}>
        {stages.map((st) => (
          <Appear key={st.n} at={st.at} len={10} scale={0.92} style={{ flex: 1 }}>
            <Panel glow={st.col} style={{ padding: "20px 18px", textAlign: "center" }}>
              <Chip color={st.col} size={18}>{st.n}</Chip>
              <Title size={28} style={{ marginTop: 10 }}>{st.title}</Title>
              <Label size={19} color={C.muted} style={{ marginTop: 6 }}>{st.sub}</Label>
            </Panel>
          </Appear>
        ))}
      </div>

      {/* Real GDS result below */}
      <Appear at={c1 + 22} len={14} style={abs(230, 355)}>
        <Win title="FINAL SKY130 GDS · tt_um_neon_mxdot (5 Metal Layers · 130nm CMOS)" w={1460} h={420} glow={C.cyan}>
          <Shot src="artifacts/tt_um_neon_mxdot_layout.png" w={1460} h={372} zoomFrom={1.08} zoomTo={1.0} fit="contain" bg="#07090F" />
        </Win>
      </Appear>
    </AbsoluteFill>
  );
};

// 14. EASY RIGHT? -> GRT-0116 Copper Traffic Jam -> 4x2 Tile Fix
export const EasyRight: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  const expanded = prog(f, c2, 18);
  const boxW = Math.round(520 + expanded * 260);

  return (
    <AbsoluteFill>
      {/* Phase 0: Cheeky "Easy, right?" green button */}
      <Appear at={0} out={c1 - 2} style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", paddingBottom: 160 }}>
        <div style={{ textAlign: "center" }}>
          <div style={{ padding: "36px 84px", borderRadius: 32, background: `linear-gradient(180deg, #34D399, #10B981)`, boxShadow: `0 0 80px ${C.green}88`, display: "inline-block" }}>
            <Title size={64} color="#061610">▶ RUN LIBRELANE</Title>
          </div>
          <Appear at={18} spring style={{ marginTop: 34 }}>
            <MemeBadge emoji="grin" text="EASY, RIGHT?" sub="All tests & formal proofs are green!" color={C.green} rot={3} />
          </Appear>
        </div>
      </Appear>

      {/* Phase 1 & 2: GRT-0116 Failure -> 4x2 Fix */}
      <Appear at={c1} len={8} style={{ position: "absolute", inset: 0 }}>
        <div style={{ ...abs(120, 78), width: 1680, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <Panel glow={f < c2 ? C.red : C.green} style={{ padding: "20px 30px" }}>
            <Label size={26} mono color={f < c2 ? C.red : C.green} weight={700}>
              {f < c2 ? "✖ ERROR GRT-0116: ROUTING CONGESTION (met1/met2 76%)" : "✓ 4×2 TILE CLEAN: 0 DRC · 0 ANTENNA · 69.3% UTIL"}
            </Label>
          </Panel>
          <Appear at={c1 + 10} spring out={c2 - 2}>
            <MemeBadge emoji="angry" text="COPPER TRAFFIC JAM" sub="84.5% util choked!" color={C.red} rot={-3} />
          </Appear>
        </div>

        {/* Visual tile expanding from 3x2 to 4x2 */}
        <div style={{ ...abs(120, 230), width: 1680, display: "flex", alignItems: "center", justifyContent: "space-around" }}>
          <div
            style={{
              width: boxW,
              height: 410,
              borderRadius: 24,
              background: f < c2 ? "rgba(255,90,95,0.16)" : "rgba(52,211,153,0.14)",
              border: `4px solid ${f < c2 ? C.red : C.green}`,
              boxShadow: `0 0 60px ${f < c2 ? C.red : C.green}44`,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              gap: 14,
            }}
          >
            <Title size={54} color={f < c2 ? C.red : C.green}>{f < c2 ? "3×2 Tile (505×226 µm)" : "4×2 Tile (677×226 µm)"}</Title>
            <Label size={28} mono color={C.text}>Post-CTS Utilization: {f < c2 ? "84.5% (HOLD BUFFERS CHOKED)" : "69.3% (CLEAN ROUTING)"}</Label>
          </div>
        </div>
      </Appear>

      <ScreenFlash at={c1} color={C.red} maxOpacity={0.32} len={10} />
      <ScreenFlash at={c2} color={C.green} maxOpacity={0.22} len={8} />
    </AbsoluteFill>
  );
};

// 15. TIMING SAUNA: Relay Race + 9 PVT Corners (-0.469 ns fail -> 3-seg carry-select -> 9/9 green @ 4.10 mW!)
export const TimingSauna: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  const fixed = f >= c2;
  const batonX = fixed
    ? interpolate((f - c2) % 36, [0, 24], [110, 620], clamp)
    : interpolate(f % 40, [0, 36], [110, 710], clamp);

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 56), width: 1920, textAlign: "center" }}>
        <Title size={56}>Timing Closure: The <span style={{ color: fixed ? C.green : C.red }}>9-Corner Relay Race</span> (20 ns Clock)</Title>
      </Appear>

      {/* Top: Relay Race Baton Pass */}
      <Panel glow={fixed ? C.green : C.red} style={{ ...abs(120, 145), width: 1680, height: 180, padding: "22px 40px", position: "relative" }}>
        <div style={{ display: "flex", justifyContent: "space-between" }}>
          <Chip color={C.cyan} size={20}>FLOP A (LAUNCH)</Chip>
          <Chip color={fixed ? C.green : C.red} size={20}>{fixed ? "3-SEG CARRY-SELECT (15+15+14) · +0.236 ns SLACK" : "TWO-ADDER S_ADD · MISSED BY -0.469 ns!"}</Chip>
          <Chip color={C.cyan} size={20}>FLOP B (20 ns FINISH)</Chip>
        </div>
        <div style={{ marginTop: 32, height: 14, borderRadius: 7, background: "#1B2233", position: "relative" }}>
          <div style={{ position: "absolute", left: batonX * 2.1, top: -14, width: 42, height: 42, borderRadius: 21, background: fixed ? C.green : C.red, boxShadow: `0 0 28px ${fixed ? C.green : C.red}` }} />
        </div>
      </Panel>

      {/* Bottom: Icebox vs Sauna -> All 9 Corners Green */}
      <div style={{ ...abs(120, 360), width: 1680, display: "flex", gap: 32 }}>
        <Appear at={c1 - 4} style={{ flex: 1 }}>
          <Panel glow={C.cyan} style={{ padding: 28, height: 410 }}>
            <Chip color={C.cyan} size={20}>FAST CORNER (ICEBOX)</Chip>
            <Title size={42} color={C.cyan} style={{ marginTop: 12 }}>FF · −40°C · 1.95 V</Title>
            <Label size={24} color={C.muted} style={{ marginTop: 8 }}>Silicon on espresso — 208.0 MHz reg-to-reg</Label>
            <Label size={22} mono color={C.green} style={{ marginTop: 16 }}>✓ Hold Slack: +0.145 ns (0 vio)</Label>
          </Panel>
        </Appear>

        <Appear at={c1 + 8} style={{ flex: 1.25 }}>
          <Panel glow={fixed ? C.green : C.red} style={{ padding: 28, height: 410, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
            <div>
              <Chip color={fixed ? C.green : C.red} solid={fixed} size={20}>{fixed ? "ALL 9 CORNERS CLOSED!" : "WORST CORNER (BOILING SAUNA)"}</Chip>
              <Title size={42} color={fixed ? C.green : C.red} style={{ marginTop: 12 }}>max_ss_100C_1v60 (100°C · 1.60 V)</Title>
              <Label size={24} mono color={C.text} style={{ marginTop: 12 }}>
                {fixed ? "✓ Setup Slack: +0.236 ns (0 vio across ALL 9 corners)" : "✖ Setup WNS: -0.469 ns (MISSED 50 MHz)"}
              </Label>
              {fixed && <Label size={24} mono color={C.cyan} style={{ marginTop: 8 }}>✓ 131.6 MHz Typical · 4.10 mW Total Power · ABC dsec EQ</Label>}
            </div>
            <div style={{ alignSelf: "flex-end" }}>
              {fixed ? (
                <MemeBadge emoji="party" text="9/9 CORNERS CLOSED" sub="4.10 mW · 0 DRC/LVS" color={C.yellow} rot={-2} />
              ) : (
                <MemeBadge emoji="sweat" text="100°C SAUNA FAIL" sub="-0.469 ns setup vio" color={C.red} rot={2.5} />
              )}
            </div>
          </Panel>
        </Appear>
      </div>

      <ScreenFlash at={c1 + 14} color={C.red} maxOpacity={0.26} len={8} />
      <ScreenFlash at={c2} color={C.yellow} maxOpacity={0.30} len={9} />
    </AbsoluteFill>
  );
};

// 16. BIST: Mini QA Inspector locked inside chip
export const BistInspector: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 64), width: 1920, textAlign: "center" }}>
        <Title size={58}>Built-In Self-Test: A <span style={{ color: C.green }}>QA Inspector</span> Locked Inside Silicon</Title>
      </Appear>

      <Appear at={8} style={abs(160, 190)}>
        <Win title="neon_mxdot/rtl/mxdot_bist.sv · 7.0% Chip Area" w={1600} h={530} glow={C.green}>
          <div style={{ padding: 40, display: "flex", justifyContent: "space-between", alignItems: "center", gap: 36 }}>
            <Panel style={{ flex: 1, padding: 28, textAlign: "center" }}>
              <Chip color={C.cyan} size={20}>1. STIMULUS</Chip>
              <Title size={38} style={{ marginTop: 14 }}>16-bit LFSR</Title>
              <Label size={22} mono color={C.muted} style={{ marginTop: 8 }}>Seed 0xACE1 · 450 cycles</Label>
              <Label size={22} mono color={C.cyan} style={{ marginTop: 4 }}>Runs in 9 µs @ 50 MHz</Label>
            </Panel>
            <Title size={48} color={C.dim}>→</Title>
            <Panel style={{ flex: 1, padding: 28, textAlign: "center" }}>
              <Chip color={C.purple} size={20}>2. FULL CORE</Chip>
              <Title size={38} style={{ marginTop: 14 }}>All 16 E2M1</Title>
              <Label size={22} mono color={C.muted} style={{ marginTop: 8 }}>Hits add, sub, zero & round</Label>
            </Panel>
            <Title size={48} color={C.dim}>→</Title>
            <Appear at={c1} spring style={{ flex: 1.15 }}>
              <Panel glow={C.green} style={{ padding: 28, textAlign: "center" }}>
                <Chip color={C.green} solid size={20}>3. CRC-32 PASS</Chip>
                <Title size={44} color={C.green} style={{ marginTop: 14, fontFamily: MONO }}>0xC9DA5A58</Title>
                <Label size={22} mono color={C.text} style={{ marginTop: 8 }}>uio_out[5] bist_pass = 1 ✓</Label>
              </Panel>
            </Appear>
          </div>
        </Win>
      </Appear>
    </AbsoluteFill>
  );
};

// 17. RMSNORM & SWIGLU: Real GDS Layouts
export const NormAndSwiglu: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 52), width: 1920, textAlign: "center" }}>
        <Title size={54}>Hardening the Rest of <span style={{ color: C.purple }}>GPT-OSS-20B</span> to SKY130 GDS</Title>
      </Appear>

      <div style={{ ...abs(90, 142), width: 1740, display: "flex", gap: 36 }}>
        <Appear at={c1 - 4} style={{ flex: 1 }}>
          <Panel glow={C.green} style={{ padding: 22 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
              <Title size={36} color={C.green}>rmsnorm_lut (Auto-Leveler)</Title>
              <Chip color={C.green} size={18}>14,211 CELLS</Chip>
            </div>
            <Shot src="artifacts/rmsnorm_lut_layout.png" w={806} h={385} zoomFrom={1.06} zoomTo={1.0} fit="contain" bg="#07090F" style={{ borderRadius: 14 }} />
            <Label size={22} mono color={C.text} style={{ marginTop: 14 }}>256-entry LUT + 2 Newton steps · max_ulp = 2 (1e-35..1e35)</Label>
            <Label size={20} mono color={C.muted} style={{ marginTop: 4 }}>0 DRC · 0 LVS · Routed GLS bit-exact · 85.8 MHz TT</Label>
          </Panel>
        </Appear>

        <Appear at={c2 - 4} style={{ flex: 1 }}>
          <Panel glow={C.purple} style={{ padding: 22 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
              <Title size={36} color={C.purple}>swiglu_pwl64 (64-Seg Dots)</Title>
              <Chip color={C.purple} size={18}>13,431 CELLS</Chip>
            </div>
            <Shot src="artifacts/swiglu_pwl64_layout.png" w={806} h={385} zoomFrom={1.06} zoomTo={1.0} fit="contain" bg="#07090F" style={{ borderRadius: 14 }} />
            <Label size={22} mono color={C.text} style={{ marginTop: 14 }}>64-segment PWL sigmoid ROM · 1 elem/cycle · rel_rmse 6.19e-5</Label>
            <Label size={20} mono color={C.muted} style={{ marginTop: 4 }}>0 DRC · 0 LVS · 9-Corner 50 MHz closed · Routed GLS exact</Label>
          </Panel>
        </Appear>
      </div>
    </AbsoluteFill>
  );
};

// 18. ROUTER + ATTENTION TRIO: 2D RoPE Arrows, Online Softmax Overflow Cup, KV Ring
export const AttentionTrio: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  const rot = (f * 2.2) % 360;

  return (
    <AbsoluteFill>
      <div style={{ ...abs(90, 68), width: 1740, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 28 }}>
        {/* Router */}
        <Appear at={4} scale={0.94}>
          <Panel glow={C.yellow} style={{ padding: 28, height: 325 }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <Chip color={C.yellow} size={20}>router_top4 · 5,588 CELLS</Chip>
              <Chip color={C.green} size={18}>0 FP SUBTRACTORS</Chip>
            </div>
            <Title size={38} style={{ marginTop: 14 }}>MoE Top-4 Bit-Flip Trick</Title>
            <Label size={23} color={C.muted} style={{ marginTop: 8 }}>Order-preserving IEEE-754 bit transform sorts 32 experts with plain integer comparators · 1.74 mW · 9-corner 50 MHz</Label>
          </Panel>
        </Appear>

        {/* RoPE + YaRN */}
        <Appear at={c1 - 4} scale={0.94}>
          <Panel glow={C.cyan} style={{ padding: 28, height: 325, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div style={{ maxWidth: 540 }}>
              <Chip color={C.cyan} size={20}>rope_yarn · 40,085 CELLS</Chip>
              <Title size={38} style={{ marginTop: 14 }}>2D Spinning Arrows</Title>
              <Label size={23} color={C.muted} style={{ marginTop: 8 }}>Only the relative angle Δθ = (m−n)·θ matters across 128k context · 7-stage pipeline</Label>
            </div>
            <svg width={180} height={180} viewBox="0 0 180 180">
              <circle cx={90} cy={90} r={76} fill="#0A0E18" stroke={C.line2} strokeWidth={3} />
              <g transform={`rotate(${rot} 90 90)`}>
                <line x1={90} y1={90} x2={90} y2={22} stroke={C.cyan} strokeWidth={5} strokeLinecap="round" />
                <line x1={90} y1={90} x2={145} y2={58} stroke={C.purple} strokeWidth={5} strokeLinecap="round" />
              </g>
              <circle cx={90} cy={90} r={8} fill={C.text} />
            </svg>
          </Panel>
        </Appear>

        {/* Online Softmax + Overflow Cup Sink */}
        <Appear at={c1 + 16} scale={0.94}>
          <Panel glow={C.purple} style={{ padding: 28, height: 325 }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <Chip color={C.purple} size={20}>online_softmax_sink · 23,187 CELLS</Chip>
              <Chip color={C.cyan} size={18}>ATTN + MOE DUAL</Chip>
            </div>
            <Title size={38} style={{ marginTop: 14 }}>Live Rescale + Overflow Cup</Title>
            <Label size={23} color={C.muted} style={{ marginTop: 8 }}>Retroactively shrinks old sums by e^(m_old − m_new) in place, with learned sink_logit catching excess weight</Label>
          </Panel>
        </Appear>

        {/* KV Cache Ring */}
        <Appear at={c2} scale={0.94}>
          <Panel glow={C.green} style={{ padding: 28, height: 325 }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <Chip color={C.green} size={20}>kv_cache_ring · 18,053 CELLS</Chip>
              <Chip color={C.green} size={18}>9-CORNER 50 MHz</Chip>
            </div>
            <Title size={38} style={{ marginTop: 14 }}>24-Layer Lazy Susan Ring</Title>
            <Label size={23} color={C.muted} style={{ marginTop: 8 }}>Alternates 128-token sliding-window ring buffers with full-memory layers · Verified on 300-token routed GLS</Label>
          </Panel>
        </Appear>
      </div>
    </AbsoluteFill>
  );
};

// 19. SDRAM LIBRARIAN + FULL 24-LAYER SOC
export const SdramAndSoc: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const pulseIdx = Math.floor(f / 8) % 6;
  const pipe = ["SDRAM", "Weight DMA", "MXDOT", "RMSNorm/RoPE", "Attn/Router", "SwiGLU/Add"];

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 58), width: 1920, textAlign: "center" }}>
        <Title size={56}>The <span style={{ color: C.cyan }}>Warehouse Librarian</span> & Full <span style={{ color: C.green }}>24-Layer SoC</span></Title>
      </Appear>

      {/* SDRAM + DMA */}
      <Appear at={6} style={{ ...abs(110, 165), width: 1700, display: "flex", gap: 32 }}>
        <Panel glow={C.cyan} style={{ flex: 1.3, padding: 30 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <Chip color={C.cyan} size={20}>sdram_ctrl · 3,035 CELLS · GDS CLEAN</Chip>
            <Chip color={C.green} solid size={20}>0 PROTOCOL VIOLATIONS</Chip>
          </div>
          <Title size={38} style={{ marginTop: 14 }}>Strict Timing Rules Formally Proven</Title>
          <div style={{ marginTop: 16, display: "flex", gap: 14 }}>
            {["ACT (Open Aisle)", "Wait tRCD", "RD/WR Burst", "PRE (Close)", "REF (Refresh)"].map((s) => (
              <Panel key={s} style={{ flex: 1, padding: "12px 10px", textAlign: "center", fontFamily: MONO, fontSize: 18, color: C.text }}>{s}</Panel>
            ))}
          </div>
        </Panel>
        <Panel glow={C.purple} style={{ flex: 0.7, padding: 30 }}>
          <Chip color={C.purple} size={20}>weight_dma · 1,257 CELLS</Chip>
          <Title size={36} style={{ marginTop: 14 }}>Conveyor Belt</Title>
          <Label size={22} color={C.muted} style={{ marginTop: 8 }}>Streams QKV, O_PROJ & Expert descriptors straight from SDRAM</Label>
        </Panel>
      </Appear>

      {/* Full SoC Conductor */}
      <Appear at={c1} style={{ ...abs(110, 470), width: 1700 }}>
        <Panel glow={C.green} style={{ padding: 30 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 22 }}>
            <Title size={38} color={C.green}>gpt_oss_soc · Orchestrated by layer_sequencer (478 cells)</Title>
            <Chip color={C.yellow} size={22}>VERIFIED 24-LAYER TOKEN PASS</Chip>
          </div>
          <div style={{ display: "flex", gap: 16, alignItems: "center" }}>
            {pipe.map((p, i) => (
              <React.Fragment key={p}>
                <div
                  style={{
                    flex: 1,
                    padding: "22px 12px",
                    borderRadius: 16,
                    background: pulseIdx === i ? "rgba(52,211,153,0.22)" : "#0D111A",
                    border: `2px solid ${pulseIdx === i ? C.green : C.line2}`,
                    textAlign: "center",
                    fontFamily: MONO,
                    fontWeight: 700,
                    fontSize: 21,
                    color: pulseIdx === i ? C.green : C.text,
                  }}
                >
                  {p}
                </div>
                {i < pipe.length - 1 && <Label size={28} color={C.dim}>→</Label>}
              </React.Fragment>
            ))}
          </div>
        </Panel>
      </Appear>
    </AbsoluteFill>
  );
};

// 20. WIDE ARRAY SCALE-UP: 512 MACs/cycle in 0.62 mm² -> 544 GB/s!
export const WideArrayScale: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const b1 = prog(f, c1 + 4, 24) * 26;
  const b2 = prog(f, c1 + 12, 24) * 25;
  const b3 = prog(f, c1 + 20, 28) * 100;

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 58), width: 1920, textAlign: "center" }}>
        <Title size={58}>Scaling Up: <span style={{ color: C.cyan }}>512 Weights / Cycle</span> in <span style={{ color: C.yellow }}>0.62 mm²</span></Title>
      </Appear>

      <div style={{ ...abs(120, 175), width: 1680, display: "flex", flexDirection: "column", gap: 28 }}>
        <Appear at={6} style={{ display: "flex", gap: 28 }}>
          <Panel glow={C.cyan} style={{ flex: 1, padding: "24px 32px" }}>
            <Label size={20} mono color={C.muted}>mxdot_wide_array (P=32, R=16)</Label>
            <Title size={54} color={C.cyan} style={{ marginTop: 6 }}>512 MACs / Cycle</Title>
          </Panel>
          <Panel glow={C.purple} style={{ flex: 1, padding: "24px 32px" }}>
            <Label size={20} mono color={C.muted}>SKY130 130nm SYNTH AREA</Label>
            <Title size={54} color={C.purple} style={{ marginTop: 6 }}>0.62 mm² (87k cells)</Title>
          </Panel>
          <Panel glow={C.green} style={{ flex: 1, padding: "24px 32px" }}>
            <Label size={20} mono color={C.muted}>FORMAL & SIM</Label>
            <Title size={54} color={C.green} style={{ marginTop: 6 }}>102,400 W Exact</Title>
          </Panel>
        </Appear>

        {/* Bandwidth Bar Race */}
        <Appear at={c1} style={{ position: "relative" }}>
          <Panel glow={C.yellow} style={{ padding: "32px 38px", display: "flex", flexDirection: "column", gap: 24 }}>
            <Label size={22} mono color={C.yellow} weight={700}>MEMORY BANDWIDTH COMPARISON (@ 500 MHz):</Label>
            {[
              { label: "RTX 3050 GPU (Measured)", val: "140 GB/s", w: b1, col: C.muted },
              { label: "1× mxdot_wide_array (0.62 mm²)", val: "136 GB/s", w: b2, col: C.cyan },
              { label: "4× mxdot_wide_array (2.48 mm²)", val: "544 GB/s (>140 tok/s on 20B!)", w: b3, col: C.green },
            ].map((row) => (
              <div key={row.label}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                  <Label size={24} color={C.text} weight={700}>{row.label}</Label>
                  <Label size={24} mono color={row.col} weight={700}>{row.val}</Label>
                </div>
                <div style={{ height: 28, borderRadius: 14, background: "#141926", overflow: "hidden" }}>
                  <div style={{ width: `${row.w}%`, height: "100%", borderRadius: 14, background: row.col }} />
                </div>
              </div>
            ))}
          </Panel>
          <Appear at={c1 + 36} spring style={abs(1210, 290)}>
            <MemeBadge emoji="fire" text="544 GB/s · 140+ TOK/S" color={C.green} rot={-2.5} />
          </Appear>
        </Appear>
      </div>
      <ScreenFlash at={c1 + 34} color={C.cyan} maxOpacity={0.24} len={8} />
    </AbsoluteFill>
  );
};

// 21. 20B CLIMAX: Real 24-layer cosine chart + 32/32 outputs
export const TwentyBClimax: React.FC = () => {
  const f = useCurrentFrame();
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  const layers = [
    0.999996, 0.999996, 0.999994, 0.999990, 0.999990, 0.999987, 0.999987, 0.999985,
    0.999987, 0.999980, 0.999982, 0.999972, 0.999971, 0.999961, 0.999970, 0.999962,
    0.999972, 0.999964, 0.999974, 0.999972, 0.999970, 0.999964, 0.999975, 0.999975,
  ];
  const shown = Math.floor(interpolate(f, [c1, c1 + 44], [0, 24], clamp));

  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(110, 56), width: 1700, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <Title size={54}>Full 24-Layer <span style={{ color: C.cyan }}>openai/gpt-oss-20b</span> Verification</Title>
        <Chip color={C.green} solid size={22}>459 TENSORS · 13.8 GB VRAM</Chip>
      </Appear>

      {/* 24-layer bar chart */}
      <Appear at={c1 - 6} style={abs(110, 150)}>
        <Panel glow={C.cyan} style={{ width: 1700, padding: "22px 30px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 14 }}>
            <Label size={22} mono color={C.cyan} weight={700}>LAYER-BY-LAYER HIDDEN-STATE COSINE SIMILARITY (L0 → L23)</Label>
            <Label size={22} mono color={C.green} weight={700}>ROUTER OVERLAP: 96 / 96 (100.0%)</Label>
          </div>
          <div style={{ display: "flex", alignItems: "flex-end", gap: 12, height: 150 }}>
            {layers.map((v, i) => {
              const active = i < shown;
              const h = 105 + (v - 0.99995) * 850000;
              return (
                <div key={i} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: 6 }}>
                  <div style={{ width: "100%", height: active ? Math.min(130, h) : 6, borderRadius: 6, background: active ? `linear-gradient(180deg, ${C.cyan}, ${C.green})` : "#1A2030" }} />
                  <Label size={14} mono color={C.dim}>L{i}</Label>
                </div>
              );
            })}
          </div>
        </Panel>
      </Appear>

      {/* 3 Prompt Proof Cards */}
      <Appear at={c2 - 4} style={{ ...abs(110, 418), width: 1700, display: "flex", gap: 26 }}>
        {[
          { title: "Fibonacci", badge: "32/32 EXACT", body: "55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181", col: C.green },
          { title: "SRAM vs DRAM", badge: "32/32 EXACT", body: "SRAM is faster and more expensive, while DRAM is slower and cheaper.", col: C.cyan },
          { title: "ASIC Paragraph", badge: "95/96 TOP-1 · 96/96 TOP-5", body: 'Token 0 swapped "it" → "the", still wrote a coherent custom-silicon paragraph!', col: C.yellow },
        ].map((card, i) => (
          <Appear key={card.title} at={c2 + i * 10} scale={0.94} style={{ flex: 1 }}>
            <Panel glow={card.col} style={{ padding: 26, height: 325, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div>
                <Chip color={card.col} size={19}>{card.badge}</Chip>
                <Title size={34} style={{ marginTop: 12 }}>{card.title}</Title>
                <Label size={21} mono color={C.text} style={{ marginTop: 12 }}>{card.body}</Label>
              </div>
              <Label size={18} mono color={C.muted}>+ Real L0 weights verified on routed SKY130 GLS</Label>
            </Panel>
          </Appear>
        ))}
      </Appear>

      <Appear at={c2 + 34} spring style={abs(1375, 650)}>
        <MemeBadge emoji="salute" text="32/32 IDENTICAL" color={C.green} rot={-2.5} emojiSize={52} />
      </Appear>
      <ScreenFlash at={c1} color={C.cyan} maxOpacity={0.28} len={8} />
    </AbsoluteFill>
  );
};

// 22. OUTRO: 12-Block SKY130 GDS Gallery Mosaic + Honest Wafer Note + End Card
export const OutroGallery: React.FC = () => {
  const c = useCue();
  const c1 = c(1);
  const c2 = c(2);
  const blocks = [
    "e2m1_mul", "tt_um_neon_mxdot", "swiglu_pwl64", "rmsnorm_lut",
    "router_top4", "rope_yarn", "online_softmax_sink", "kv_cache_ring",
    "sdram_ctrl", "weight_dma", "layer_sequencer", "vec_add_fp32",
  ];
  return (
    <AbsoluteFill>
      <Appear at={2} style={{ ...abs(0, 56), width: 1920, textAlign: "center" }}>
        <Title size={64}><span style={{ color: C.cyan }}>NeonSilicon</span> — 12 Hardened SKY130 GDS Blocks for <span style={{ color: C.green }}>$0</span></Title>
      </Appear>

      {/* 3 hero real layouts */}
      <div style={{ ...abs(120, 155), width: 1680, display: "flex", gap: 26 }}>
        {["artifacts/tt_um_neon_mxdot_layout.png", "artifacts/swiglu_pwl64_layout.png", "artifacts/rmsnorm_lut_layout.png"].map((img, i) => (
          <Appear key={img} at={6 + i * 7} scale={0.94} style={{ flex: 1 }}>
            <Panel glow={i === 0 ? C.cyan : i === 1 ? C.purple : C.green} style={{ padding: 12 }}>
              <Shot src={img} w={518} h={250} zoomFrom={1.05} zoomTo={1.0} fit="contain" bg="#07090F" style={{ borderRadius: 12 }} />
            </Panel>
          </Appear>
        ))}
      </div>

      {/* All 12 hardened block chips */}
      <Appear at={16} style={{ ...abs(120, 455), width: 1680, display: "flex", flexWrap: "wrap", gap: 14, justifyContent: "center" }}>
        {blocks.map((b) => (
          <Chip key={b} color={C.cyan} size={22}>✓ {b}.gds</Chip>
        ))}
      </Appear>

      {/* Honest wafer note + Open source CTA */}
      <Appear at={c1} style={{ ...abs(180, 610), width: 1560, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <Panel glow={C.yellow} style={{ padding: "22px 32px" }}>
          <Label size={26} mono color={C.yellow} weight={700}>STATUS: 135,468+ STD CELLS · 0 DRC / 0 LVS · READY FOR SILICON SHUTTLE</Label>
        </Panel>
        <Appear at={c2} spring>
          <MemeBadge emoji="rocket" text="OPEN-SOURCE SILICON" sub="github.com/NeonSilicon" color={C.cyan} rot={-2} />
        </Appear>
      </Appear>
    </AbsoluteFill>
  );
};
