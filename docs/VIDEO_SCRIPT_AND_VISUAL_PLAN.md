# NeonSilicon Explainer Video: Full Script & Extensive Visual Plan
**Title Idea:** *I Built an AI Chip (ASIC) for GPT-OSS-20B for $0*
**Format:** Long-form YouTube Technical Explainer (~10:45–11:15 runtime, 1920×1080 @ 30 fps)
**Style Reference:** `volcore/VIDEO_STYLE_GUIDE.md` (Personal storytelling, "big cookies" 20s hook, music-as-narrator with DSP transitions, room-convolved SFX, Apple iOS emoji `MemeBadge` juice, real artifacts over sterile mockups, zero corporate chrome)

---

## 0. Master Analogy Map (Translating Silicon to Everyday Life)

Because ASIC design + 20B LLM architecture is brutally technical, every concept in this video is anchored to a concrete, visual everyday analogy:

| Technical Concept | Everyday Analogy | Visual Anchor |
|---|---|---|
| **CPU / GPU / FPGA / ASIC** | Swiss Army knife / 1,000 line cooks / Lego kitchen / **Welded Donut Factory** | Four-card morph ending on a glowing, hyper-fast dedicated conveyor belt |
| **Mixture of Experts (MoE, 32 experts, Top-4)** | **32-Specialist Hospital** with a receptionist (Router) who only wakes up 4 doctors per patient | 32 dark rooms; 4 light up per incoming word while 28 stay asleep |
| **MXFP4 Quantization (E2M1 + E8M0)** | **Painting by numbers with 16 colors**, except every 32 tiles gets its own **brightness/zoom dial** | 16-swatch palette + a glowing shared scale knob over a 32-tile strip |
| **Multiplier-Free Shift-Add (`e2m1_mul`)** | **Abacus / moving a decimal point** instead of a giant heavy calculator (`x` or `3x`, slide left 0–3 spots) | Giant clunky multiplier shrinking into 3 tiny shift-add wires (2.7% area) |
| **Golden Model → RTL → Synthesis → P&R → GDS → Tapeout** | **Answer Key → Book Manuscript → Lego Parts List → Nebula Cloud → Parking Rows → Highway Heatmap → 5-Layer Copper City → Camera-Ready PDF** *(inspired by Matt Venn's Zero to ASIC)* | Continuous zoom from Python code → SystemVerilog → gates → 4-stage OpenROAD PnR → real SKY130 GDS |
| **Clock & Flip-Flops (Setup / Hold Timing)** | **Relay Race with a Metronome** (Setup = runner arrives too late; Hold = runner drops baton too early) | Animated baton pass between Flop A and Flop B inside a 20 ns ticking window |
| **9 PVT+RC Corners (`FF -40°C` to `SS 100°C`)** | Testing the relay team in a **-40°C icebox on espresso** vs a **100°C sauna on 5% battery** | Thermometer & voltage gauge slamming between freezing cyan and boiling crimson |
| **Simulation vs Formal Verification** | **Test-driving a car on 1,000 roads** vs **mathematically proving the brakes can never fail on ANY road in the universe** | 1,000 green checkmarks vs an infinite ∞ mathematical lock |
| **DRC & LVS** | **Building Code Inspector** (wires aren't touching) & **Blueprint Cross-Check** (every outlet matches the schematic) | Red laser scanner sweeping over GDS metal layers → 0 errors stamp |
| **BIST (Built-In Self-Test)** | **A tiny QA inspector locked inside the chip** tasting 450 fake recipes in 9 µs and checking the fingerprint (`0xC9DA5A58`) | Mini inspector looping inside the die → green CRC-32 stamp |
| **RMSNorm (`rmsnorm_lut`)** | **Auto-Volume Leveler** using a 256-entry pocket cheat-sheet + 2 quick guesses | Audio waveform peaking → leveled smoothly; 2-step zoom to 2 ULP |
| **SwiGLU (`swiglu_pwl64`)** | **64-Piece Connect-the-Dots Curve** (straight lines so tight you can't tell it's not a smooth curve) | Smooth sigmoid curve snapping into 64 crisp glowing segments |
| **RoPE + YaRN (`rope_yarn`)** | **Spinning 2D Arrows** pinned to each word—only the **relative angle** between two words matters, whether at word 5 or word 100,000 (YaRN slows the fast hands for 128k context) | Two vector arrows (`Q` & `K`) rotating on a 2D plane; angle `Δθ = (m − n)·θ` stays locked as both slide down a 128k timeline |
| **Online Softmax + Attention Sinks** | **Retroactive Curve Grader** (shrinks old scores in place via `e^(m_old − m_new)` without re-reading memory) + **Overflow Cup** (a learned sink logit catching leftover probability mass so softmax's 100% pitcher never spills) | Streaming score bars rescaling live in-place + a dedicated glowing "overflow cup" (`m = sink_logit, l = 1.0`) — also reused for MoE Top-4 router softmax! |
| **KV Cache Ring (`kv_cache_ring`)** | **Lazy Susan / Rotating Whiteboard** (keeps the last 128 words, overwrites the oldest) | Circular 128-slot ring buffer spinning alongside full-memory layers |
| **SDRAM Controller + Weight DMA** | **Warehouse Librarian & Conveyor Belt** (open aisle, wait, grab box, close aisle, refresh shelves before memory fades) | Bank aisles opening/closing with live countdown timers (`tRCD`, `tRAS`, `REF`) |
| **Layer Sequencer (`layer_sequencer`)** | **Orchestra Conductor** cueing every block across all 24 layers | Baton waving over all 11 hardened blocks lighting up in sequence |

---

## 1. Global Production & "Juice" Spec (`VIDEO_STYLE_GUIDE.md` Compliance)

### Canvas, Safe Zones & Typography
- **Resolution / FPS:** `1920 × 1080`, `30 fps` (exact frame math: `1.0 s = 30 frames`).
- **Caption Safe Zone:** Dedicated bottom band at `top: 842px` over a dark bottom gradient scrim (`linear-gradient(transparent, rgba(5,7,12,0.92))`). **All diagrams, screenshots, and cards stay strictly inside `y: 48px .. 800px`.**
- **Caption Spec:** ~17 chars/sec reading speed, one line at a time (`textWrap: "balance"`), kinetic word reveal (`~1.05` frames/word, `14px` upward lift), 1–3 key words per line highlighted in the active mood accent color + heavier display weight.
- **No Corporate Chrome:** Zero top-left chapter headers, zero "Slide 4 of 12" counters. Source/file credits sit unobtrusively in **bottom-left** (`16px`, muted `#8892a6`, subtle fade-in/out).
- **Tactile Finish:** Global animated film grain (`opacity: 0.045`, `mixBlendMode: "overlay"`) + soft radial edge vignette.
- **Beat-Reactive Atmosphere:** Driven by `music_beats.json` per segment:
  - Radial background glow pulse on every kick: `Math.exp(-((beatPos % 1) * 5.5))`
  - Background dot-grid drift speed (fast on hype/synthwave, nearly still on deadpan/pain)
  - Subtle `TempoBars` visualizer tucked in bottom-right (`opacity: 0.34`).

### Signature Reusable Juice Components
- **`MemeBadge`:** Tilted `-3°` to `+3°`, dark pill (`#0d1117` @ 90%), `3px` colored border + soft colored outer glow, crisp **Apple iOS emoji PNG** (never system fonts) + 2–4 word punchy text, entering with damped-sine spring overshoot (`pop()`).
- **`ScreenFlash`:** `6–10 frames`, `maxOpacity: 0.22–0.32`, exponential decay, paired with `impact_hall`, `drop`, or `buzzer`.
- **Kinetic Transitions:** Alternate `cut` (micro-punch `1.035 → 1.0`), `whipL` / `whipR` (horizontal slide + `3.5°` skew), `slam` (`0.94 → 1.0`), and `lift` (`18px` vertical rise). Zero monotonous cross-fades.

### Audio, Music & SFX Mix Rules
- **Music RMS:** Every sliced track segment RMS-matched to `~-14.5 dBFS` before mix; composition gain `0.78–0.85`, ducking `3–4 dB` only under major impacts.
- **No Dead Air:** Dramatic cutouts strictly `0.4–1.2 s` before a punchline or sub-boom; never >1.2 s without VO/action.
- **DSP Transitions:**
  - *Vinyl / Tape-Stop:* `0.40–0.50 s`, `speed = (1 - u)^1.65` on comedic reversals / "WRONG" pivots.
  - *Dynamic Low-Pass Muffle Sweep:* `8 kHz → 350–380 Hz` as hardware/routing/timing chokes, opening back up to `20 kHz` on the breakthrough frame.
  - *Hard Cut + Beat Slam:* Clean `0.4 s` silence → new track's drop directly on visual impact.
- **SFX Convolution:** All major impacts (`impact_hall`, `boom`, `vine_boom`, `drop`, `stamp`, `buzzer`) convolved with a stereo dark room/hall IR (`0.55–1.4 s` decay, low-passed `~2.0 kHz`). UI ticks low-passed at `~3 kHz`, used sparingly (zero micro-blip fatigue).
- **Master Loudness:** Two-pass `loudnorm` to **`-14.0 LUFS` integrated, `-0.7 dBFS` true peak**.

### Mood-Shifted Color Palettes
| Mood Key | Ambient Glow | Primary Accent | Usage |
|---|---|---|---|
| `HYPE_NEON` | Electric cyan `#00e5ff` + violet `#7c3aed` | `#00f0ff` | Opening hook, 20B A100 climax |
| `DEADPAN_IDLE` | Cool desaturated slate `#334155` | `#94a3b8` | $0 reality check, C: drive joke |
| `HONEST_WARM` | Warm amber `#d97706` | `#fbbf24` | Personal story, analogies, "why we did this" |
| `CURIOUS_CHILL` | Mint teal `#14b8a6` | `#2dd4bf` | MoE hospital, MXFP4 palette, RTL-to-GDS flow |
| `EASY_IRONY` | Bright emerald `#22c55e` | `#4ade80` | "Easy, right?" setup before disaster hits |
| `PAIN_CRIMSON` | Deep crimson `#991b1b` | `#f87171` | `GRT-0116` congestion, 100°C `SS` timing failure |
| `SLEEK_ENG` | Crisp indigo `#4f46e5` | `#818cf8` | Hardening all 11 transformer blocks |
| `TRIUMPH_GOLD` | Warm gold `#f59e0b` + cyan `#06b6d4` | `#fde047` | 9-corner closure, final GDS gallery |

### Real Artifacts Checklist (Capture / Export Before Rendering)
1. **Real GDS Renders (already in repo):**
   - `neon_mxdot/docs/tt_um_neon_mxdot_layout.png` (4×2 Tiny Tapeout GDS)
   - `docs/swiglu_pwl64_layout.png` (Clamped SwiGLU GDS)
   - `docs/rmsnorm_lut_layout.png` (RMSNorm LUT GDS)
2. **Additional KLayout / Magic GDS Screenshots to Capture (for the full 11-block gallery):**
   - `asic/e2m1_mul`, `router_top4`, `rope_yarn`, `online_softmax_sink`, `kv_cache_ring`, `sdram_ctrl`, `weight_dma`, `layer_sequencer`, `vec_add_fp32` (zoomed-in copper metal layers + full die views).
3. **Real Terminal / Log / Code Captures:**
   - `rtl/mx/e2m1_mul.sv` and `neon_mxdot/rtl/mxdot_lane.sv` (actual SystemVerilog)
   - `emu/gpt_oss_20b_full_asic_report.json` (real 24-layer cosine similarity & Fibonacci/SRAM outputs)
   - `neon_mxdot/docs/DESIGN_REPORT.md` (9-corner OpenSTA table + `m5_9corner_d4` summary)
   - Verilator + cocotb + SymbiYosys `PASS` terminal output + ABC `dsec` `"Networks are equivalent"`
   - GTKWave / Surfer waveform capture of `sdram_ctrl` or `mxdot_core` toggling clock/data signals.

---

## 2. Scene-by-Scene Script & Extensive Visual Plan

---

### ACT 1: THE "BIG COOKIES" HOOK (0:00 – 0:22)
**Emotional Arc:** Majestic awe & high stakes → sharp comedic reality check.
**Music:** `Twelve Speed` (high-BPM DnB drop, sliced right at the 4-bar buildup → drop at `0:04.0`). At `0:14.0`: **Vinyl tape-stop (`0.45 s`)** → `0.4 s` silence → `Chill Day` (warm Rhodes lo-fi) enters gently at `0:15.0`.
**Palette:** `HYPE_NEON` → hard cut to `DEADPAN_IDLE` at `0:14.5`.

| Time (s) | Spoken / Caption Script *(accent words in **bold**)* | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **0:00 – 0:04** | *This* is a custom **AI chip** we built from scratch for a **20-billion-parameter** LLM. | **Real Artifact First:** Full-bleed slow macro zoom-out from `tt_um_neon_mxdot_layout.png` (real SKY130 GDS metal layers glowing like a neon sci-fi city at night). Subtle parallax sweep across `met1–met4` wires. Bottom-left muted credit: `SKY130 130nm GDS · tt_um_neon_mxdot`. | `riser_1s` starts at `0:03.0` (frame 90) peaking at `0:04.0` (frame 120). Dot-grid drifting fast; `TempoBars` active. |
| **0:04 – 0:09** | Twelve hardened **silicon blocks**, over **135,000 standard cells**, zero design errors—and when we ran the real **GPT-OSS-20B** through its exact hardware math... | **Impact Cut:** Quick 3-panel kinetic split showing real GDS layouts (`tt_um_neon_mxdot`, `swiglu_pwl64`, `rmsnorm_lut`) slamming in with glowing stat pills: `12 GDS BLOCKS`, `0 DRC / 0 LVS`, `9-CORNER 50 MHz`. | **At `0:04.0`:** DnB `drop` + `impact_hall` + cyan `ScreenFlash` (8 frames, `0.28` opacity). `slam` transition on each GDS card synced to kick drum. |
| **0:09 – 0:14** | It matched an **NVIDIA A100** to **0.999994** cosine similarity—generating **32 out of 32** identical tokens. | **Real Artifact Overlay:** Real JSON snippet from `emu/gpt_oss_20b_full_asic_report.json` slides in showing `ref_text` vs `asic_text` typing out `55, 89, 144, 233, 377... 4181` side-by-side in lockstep, with a giant glowing `96/96 ROUTER MATCH` badge. | `type_sentence` synced to Fibonacci numbers ending with crisp thock. `MemeBadge` pops top-right (`+2.5°`, cyan border): 🤯 `BIT-EXACT SILICON` (`pop()` + `chime`). |
| **0:14 – 0:18** | Normally, building an ASIC takes **millions of dollars** and a team of **fifty engineers**. | **Hard Reversal:** Screen abruptly desaturates to `DEADPAN_IDLE`. Clean split graphic: giant stack of `$10,000,000+` EDA licenses & foundry masks on the left. | **At `0:14.0`:** Music **vinyl tape-stop (`0.45 s`)** + `scratch` SFX + `0.4 s` dead air. **At `0:14.9`:** `vine_boom` (room-convolved) as `$10,000,000+` slams in. |
| **0:18 – 0:22** | We did it for **$0**—on a Windows laptop in **WSL**, with under **1 gigabyte** left on the C: drive. | **Comedic Deadpan Contrast:** Right side slams in a stark Windows Explorer red-bar screenshot (`C:\ 0.89 GB free`) + WSL terminal + giant `$0.00` price tag. | `Chill Day` warm Rhodes drops in gently. `MemeBadge` pops bottom-right (`-3°`, red border): 💀 `0.89 GB FREE` (`pop()` + soft `sad_horn`). `cut` transition (1.035→1.0). |

---

### ACT 2: WHAT EVEN IS AN ASIC? & WHY GPT-OSS-20B? (0:22 – 1:45)
**Emotional Arc:** Grounded, curious explanation → "aha!" moment on why GPUs waste energy on LLMs.
**Music:** `Chill Day` (0:22–0:55) → smooth crossfade into `Lemon Tea` (jazzy chillhop groove, 0:55–1:45) for the analogies.
**Palette:** `HONEST_WARM` → `CURIOUS_CHILL`.

| Time (s) | Spoken / Caption Script | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **0:22 – 0:34** | Before we touch a single wire, what even *is* an **ASIC**? It stands for **Application-Specific Integrated Circuit**—a chip frozen in silicon to do **one job** forever. | **Clean 4-Card Analogy Progression** (above safe zone, `y: 120–720`): Cards slide in left-to-right with custom vector icons: <br>1. **CPU** = Swiss Army Knife (*does anything, slow & power-hungry*) <br>2. **GPU** = 1,000 Line Cooks (*great in parallel, still reading recipes*) | `whipR` transition. Soft low-passed `pop` as each card lands. Beat-reactive dot grid drifts gently. |
| **0:34 – 0:48** | An **FPGA** is like a Lego kitchen you can rebuild in seconds. But an **ASIC** is a **welded donut factory**—no menus, no extra knobs, just **10 to 100× less energy** per calculation. | Cards 3 & 4 pop in: <br>3. **FPGA** = Reconfigurable Lego Kitchen <br>4. **ASIC** = Glowing Welded Donut Factory (conveyor belt firing donuts at 100× speed). Energy bar under CPU/GPU is huge red; under ASIC it shrinks to a tiny glowing green sliver (`10–100× LESS ENERGY`). | `swish` + `chime` on ASIC card. `MemeBadge` (`+2°`, emerald): 🔥 `10–100× LESS POWER`. |
| **0:48 – 0:57** | The catch? A bug in software costs a **two-second recompile**. A bug in silicon costs a **million-dollar paperweight**. | **Contrast Split:** Left: VS Code red squiggle → `Ctrl+S` → green checkmark. Right: Silicon wafer shatters into a literal shiny paperweight on a desk. | Brief `0.4 s` music dip + `crash` SFX (room-convolved) when wafer cracks. `MemeBadge` (`-2°`, crimson): 🫠 `NO CTRL+Z IN SILICON`. |
| **0:57 – 1:10** | So why build one for **GPT-OSS-20B**? Because this **21-billion-parameter** open-weight model only wakes up **3.6 billion** per word—and it has **two wild tricks** that make it *beg* for custom hardware. | `Lemon Tea` jazzy groove kicks in. Real HuggingFace/model spec card for `openai/gpt-oss-20b` slides in (`20.9B total · 3.6B active · 24 layers · 32 experts · 128k context · MXFP4`). Two callout arrows shoot out: **Trick #1: MoE** and **Trick #2: MXFP4**. | `whipL` transition + `pop` on each callout arrow. Palette shifts to `CURIOUS_CHILL`. |
| **1:10 – 1:26** | First, it's a **Mixture of Experts**. Think of a **32-specialist hospital**: when a word walks in, the **receptionist** only wakes up **4 doctors**—the other 28 stay asleep. | **Hospital Analogy Animation:** A 4×8 grid of 32 tiny "specialist rooms" (dark, floating `💤`). A token word walks up to a glowing **Router Receptionist** desk; 4 laser beams shoot out, lighting up exactly 4 rooms (e.g., Experts `1, 23, 28, 22` from real Layer 0!) while 28 stay asleep. | Soft `click` per illuminated room (4 beats, not spammed). `MemeBadge` (`+2°`, teal): 🧠 `4 OF 32 AWAKE`. |
| **1:26 – 1:45** | Second, its weights are native **MXFP4**—just **4 bits** per weight. Imagine painting a masterpiece with only **16 colors**, except every **32 tiles** gets its own **brightness dial**. | **16-Color Palette Analogy:** Left: A huge 32-bit rainbow painting (`FP32`). It compresses into a crisp 16-swatch palette (`E2M1`: `0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`). Then a glowing physical dial labeled `E8M0 Shared Scale` pops above a 32-weight block, shifting the whole strip's brightness smoothly. | `spinup` SFX as the dial rotates; `chime` when the quantized painting stays crystal sharp. `MemeBadge` (`-2.5°`, amber): 💡 `16 COLORS + 1 DIAL`. |

---

### ACT 3: THE $0 FACTORY & THE MULTIPLIER-FREE HACK (1:45 – 3:15)
**Emotional Arc:** Resourceful hacker energy → genuine mathematical delight ("wait, you don't even need a multiplier?!").
**Music:** `The Process` (optimistic warm beat, 1:45–3:15).
**Palette:** `HONEST_WARM` → `HYPE_NEON` accent on the shift-add reveal.

| Time (s) | Spoken / Caption Script | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **1:45 – 2:02** | Here was my rule: **$0**. No Synopsys or Cadence licenses, no FPGA boards, no paid cloud EDA. Everything had to run on **free, open-source tools**—from first line of Verilog to final **GDS** layout. | **Real Artifact:** `README.md` Rules section (`$0 · From scratch · Bit-exact`) flashes briefly, then morphs into a clean pipeline strip of open-source tool logos: **Verilator → cocotb → SymbiYosys → Yosys → LibreLane / OpenROAD → Magic & KLayout** on **SkyWater SKY130 (130nm)**. | `lift` transition (`18px` rise). Clean `stamp` SFX on `$0.00` badge. |
| **2:02 – 2:18** | When an LLM generates text one word at a time, GPUs aren't even limited by math—they're stuck **hauling nearly 2 gigabytes of active weights** from memory for *every single token* just to do trivial arithmetic. | **Memory Bottleneck Visual:** A tiny math factory sitting idle (`10%`) while a massive traffic jam of semi-trucks labeled `~2 GB / TOKEN (3.6B ACTIVE)` crawls down a narrow highway labeled `MEMORY BANDWIDTH`. | Soft `clack` as trucks queue up. `MemeBadge` (`+2°`, slate): 🥱 `WAITING ON RAM`. |
| **2:18 – 2:42** | And here's the **crazy hardware hack**: because **MXFP4** only has 16 possible numbers—`0, 0.5, 1, 1.5, 2, 3, 4, 6`—you **don't need a hardware multiplier at all**. | **The "Aha!" Visual:** A massive, ugly, power-hungry **Hardware Multiplier** block (labeled `BIG · SLOW · HOT`) gets slashed in half! Above it, the 16 E2M1 numbers expand into powers of 2: `×2` = shift left 1, `×4` = shift left 2, `×3` = `x + 2x`. | `0.4 s` music cutout → `impact_hall` + cyan `ScreenFlash` (6 frames) as multiplier shatters! `MemeBadge` (`-3°`, cyan): 🤯 `ZERO MULTIPLIERS`. |
| **2:42 – 2:58** | Instead of a giant calculator, you build an **abacus**. Take the 8-bit activation `x`, either pick `x` or `3x`, **slide the bits left** by 0 to 3 spots, and flip the sign. That's it. | **Abacus / Bit-Shift Animation + Real Code:** Overlay actual lines from `neon_mxdot/rtl/mxdot_lane.sv` on the left; on the right, an animated 8-bit register physically sliding beads/bits left (`<< 1`, `<< 2`) and adding `x + 2x`. Callout: `ONLY 2.7% OF CHIP AREA`. | Tactile `swish` + `clack` as bits slide left. Bottom-left credit: `neon_mxdot/rtl/mxdot_lane.sv`. |
| **2:58 – 3:15** | So I built **Brick #1**: `e2m1_mul`. Tested all **4,096 possible inputs**, proved it mathematically, and pushed it through **LibreLane**—out came a real `72 × 83 micron` chip layout, **thinner than a human hair**. | **Real Artifact:** Scale comparison! A glowing strand of a human hair (`~75 µm` diameter) next to the actual `e2m1_mul` SKY130 GDS (`72 × 83 µm`, `3,633 µm²`, `0 DRC / 0 LVS`). | `riser_1s` (brief 15-frame swell) → `success` chime as GDS snaps into focus. `MemeBadge` (`+2°`, gold): 🚀 `BRICK #1: REAL GDS`. |

---

### ACT 4: HOW A CHIP IS ACTUALLY BORN (RTL → SYNTHESIS → P&R → GDS) (3:15 – 4:45)
**Emotional Arc:** Demystifying the black magic of chip design step-by-step using the Book-to-City analogy.
**Music:** `Lemon Tea` (clean upbeat groove, 3:15–4:45).
**Palette:** `CURIOUS_CHILL`.

| Time (s) | Spoken / Caption Script | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **3:15 – 3:30** | One tiny multiplier brick isn't an AI engine. Next up was **`neon_mxdot`**: a full **4-row MXFP4 decode engine** with a 14-stage floating-point accumulator. But how do you actually turn code into **physical silicon**? | **Architecture Mini-Map:** Clean block diagram of `tt_um_neon_mxdot`: `Byte Stream` → `32B Rotating Buffer` → `2× Shift-Add Lanes` → `14-Stage FP32 FMA` → `4 Accumulators`. | `whipR` transition. Clean `pop` as each stage highlights left-to-right. |
| **3:30 – 3:50** | Think of it like turning a **book manuscript into a physical city**. Step 1: write a **Golden Model** in pure Python integers—no floats allowed. That's our **answer key**. Every single bit of hardware has to match it. | **Step 1 Visual (Answer Key):** Real file card `model/mxdot_model.py` (`pure Python int, bit-exact`) glowing gold like a master answer key. | `clack` + soft `chime`. |
| **3:50 – 4:10** | Step 2: write **RTL** in SystemVerilog. It *looks* like code, **but it's not**. In software, lines run one after another. In hardware, **every wire runs at the exact same time**, locked to a **metronome clock**. | **Software vs Hardware Split:** Left (`Software`): a single cursor stepping line-by-line down Python. Right (`Hardware / RTL`): ALL logic blocks pulsing simultaneously in sync with a ticking neon metronome (`50 MHz = 20 ns`). | Synced subtle low-passed metronome ticks (4 ticks only, then fade out to avoid blip fatigue). `MemeBadge` (`-2°`, amber): 👀 `EVERYTHING AT ONCE`. |
| **4:10 – 4:28** | Step 3: prove it works. Normal **simulation** is like test-driving a car on **1,000 roads**. **Formal verification** mathematically proves the brakes can **never fail on ANY road in the universe**. | **Real Artifact + Analogy:** Left: `cocotb + Verilator` scrolling `6/6 PASSED` (1,000 roads icon). Right: `SymbiYosys + Yices` glowing `∞ PROVEN` shield + real ABC `dsec` terminal output: **`Networks are equivalent`**. | `stamp` SFX on `∞ PROVEN`. Bottom-left credit: `SymbiYosys k-induction & ABC dsec`. |
| **4:28 – 4:45** | Steps 4 & 5: **Synthesis** turns your manuscript into a **Lego parts list** of basic gates. Then **Place & Route** pulls cells into a floating **nebula cloud**, snaps them into **neat parking rows**, maps a **highway congestion grid**, and weaves **5 layers of copper wires** into the final **GDS blueprint**. | **4-Stage OpenROAD Morph *(Zero-to-ASIC style)*:** SystemVerilog → NAND/NOR/Flop Lego bricks (`Yosys`) → **Global Placement** (cells floating in a spring-pulled nebula) → **Legalization** (snapping into crisp power/ground rows) → **Global Routing** (highway congestion heatmap—*foreshadowing Act 5!*) → **Detailed Routing** (5 rainbow metal layers `met1–met5`) → resolves into real `tt_um_neon_mxdot_layout.png`! | `swish` → `spinup` → `chime` as the real GDS resolves. |

---

### ACT 5: WHEN PHYSICS FIGHTS BACK — CONGESTION & THE 100°C SAUNA (4:45 – 6:30)
**Emotional Arc:** Cheeky overconfidence ("easy, right?") → double engineering disaster (muffled, claustrophobic) → breakthrough triumph (beat blooms open!).
**Music:**
- `4:45 – 4:58`: `Classique` (cheeky pizzicato strings).
- `4:58`: **Vinyl tape-stop (`0.45 s`)** → `don't leave me here alone` (lonely stripped acoustic guitar intro) with **dynamic low-pass muffle sweep (`8 kHz → 360 Hz`)** during the two failures (`4:59 – 5:52`).
- `5:52`: Filter snaps open + **full beat blooms in** on the exact frame the carry-select fix closes all 9 corners!
**Palette:** `EASY_IRONY` → `PAIN_CRIMSON` → `TRIUMPH_GOLD`.

| Time (s) | Spoken / Caption Script | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **4:45 – 4:58** | Awesome! We have the tools, the RTL passed every test, formal proofs are green. Just push the button, shrink it onto a **Tiny Tapeout tile**, and grab our GDS. **Easy, right?** | **Cheeky Setup:** Bright green `EASY_IRONY` palette. A giant glossy green button labeled `RUN LIBRELANE` with sparkles around it. Mouse cursor hovers and clicks it! | `Classique` pizzicato strings. Crisp `click` on the button press. `MemeBadge` (`+3°`, green): 😏 `EASY, RIGHT?` |
| **4:58 – 5:18** | **Wrong.** Our first floorplan—a tight **3×2 tile**—immediately choked. That 256-bit rotating activation buffer needed tiny **hold-repair buffers** everywhere, spiking density to **84.5%** and causing a full **copper traffic jam**. | **Disaster #1 (`GRT-0116`):** Red error banner slams across screen: `ERROR GRT-0116: ROUTING CONGESTION (met1/met2 76%)`. Visual shows our micro-city roads turning gridlock crimson as hold-repair buffers pile up inside the cramped `505 × 225 µm` box. | **At `4:58.0`:** **Vinyl tape-stop** + `buzzer` + crimson `ScreenFlash` (10 frames, `0.30`). Music enters muffled (`360 Hz` LPF). `MemeBadge` (`-3°`, red): 🤬 `COPPER TRAFFIC JAM`. |
| **5:18 – 5:28** | Fixing that meant giving the city room to breathe—moving to a **4×2 tile** dropped utilization to **69.3%**, and routing finally came back **clean**. | **Quick Relief:** The box stretches horizontally from `505 µm` → `677 µm`. Gridlock dissolves into clean parallel copper lines (`69.3% util · 0 DRC`). | Filter briefly lifts slightly (`360 Hz → 2 kHz`), then drops right back down as Disaster #2 hits! |
| **5:28 – 5:52** | Then came the **real boss fight: timing closure**. Picture every clock tick as a **relay race baton pass**. Now test that relay team in **9 brutal worlds**—from a **-40°C icebox on espresso** to a **100°C boiling sauna on 1.6V low battery**. Our FMA adder **missed the deadline by 0.47 nanoseconds** in the sauna. | **Relay Race + 9-Corner Sauna Visual:** <br>Top: Flop A passes a glowing baton to Flop B inside `20 ns`. <br>Bottom: Split gauge—Cyan Icebox (`FF -40°C 1.95V`: runner flies!) vs Boiling Crimson Sauna (`SS 100°C 1.60V`: runner trips `0.469 ns` *past* the 20 ns finish line → `SETUP VIOLATION: -0.469 ns!`). | Low-pass muffle deepens (`350 Hz`). `error` SFX when runner misses the line. `MemeBadge` (`+2.5°`, red): 🥵 `100°C SAUNA FAIL`. |
| **5:52 – 6:12** | So I ripped out the FMA's slow two-adder path and built a unified **3-segment carry-select adder**—splitting one long domino chain into **three parallel chains**—proved it **100% equivalent** with ABC `dsec`, and hit run again. | **The Breakthrough Visual:** One long red 44-bit domino chain splits into 3 sleek parallel segments (`15 + 15 + 14`) computing simultaneously! **Real Artifact:** The 9-corner table from `neon_mxdot/docs/DESIGN_REPORT.md` slams in—every single row turns **EMERALD GREEN**: `0 SETUP VIO · 0 HOLD VIO · +0.236 ns WORST SLACK · 131.6 MHz TYPICAL · 4.10 mW`. | **At `5:52.0`:** `riser_1s` (started at `5:51.0`) → **LPF snaps wide open + full beat blooms in!** Gold `ScreenFlash` (8 frames) + `drop` + `yay` chime. `MemeBadge` (`-2°`, gold): 🎉 `9/9 CORNERS CLOSED`. |
| **6:12 – 6:30** | Oh, and I locked a tiny **QA inspector** inside the chip: **Built-In Self-Test**. Flip one pin, and in **9 microseconds** it blasts 450 cycles of pseudo-random tests through itself and checks for the exact CRC-32 fingerprint: `0xC9DA5A58`. | **BIST Visual:** Mini inspector icon inside the `tt_um_neon_mxdot` die firing an LFSR stream (`0xACE1`) through the core, outputting `0xC9DA5A58` → green LED `bist_pass = 1`. | `whipL` transition + crisp `stamp` SFX on `0xC9DA5A58`. Bottom-left credit: `mxdot_bist · 7.0% chip area`. |

---

### ACT 6: BUILDING THE REST OF THE BRAIN — ALL 12 SILICON BLOCKS (6:30 – 8:30)
**Emotional Arc:** Relentless, sleek engineering momentum ("we didn't stop at one engine—we built the entire transformer!").
**Music:** `Arpy` / `Copycat` (sleek plucked arps / modern tech-house engineering groove, 6:30–8:30).
**Palette:** `SLEEK_ENG` (crisp indigo/cyan with glowing per-block accent pills).

| Time (s) | Spoken / Caption Script | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **6:30 – 6:45** | A dot-product engine is the heart of an LLM, **not the whole brain**. To actually run **GPT-OSS-20B**, we had to design, formally prove, and harden **every single transformer block** to SKY130 GDS. | **Transformer Blueprint Zoom:** Full `gpt-oss-20b` decoder layer diagram appears with 10 empty silhouettes around the glowing `mxdot` core. One by one over the next 2 minutes, each silhouette fills with its real hardened GDS! | `slam` transition into `Arpy` groove. Beat-reactive glow pulses cleanly on every beat. |
| **6:45 – 7:02** | **RMSNorm** is the model's **auto-volume leveler**. Computing `1 / sqrt(x)` in silicon is brutal—so we used a **256-entry pocket cheat-sheet** plus **two Newton guesses**, nailing accuracy to **2 bits** across **70 orders of magnitude**. | **Real Artifact:** `docs/rmsnorm_lut_layout.png` slides in beside a wild audio waveform smoothly leveling out. Stat pill: `14,211 cells · 11.7 mW · max_ulp = 2 (1e-35..1e35) · 0 DRC/LVS`. | `whipR` + `pop` on stat pill. Bottom-left credit: `rtl/norm/rmsnorm_lut.sv`. |
| **7:02 – 7:18** | **Clamped SwiGLU** needs an exponential sigmoid curve—super expensive in hardware. Our fix? **64-piece connect-the-dots**: a piecewise-linear lookup table that hits **1 element per cycle** and closes all 9 corners at 50 MHz. | **Real Artifact:** `docs/swiglu_pwl64_layout.png` + animation of a smooth sigmoid snapping into 64 glowing straight segments (visually indistinguishable!). Stat pill: `13,431 cells · 15.0 mW · rel_rmse 6.19e-5`. | `cut` (1.035→1.0) + `chime`. `MemeBadge` (`+2°`, indigo): 📐 `64-SEG CONNECT-THE-DOTS`. |
| **7:18 – 7:35** | Remember our **hospital receptionist**? `router_top4` picks the **Top 4 of 32 experts** in streaming order—using a sneaky IEEE-754 **bit-flip trick** so it compares floating-point scores with **zero floating-point subtractors**. | **Bit-Flip Trick Visual:** Floating-point bits flipping their sign/magnitude so standard integer comparators sort them directly! Stat pill: `5,588 cells · 1.74 mW · 0 FP SUBTRACTORS`. | `whipL` + `clack` as 4 expert IDs pop out cleanly. |
| **7:35 – 7:55** | Then came the **Attention Trio**: **RoPE + YaRN**—spinning **2D arrows** where only the **relative angle** between two words matters (`40,085 cells`, our biggest block); **Online Softmax with Sinks**—retroactively rescaling scores on the fly with an **overflow cup** so softmax's 100% pitcher never spills (and reused for the MoE router!); and a **KV Cache Ring**—a rotating **lazy Susan** for 24 alternating sliding and full layers. | **3-Card Kinetic Montage** (timed to the beat): <br>1. `rope_yarn` (`40,085 cells`, two 2D arrows `Q`/`K` rotating so relative angle `Δθ` stays constant) <br>2. `online_softmax_sink` (`23,187 cells`, live `e^(m_old − m_new)` bar shrinking + glowing `sink_logit` overflow cup; badge: `DUAL-MODE: ATTN + MOE`) <br>3. `kv_cache_ring` (`18,053 cells`, 128-slot spinning ring buffer). Every card stamps `GDS CLEAN · ROUTED GLS PASS`. | Three rhythmic `slam` transitions synced to the music bar boundaries + soft `stamp` on each `GDS CLEAN`. |
| **7:55 – 8:15** | Of course, weights live in **RAM**. Real **SDRAM** is like a strict **warehouse librarian**: open an aisle, wait `tRCD`, grab a word, close it, and pause to **refresh** so memories don't evaporate. We wrote our own **SDRAM controller** and **Weight DMA**—formally proven with **0 protocol violations**. | **Warehouse Librarian + Waveform Visual:** Animated SDRAM bank aisles opening/closing with live countdown bars (`tRCD`, `tRAS`, `REF`), paired with a real GTKWave/Surfer snippet of `sdram_ctrl` running 1,200 random transactions with `0 VIOLATIONS`. | `whipR` + `success` chime. `MemeBadge` (`-2.5°`, teal): 📚 `0 SDRAM VIOLATIONS`. |
| **8:15 – 8:30** | Finally, we wired a tiny **orchestra conductor**—`layer_sequencer` (`478 cells`)—plus a floating-point **residual adder**, connecting everything into **`gpt_oss_soc`**, and ran a full **24-layer token pass** in Verilator. | **Full SoC Wiring Diagram:** The conductor baton waves; neon data pulses race through all 11 blocks (`SDRAM → DMA → MXDOT → RMSNorm → RoPE → KV Ring → Softmax → Router → SwiGLU → Residual`) across a `Layer 0 → Layer 23` counter! | `lift` transition + subtle rising synth pad leading into Act 7. |

---

### ACT 7: SCALING UP & THE 20-BILLION-PARAMETER MOMENT OF TRUTH (8:30 – 10:15)
**Emotional Arc:** High-octane scale-up math → nail-biting climax → jaw-dropping real 20B proof!
**Music:** `Doctor Momentum` (driving synthwave, clean instrumental section—zero vocal shouts! 8:30–10:15).
**Palette:** `HYPE_NEON` (electric cyan + magenta/violet, fast dot-grid drift, energetic `TempoBars`).

| Time (s) | Spoken / Caption Script | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **8:30 – 8:55** | One tiny catch with our Tiny Tapeout chip: it only had **8 input pins**, so it was sipping data through a straw. What if we **scale it up**? Meet **`mxdot_wide_array`**: **512 weights every single clock cycle** in just **0.62 square millimeters** of 130nm silicon. | **Scale-Up Explosion:** Tiny 4-row `tt_um_neon_mxdot` zooms out and tiles into a glowing `32 × 16` matrix (`512 MACs/cycle`, `87,057 cells`, `0.62 mm²`—smaller than a grain of sand!). | `whipL` + `impact_hall` as the 512-lane array expands. |
| **8:55 – 9:12** | At 500 MHz, one `0.62 mm²` tile streams **136 GB/s**—matching an entire **RTX 3050's** decode bandwidth. Stamp down **four tiles**, and you hit **544 GB/s**—over **140 tokens per second** on 20B. | **Bandwidth Bar Race:** Neon horizontal bars shooting up: <br>• `RTX 3050 (measured)` = `140 GB/s` <br>• `1× mxdot_wide_array (0.62 mm²)` = `136 GB/s` <br>• `4× mxdot_wide_array` = `544 GB/s (>140 tok/s)`! | `spinup` SFX rising with the bars + `chime` at `544 GB/s`. `MemeBadge` (`+2.5°`, cyan): ⚡ `544 GB/s · 140+ TOK/S`. |
| **9:12 – 9:32** | Now for the **ultimate question**: with all our hardware shortcuts—4-bit shift-add, 8-bit LUT RMSNorm, 64-piece SwiGLU—does our silicon actually **speak coherent English** on the real **20-billion-parameter** model? | **Dramatic Setup:** Real terminal command `emu/dispatch_colab_full_20b.sh` loading **459 tensors / 13.80 GB** of real `openai/gpt-oss-20b` safetensors onto an **NVIDIA A100-40GB**, running our **0-bit-mismatch** Triton hardware-contract emulator (proven exact over 50,000 adversarial FMA corners). | `riser_1s` starts at `9:31.0` (frame 17130) peaking at `9:32.0`! |
| **9:32 – 9:52** | Across all **24 layers**: **96 out of 96—100%—MoE router match**. Across all **201,088 vocabulary words**: **0.9999944 cosine similarity**. And when we let it generate **free-running**? | **The Big Reveal:** Animated 24-layer fidelity chart from real `gpt_oss_20b_full_asic_report.json` (`L0: 0.9999962` → `L23: 0.9999745`, flat line pinned at the top!). Huge glowing counters slam in: `96/96 ROUTER MATCH (100%)` · `0.9999944 COS SIM` · `0.000395 KL`. | **At `9:32.0`:** Synthwave `drop` + `impact_hall` + electric cyan `ScreenFlash` (8 frames, `0.30`). `MemeBadge` (`-2°`, gold): 🤯 `100% ROUTER MATCH`. |
| **9:52 – 10:15** | **32 out of 32 identical tokens** on Fibonacci. **32 out of 32 identical tokens** explaining SRAM vs DRAM. And on the one prompt where token zero flipped from `"it"` to `"the"`? It still wrote a **spot-on paragraph** about custom silicon chips—**99% teacher-forced Top-1**, plus real 20B weights verified **bit-for-bit on the routed SKY130 gate-level netlist**. | **Real Artifact Side-by-Side Terminal:** Three clean prompt cards from `gpt_oss_20b_full_asic_report.json`: <br>1. `Fibonacci`: `55, 89, 144, 233... 4181` (`32/32 EXACT`) <br>2. `SRAM vs DRAM`: `"SRAM is faster and more expensive..."` (`32/32 EXACT`) <br>3. `ASIC prompt`: Highlights `"it"` vs `"the"` with a funny magnifying glass, showing both coherent paragraphs (`95/96 Top-1 · 96/96 Top-5`). | `type_quote` bursts synced to token reveals; playful `pop` on `"it" → "the"` magnifying glass. `MemeBadge` (`+3°`, emerald): 🫡 `32/32 IDENTICAL`. |

---

### ACT 8: OUTRO — WHAT $0 ACTUALLY BUILT (10:15 – 10:55)
**Emotional Arc:** Quiet pride, honesty, and awe—zooming out from a single shift-add wire to an entire open-source chip.
**Music:** `Blossom` (nostalgic Rhodes + choir swell, 10:15–10:55, gentle fade out at end).
**Palette:** `TRIUMPH_GOLD` (warm amber/gold + soft deep space background, calm dot-grid drift).

| Time (s) | Spoken / Caption Script | Extensive Visual Plan & Layout | Juice, Transitions & Frame-Exact SFX |
|---|---|---|---|
| **10:15 – 10:35** | We started with **$0**, a laptop in WSL, and one tiny **shift-add brick**. We ended with **12 hardened SKY130 silicon layouts**, over **135,000 standard cells**, zero DRC or LVS errors, **9-corner timing closure**, and a **24-layer GPT-OSS-20B** accelerator verified down to the routed gates. | **Hero GDS Gallery Mosaic:** Camera slowly pans out across a glowing museum wall of all 12 real hardened SKY130 GDS layouts (`e2m1_mul`, `tt_um_neon_mxdot`, `swiglu_pwl64`, `rmsnorm_lut`, `router_top4`, `rope_yarn`, `online_softmax_sink`, `kv_cache_ring`, `sdram_ctrl`, `weight_dma`, `layer_sequencer`, `vec_add_fp32`). | Smooth `lift` transition into `Blossom` Rhodes + choir swell. Soft warm `chime` on the full mosaic reveal. |
| **10:35 – 10:48** | Is it taped out on a physical wafer *yet*? No—**that's** the one part that actually costs money. But the exact **GDS polygons** are sitting right here in the repo, ready to drop straight onto silicon. | **Honest Human Moment:** Close-up on the final `.gds` file sitting cleanly in the `NeonSilicon` repo tree alongside the `Tiny Tapeout` shuttle icon (`READY FOR SILICON`). | Subtle `pop` on `READY FOR SILICON` pill. `MemeBadge` (`-2°`, gold): ✨ `OPEN-SOURCE SILICON`. |
| **10:48 – 10:55** | Every single line of SystemVerilog, every formal proof, and every GDS layout is **open source**. Go break it, fork it—or tape it out yourself. | **Clean End Card:** `github.com/.../NeonSilicon` centered over the softly pulsing neon GDS background (`TempoBars` fading gently to zero). No cluttered subscribe spam—just clean, earned awe. | Music resolves on final warm Rhodes chord; clean fade to black. |

---

## 3. Pacing & Verification Checklist (Before Rendering)
- [ ] **First 20 seconds previewed at `480p` with sound on** — verify the `0:04.0` DnB drop and `0:14.0` vinyl tape-stop hit *by ear*, not just frame numbers.
- [ ] **Reading speed audit:** Confirm every caption line sits around `~17 chars/sec` (no wall-of-text lines; break long technical names cleanly).
- [ ] **Safe zone audit:** Verify zero diagrams, stat pills, or `MemeBadge` overlays dip below `y = 810px` (leaving clean breathing room above the `top: 842px` caption band).
- [ ] **Audio master:** Confirm all music segments are RMS-matched (`~-14.5 dBFS`), room-IR convolution is applied to all heavy impacts, and final export hits `-14.0 LUFS` integrated / `-0.7 dBFS` true peak.
