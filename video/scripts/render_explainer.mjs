// Renders the NeonSilicon explainer in resumable chunks, then joins them and masters audio to -14 LUFS.
// Usage (from video/): node scripts/render_explainer.mjs --preview [--fresh] [--concurrency N]
import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..");
const PREVIEW = process.argv.includes("--preview");
const dir = path.join(root, PREVIEW ? "out/chunks-preview" : "out/chunks");
const final = path.join(root, PREVIEW ? "out/neonsilicon-explainer-preview.mp4" : "out/neonsilicon-explainer.mp4");
const CHUNK = 2000;
const ci = process.argv.indexOf("--concurrency");
const CONCURRENCY = ci > 0 ? Number(process.argv[ci + 1]) : (PREVIEW ? 4 : 2);
if (process.argv.includes("--fresh")) fs.rmSync(dir, { recursive: true, force: true });
fs.mkdirSync(dir, { recursive: true });

const serveUrl = await bundle({ entryPoint: path.join(root, "src/index.ts"), publicDir: path.join(root, "public") });
const composition = await selectComposition({ serveUrl, id: "NeonSiliconExplainer", inputProps: {} });
const total = composition.durationInFrames;
console.log(`Composition: ${composition.id} (${total} frames @ ${composition.fps}fps, scale=${PREVIEW ? 0.5 : 1})`);
const ranges = [];
for (let a = 0; a < total; a += CHUNK) ranges.push([a, Math.min(total, a + CHUNK) - 1]);

const attempt = async (label, fn) => {
  for (let k = 1; k <= 3; k++) {
    try {
      return await fn();
    } catch (e) {
      console.log(`${label}: attempt ${k} failed: ${String(e).slice(0, 300)}`);
      if (k === 3) throw e;
    }
  }
};

for (const [i, [a, b]] of ranges.entries()) {
  const out = path.join(dir, `v${String(i).padStart(2, "0")}.mp4`);
  if (fs.existsSync(out)) {
    console.log(`chunk ${i + 1}/${ranges.length} (${a}-${b}) kept`);
    continue;
  }
  const tmp = out.replace(".mp4", ".part.mp4");
  let last = -1;
  await attempt(`chunk ${i}`, () =>
    renderMedia({
      composition, serveUrl, codec: "h264", crf: PREVIEW ? 24 : 18, muted: true, frameRange: [a, b], outputLocation: tmp,
      scale: PREVIEW ? 0.5 : 1,
      concurrency: CONCURRENCY, imageFormat: "jpeg", jpegQuality: PREVIEW ? 80 : 92, overwrite: true,
      onProgress: ({ progress }) => {
        const p = Math.floor(progress * 5);
        if (p !== last) { last = p; console.log(`chunk ${i + 1}/${ranges.length}: ${p * 20}%`); }
      },
    }),
  );
  fs.renameSync(tmp, out);
}

const wav = path.join(dir, "audio.wav");
if (!fs.existsSync(wav)) {
  await attempt("audio", () => renderMedia({ composition, serveUrl, codec: "wav", outputLocation: wav, concurrency: CONCURRENCY, overwrite: true }));
  console.log("audio rendered");
}

const list = path.join(dir, "list.txt");
fs.writeFileSync(list, ranges.map((_, i) => `file 'v${String(i).padStart(2, "0")}.mp4'`).join("\n") + "\n");
const video = path.join(dir, "video.mp4");
execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", list, "-c", "copy", video], { stdio: "inherit" });

// Two-pass loudness normalisation to YouTube's -14 LUFS, true peak -1.5 dBTP.
const r = spawnSync("ffmpeg", ["-hide_banner", "-i", wav, "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"], { encoding: "utf8" });
const open = r.stderr.lastIndexOf("{");
const measured = JSON.parse(r.stderr.slice(open, r.stderr.indexOf("}", open) + 1));
const ln = `loudnorm=I=-14:TP=-1.5:LRA=11:measured_I=${measured.input_i}:measured_TP=${measured.input_tp}:measured_LRA=${measured.input_lra}:measured_thresh=${measured.input_thresh}:offset=${measured.target_offset}:linear=true`;
execFileSync("ffmpeg", ["-v", "error", "-y", "-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", `${ln},aresample=48000`, "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", final], { stdio: "inherit" });
console.log("DONE:", final, "| input loudness:", measured.input_i, "LUFS");
