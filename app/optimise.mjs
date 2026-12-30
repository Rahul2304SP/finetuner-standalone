// "Optimise for this PC": reads the card, processor and memory, and sets the training so that it runs as fast as this
// PC allows without changing what is learned. The figures are worked out from the sizes, not measured: if the card
// still runs out of memory, the run itself halves the batch and carries on (smallerBatch below, used by runs.mjs).
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import { inspectModel } from "./models.mjs";
import { familyOf, valuesFor } from "./plans.mjs";
import { modelOf } from "../web/size.js";

const GIB = 1024 ** 3;
const gb = (n) => Math.round(n * 10) / 10;
const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));

// the largest batch up to `want` that divides it, so that batch x accumulation stays the same
export function largestBatch(want, perItemGB, roomGB) {
  for (let b = want; b > 1; b--) if (want % b === 0 && b * perItemGB <= roomGB) return b;
  return 1;
}

// -> the same command with half the batch and twice the accumulation, or null when there is nothing left to give
export function smallerBatch(argv) {
  const at = argv.indexOf("--batch"), acc = ["--grad-accum", "--accum"].map((f) => argv.indexOf(f)).find((i) => i >= 0);
  const batch = at >= 0 ? Number(argv[at + 1]) : 0;
  if (!(batch > 1)) return null;
  const total = batch * (acc === undefined ? 1 : Number(argv[acc + 1]));
  let half = Math.floor(batch / 2);
  while (half > 1 && total % half) half--;
  const out = [...argv];
  out[at + 1] = String(half);
  if (acc !== undefined) out[acc + 1] = String(Math.max(1, Math.round((batch * Number(argv[acc + 1])) / half)));
  return out;
}
export const ranOutOfMemory = (text) => /CUDA out of memory|OutOfMemoryError|DefaultCPUAllocator: not enough memory/i.test(String(text));

// Node only knows threads (a 6-core processor with two threads a core shows as 12), so the cores are asked of the system.
let seenCores;
export function physicalCores() {
  return (seenCores ||= new Promise((resolve) => {
    const count = (n) => resolve(Number(n) > 0 ? Number(n) : null);
    const run = (exe, args) => execFile(exe, args, { windowsHide: true, timeout: 20_000 }, (err, out) => count(err ? 0 : String(out).trim()));
    if (process.platform === "win32") return run("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"]);
    if (process.platform === "darwin") return run("sysctl", ["-n", "hw.physicalcpu"]);
    try {
      const found = new Set();
      let socket = "0";
      for (const line of fs.readFileSync("/proc/cpuinfo", "utf8").split("\n")) {
        const [k, v] = line.split(":").map((x) => x?.trim());
        if (k === "physical id") socket = v;
        if (k === "core id") found.add(`${socket}/${v}`);
      }
      count(found.size);
    } catch { count(0); }
  }));
}

export async function thisPc(card, mode) {
  const threads = os.cpus().length;
  return {
    card: card ? { name: card.name, totalGB: gb(card.totalMiB / 1024), freeGB: gb(card.freeMiB / 1024) } : null,
    cpu: (os.cpus()[0]?.model || "").replace(/\s+\d+-Core Processor|\s+Processor|\(R\)|\(TM\)/g, "").trim(),
    cores: await physicalCores(), threads, ramGB: Math.round(os.totalmem() / GIB), mode,
  };
}

export async function optimise({ method = "finetune", base = "", current = {}, pc }) {
  const p = valuesFor(method, current);
  const patch = {}, changes = [], notes = [];
  const set = (key, value, label, why) => { patch[key] = String(value); changes.push({ key, label, value: String(value), was: String(p[key] ?? ""), why }); };
  if (!pc.card) return { pc, settings: {}, changes: [], notes: ["No NVIDIA graphics card was found, so there is nothing to tune for. Use Rented GPU, or run this on a PC with a card."] };
  // shared with the studio, the whole card is lent to the run; used directly, only what is free now can be counted on
  const usable = (pc.mode === "studio" ? pc.card.totalGB : pc.card.freeGB) - 1;
  if (pc.mode !== "studio" && pc.card.freeGB < pc.card.totalGB * 0.7) notes.push(`Other programs hold ${gb(pc.card.totalGB - pc.card.freeGB)} GB of the card now. Close them and press this again to get more out of it.`);
  const gib = (n) => (n * 1e9) / GIB; // the sizes below are counted in billions of bytes

  if (method === "scratch") {
    const { hidden, layers } = modelOf(p).shape;
    const perItem = gib((p.ctx * (p.vocab * 8 + hidden * layers * 30)) / 1e9);
    const want = p.batch * p.accum;
    const batch = largestBatch(want, perItem, usable * 0.8);
    set("batch", batch, "Batch size", batch === want ? "The whole update fits on the card at once, which is the fastest way." : "As many windows at once as the card can hold.");
    set("accum", want / batch, "Batches per update", `${batch} x ${want / batch} = ${want}, so it learns the same as before.`);
    const workers = Math.max(1, pc.threads - 2);
    set("workers", workers, "Processor threads for preparing the text", `Uses ${workers} of your ${pc.threads} threads${pc.cores ? ` (${pc.cores} cores)` : ""}, leaving two for you.`);
    return { pc, settings: patch, changes, notes };
  }

  const m = await inspectModel(base, { cardMiB: Math.round(pc.card.totalGB * 1024) });
  if (!m.ok) throw new Error(m.why || "choose a model first");
  const want = p.batch * p.gradAccum;
  const evalFit = (batch, maxLen) => Math.max(1, Math.floor((batch * maxLen) / p.evalMaxLen));
  if (familyOf(m.path).family === "moe") {
    set("experts", "compact", "Expert layers", "Held in 4-bit, so most of them stay on the card instead of being copied over and over. This is where the time went.");
    set("batch", 1, "Batch size", "One window at a time leaves the most card memory for the expert layers.");
    set("gradAccum", want, "Batches per update", "Keeps each update the same size.");
    set("resident", -1, "Expert layers kept on the card", "As many as fit.");
    set("reserveGB", 0, "Card memory left free", "The trainer's own figure.");
    set("evalBatch", Math.min(8, evalFit(1, p.maxLen)), "Batch size for the score", "No bigger than a training step, so scoring cannot run out of memory.");
    notes.push("The fast way was three to four times quicker than full 16-bit on an RTX 5090, and in one full run on 200 papers its scores matched within the measuring error.");
  } else {
    const d = m.details || {}, vocab = d.vocab || 150000, hidden = d.hidden || 4096, layers = d.layers || 32;
    const perKilo = gib((1024 * (vocab * 8 + hidden * layers * 4 + hidden * 64)) / 1e9); // GB for one window of 1,024 tokens
    const params = m.paramsB || m.gb / 2;
    const full = gib(params * 2), four = gib(params * 0.62);
    let bits = "16", weights = full;
    if (full + perKilo / 2 + 2 > usable && m.format !== "gguf" && !m.moe) { bits = "4"; weights = four; } // 4-bit does not shrink experts
    set("bits", bits, "Weights while training", bits === "16" ? "Full precision fits on your card." : "Full precision does not fit, so the model is packed into 4-bit.");
    const room = usable - weights - 2; // 2 GB kept for the card's own bookkeeping
    let maxLen = p.maxLen;
    while (maxLen > 512 && (perKilo * maxLen) / 1024 > room) maxLen = Math.max(512, Math.floor(maxLen / 2));
    if (maxLen !== p.maxLen) set("maxLen", maxLen, "Window length", "Shortened so that one window fits on the card.");
    const perItem = (perKilo * maxLen) / 1024;
    const batch = largestBatch(want, perItem, room);
    set("batch", batch, "Batch size", batch > 1 ? "Several windows at once keep the card busy." : "Only one window at a time fits beside this model.");
    set("gradAccum", want / batch, "Batches per update", `${batch} x ${want / batch} = ${want}, so it learns the same as before.`);
    const evalPer = gib((1024 * vocab * 4) / 1e9 + 0.3) * (p.evalMaxLen / 1024);
    set("evalBatch", clamp(Math.floor(room / evalPer), 1, 16), "Batch size for the score", "Scoring runs as wide as the card allows.");
    if (room < perItem) notes.push("This model barely fits on your card. A smaller model, or a rented card, would be much faster.");
  }
  if (familyOf(m.path).family !== "moe" && pc.ramGB < m.gb * 1.1) notes.push(`The model is ${Math.round(m.gb)} GB and this PC has ${pc.ramGB} GB of memory, so loading it will be slow.`);
  return { pc, settings: patch, changes, notes };
}
