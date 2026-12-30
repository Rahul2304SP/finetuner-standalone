// TASK-271 Part D: the recipes. A recipe turns a planned job into exact commands (never run by this file), parses the trainer's output
// and says where the result goes. Everything here is pure: paths come from env overrides, existence checks are injected, nothing spawns.
//   recipe.detect(env, exists)        -> { installed, trainer, missing[] }
//   recipe.defaults(summary, model)   -> settings          recipe.estimate(summary, settings, model) -> { minutes, text }
//   recipe.prepare(job, rt)           -> steps[] (CPU, outside the lease: mkdir/copy/write/spawn/onetrainer-config)
//   recipe.commands(job, rt)          -> [{ label, exe, args, cwd, env, weight }] (ONE gpu.submit runs them in order)
//   recipe.parse(line, cmd, state)    -> { stage?, step?, total?, frac?, loss?, etaS? } | null   (an unparsed line stays in the log only)
//   recipe.install(job, rt)           -> steps[] (after the lease ends)
// job: { id, name, trigger, kind, model: { id, name, path, files:[{path,role}], basePath, family, paramsB }, data: { items, summary }, settings, dirs: { root, data, work, out } }
// rt : { exists(path), freeVramMiB, now() }
import path from "node:path";
import { fileURLToPath } from "node:url";

const W = path.win32;
const HERE = path.dirname(fileURLToPath(import.meta.url));
export const PY_DIR = path.join(HERE, "py");

// Every musubi-tuner script and flag lives in this one table, so a fix after `--help` is one line.
export const MUSUBI = {
  krea2: {
    cacheLatents: "src/musubi_tuner/krea2_cache_latents.py",
    cacheText: "src/musubi_tuner/krea2_cache_text_encoder_outputs.py",
    train: "src/musubi_tuner/krea2_train_network.py",
    network: "networks.lora_krea2",
    cacheTextBatch: 4,
    // live smoke 26-Nov: musubi refuses to train without an attention backend (--sdpa is torch's own), and the script's OWN --mixed_precision defaults to "no" (fp32): both as in docs/krea2.md's command, with its timestep and loader flags
    trainFlags: [["--sdpa"], ["--mixed_precision", "bf16"], ["--timestep_sampling", "shift"], ["--weighting_scheme", "none"], ["--optimizer_type", "adamw8bit"], ["--gradient_checkpointing"], ["--discrete_flow_shift", "2.5"], ["--fp8_base"], ["--fp8_scaled"], ["--max_data_loader_n_workers", "2"], ["--persistent_data_loader_workers"]],
    launch: ["-m", "accelerate.commands.launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16"],
  },
  wan: {
    cacheLatents: "src/musubi_tuner/wan_cache_latents.py",
    cacheText: "src/musubi_tuner/wan_cache_text_encoder_outputs.py",
    train: "src/musubi_tuner/wan_train_network.py",
    task: "i2v-A14B",
    network: "networks.lora_wan",
    cacheTextBatch: 16,
    trainFlags: [["--sdpa"], ["--mixed_precision", "bf16"] /* live smoke 26-Nov: the script's own default is fp32 (docs/wan.md passes it) */, ["--optimizer_type", "adamw8bit"], ["--gradient_checkpointing"], ["--fp8_base"], ["--timestep_sampling", "shift"], ["--discrete_flow_shift", "3.0"], ["--preserve_distribution_shape"], ["--max_data_loader_n_workers", "2"], ["--persistent_data_loader_workers"]],
    low: { min: 0, max: 900, suffix: "_low_noise" },
    high: { min: 900, max: 1000, suffix: "_high_noise" },
    launch: ["-m", "accelerate.commands.launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16"],
  },
};
const flat = (pairs) => pairs.flatMap(([k, v]) => (v === undefined ? [k] : [k, String(v)]));

// training code never calls the web (decision 4): everything offline, nothing phones home
export const OFFLINE_ENV = Object.freeze({ HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", HF_DATASETS_OFFLINE: "1", WANDB_DISABLED: "true", WANDB_MODE: "disabled", DO_NOT_TRACK: "1", PYTHONIOENCODING: "utf-8", PYTHONUNBUFFERED: "1", TOKENIZERS_PARALLELISM: "false" });

export const KIND_EXT = {
  images: ["png", "jpg", "jpeg", "webp", "bmp"], videos: ["mp4", "mov", "mkv", "webm", "avi"], audio: ["wav", "mp3", "flac", "m4a", "ogg"],
  documents: ["txt", "md", "pdf", "docx", "html", "rtf"], chat: ["jsonl"],
};

// ---------------------------------------------------------------- paths
export function trainerPaths(env = process.env, roots = {}) {
  const e = (k, d) => (env[k] && String(env[k]).trim()) || d;
  const imageDir = roots.image || "models/image", videoDir = roots.video || "models/video", audioDir = roots.audio || "models/audio", llmDir = roots.llm || "models/llm";
  const musubi = e("AGENT_MUSUBI_DIR", "tools/musubi-tuner");
  const oneTrainer = e("AGENT_ONETRAINER_DIR", "tools/OneTrainer");
  const ace = e("AGENT_ACESTEP_TRAIN_DIR", W.join(audioDir, "ACE-Step-1.5"));
  const llamaCpp = e("AGENT_LLAMACPP_CONVERT_DIR", "tools/llama.cpp");
  return {
    imageDir, videoDir, audioDir, llmDir,
    py: e("AGENT_FINETUNE_PYTHON", "python"),
    musubi, musubiPy: W.join(musubi, "venv", "Scripts", "python.exe"), musubiHfHome: W.join(musubi, "hf-cache"), // the tokenizers musubi reads by Hub id (Krea 2: Qwen/Qwen3-VL-4B-Instruct) are cached here once
    kreaTokenizer: W.join(musubi, "hf-cache", "hub", "models--Qwen--Qwen3-VL-4B-Instruct"), wanTokenizer: W.join(musubi, "hf-cache", "hub", "models--Wan-AI--Wan2.1-T2V-14B"), // Wan reads its umt5 tokenizer as Wan-AI/Wan2.1-T2V-14B, subfolder google/umt5-xxl (smoke 26-Nov: "caching text failed" offline)
    oneTrainer, oneTrainerPy: W.join(oneTrainer, "venv", "Scripts", "python.exe"), oneTrainerScript: W.join(oneTrainer, "scripts", "train.py"), sdxlPreset: W.join(oneTrainer, "training_presets", "#sdxl 1.0 LoRA.json"),
    ace, acePy: W.join(ace, "repo", ".venv", "Scripts", "python.exe"), aceTrain: W.join(ace, "repo", "train.py"), aceRepo: W.join(ace, "repo"),
    llamaCpp, llamaConvert: W.join(llamaCpp, "convert_hf_to_gguf.py"), quantize: e("AGENT_LLAMA_QUANTIZE", "llama-quantize"),
    kreaTE: W.join(imageDir, "text_encoders", "qwen3vl_4b_bf16.safetensors"), kreaVae: W.join(imageDir, "vae", "qwen_image_vae.safetensors"),
    wanT5: W.join(videoDir, "Trainable Weights", "Wan", "umt5-xxl-enc-bf16.safetensors"), wanVae: W.join(imageDir, "vae", "Wan2_1_VAE_bf16.safetensors"),
    loras: W.join(imageDir, "loras"), finetunes: W.join(llmDir, "Finetunes"),
    ffmpeg: roots.ffmpeg || null,
  };
}

const detectFiles = (name, list) => async (env, exists, roots) => {
  const p = trainerPaths(env, roots);
  const need = list(p);
  const missing = [];
  for (const f of need) if (!(await exists(f))) missing.push(f);
  return { installed: missing.length === 0, trainer: name, missing };
};

// ---------------------------------------------------------------- shared helpers
const slug = (s, fallback = "finetune") => String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || fallback;
export const slugName = slug;
const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const fwd = (p) => String(p).replace(/\\/g, "/");
const minutesText = (m) => (m == null ? "a time that is measured once it starts" : m < 2 ? "about a minute" : m < 90 ? `about ${Math.round(m / 5) * 5 || 5} minutes` : `about ${(m / 60).toFixed(1)} hours`);
// musubi's in-between saves (<name><suffix>-000048.safetensors, every few epochs: 4 x 470 MB for Krea, 6 x 614 MB for Wan in the 26-Nov
// tests) are removed once the final is installed; a cancelled or failed job never reaches install, so it keeps them
const escRe = (s) => String(s).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
export const inBetweenSaves = (job, suffixes) => ({ type: "remove-saves", label: "removing the in-between saves", dir: job.dirs.out, match: `^${escRe(job.name)}(?:${suffixes.map(escRe).join("|")})-\\d{6}\\.safetensors$` });
export const baseOf = (model) => model?.trainWith?.path || model?.basePath || model?.path || null;
// A fine-tuned chat model's file carries its base model's name (hmrcq-Qwen3.5-9B-Q4_K_M.gguf): the studio picks a model's sampling by
// its path (agent.mjs SAMPLING_PROFILES, /qwen3\.[5-9]/i), and "hmrcq-Q4_K_M.gguf" got the near-greedy defaults Qwen warns loop (26-Nov).
// The base name loses its quant suffix (Qwen3.5-9B-UD-Q4_K_XL -> Qwen3.5-9B); a name that already holds it is left alone.
export const baseTag = (model) => String(model?.name || "").split(/[\\/]/).pop().replace(/\.gguf$/i, "")
  .replace(/[-_.](?:i1[-_.])?(?:UD[-_.])?(?:I?Q\d[A-Za-z0-9_]*|F16|BF16|F32|FP8[A-Za-z0-9_]*|MXFP4)$/i, "").replace(/[^A-Za-z0-9.]+/g, "-").replace(/^[-.]+|[-.]+$/g, "").slice(0, 40);
export const ggufStem = (job) => { const t = baseTag(job.model); return t && !String(job.name).toLowerCase().includes(t.toLowerCase()) ? `${job.name}-${t}` : String(job.name); };
const itemsOf = (job, kind) => (job.data?.items || []).filter((i) => i.kind === kind);
const ext = (n) => W.extname(n).toLowerCase();
const stem = (n) => W.basename(n, W.extname(n));

// numbered, collision-free file names inside the job's data folder
function numbered(items, outDir) {
  return items.map((it, i) => ({ ...it, to: W.join(outDir, `${String(i + 1).padStart(4, "0")}${ext(it.name)}`), n: String(i + 1).padStart(4, "0") }));
}
const captionOf = (job, it) => `photo of ${job.trigger}`;
// the file's caption: the batch's answer (the owner's typed or sidecar text, or the helper's) when the plan carries one, else a paired .txt, else the trigger-only fallback
const captionStep = (job, it, to) => (typeof it.captionText === "string" && it.captionText.trim() ? { type: "write", path: to, text: it.captionText } : typeof it.captionText === "string" ? { type: "write", path: to, text: captionOf(job, it) } : it.caption ? { type: "copy", from: it.caption, to } : { type: "write", path: to, text: captionOf(job, it) });

// parser: one tqdm-or-JSON line -> progress facts (both streams, split on \r and \n by the runner)
const TQDM = /(\d+)\s*\/\s*(\d+)\s*\[(?:(\d+:)?\d+:\d+)?(?:<((?:\d+:)?\d+:\d+))?/;
const etaSeconds = (t) => (t ? t.split(":").map(Number).reduce((a, b) => a * 60 + b, 0) : null);
export function parseTrainerLine(line, cmd = {}, state = {}) {
  const s = String(line).trim();
  if (!s) return null;
  if (s.startsWith("{")) {
    try {
      const j = JSON.parse(s);
      if (j && typeof j === "object" && !j.result) {
        const out = {};
        if (typeof j.stage === "string") out.stage = j.stage;
        if (Number.isFinite(j.step)) out.step = j.step;
        const total = j.of ?? j.total; if (Number.isFinite(total)) out.total = total;
        if (Number.isFinite(j.loss)) out.loss = j.loss;
        if (Number.isFinite(j.eta_s)) out.etaS = j.eta_s;
        if (Number.isFinite(j.progress)) out.frac = clamp(j.progress / 100, 0, 1);
        else if (out.step != null && out.total) out.frac = clamp(out.step / out.total, 0, 1);
        return Object.keys(out).length ? out : null;
      }
      if (j?.result) return { stage: j.result.ok === false ? "failed" : "finished", result: j.result };
    } catch { /* not ours */ }
    return null;
  }
  const save = /^(?:Saving|saving)\s+(.+)$/.exec(s);
  if (save) return { stage: "saving" };
  const loss = /(?:avr_loss|smooth loss|loss)=([0-9.]+(?:e[+-]?\d+)?)/i.exec(s);
  const bar = TQDM.exec(s);
  if (!bar) return loss ? { loss: Number(loss[1]) } : null;
  // a bar for reading or writing weights is not training: musubi's "Loading <dit>.safetensors: 12/1095" (Wan) and "1/430" (Krea),
  // transformers' "Loading weights" and "Writing model shards" (smokes 26-Nov). Counted as steps they ran the bar to the end before the
  // first real step, so it sat at 60% then 99% through training. They name the stage only; the command's own steps move the bar.
  const label = /^([^|:]{1,120}?):\s*\d+%\|/.exec(s)?.[1]?.trim() || "";
  if (/^(loading|load|writing|saving|reading|moving|fetching|downloading|converting)\b/i.test(label)) {
    const what = /^writ|^sav/i.test(label) ? "writing the model" : "loading the model";
    return { stage: cmd?.label ? `${cmd.label}: ${what}` : what };
  }
  const step = Number(bar[1]), total = Number(bar[2]);
  const out = { step, total, etaS: etaSeconds(bar[4]) };
  if (loss) out.loss = Number(loss[1]);
  if (/^epoch\b/i.test(s)) { state.epoch = step; state.epochs = total; return { ...out, frac: clamp(step / Math.max(1, total), 0, 1), epochBar: true }; }
  if (/^step\b/i.test(s)) { // OneTrainer: step bar inside an epoch
    const e = state.epoch || 0, es = state.epochs || 1;
    return { ...out, frac: clamp((e + step / Math.max(1, total)) / es, 0, 1) };
  }
  return { ...out, frac: clamp(step / Math.max(1, total), 0, 1) };
}

// ---------------------------------------------------------------- D1 text LoRA
const llmRecipe = {
  id: "llm-lora", kind: "text", label: "Text LoRA (continued training on your documents, or supervised replies)", trainerName: "the Model Factory training environment (transformers + peft)",
  dataKinds: ["documents", "chat"], limits: { maxParamsB: 40 }, maxMinutes: 720, ramGB: 24, vramFor: (model) => ((model?.paramsB || 0) <= 10.5 ? 25000 : 21000),
  ranges: { epochs: [1, 20], lr: [1e-6, 1e-3], rank: [4, 128], maxLen: [256, 8192], batch: [1, 16], gradAccum: [1, 64], chunkChars: [500, 12000] },
  detect: (env, exists, roots) => detectFiles("the Model Factory training environment (transformers + peft)", (p) => [p.py, W.join(PY_DIR, "train_llm.py"), W.join(PY_DIR, "install_llm.py"), p.llamaConvert, p.quantize])(env, exists, roots),
  defaults: (summary, model) => ({ epochs: summary?.chatRows ? 3 : 2, lr: 2e-4, rank: 16, maxLen: 2048, batch: 1, gradAccum: 8, chunkChars: 3000, bits: (model?.paramsB || 0) <= 10.5 ? 16 : 4, seed: 13 }),
  estimate: (summary, settings, model) => {
    const chars = (summary?.characters || 0) + (summary?.chatRows || 0) * 900;
    const tokens = (chars / 3.6) * (settings.epochs || 1);
    const perSec = (model?.paramsB || 9) <= 10.5 ? 250 : 120; // rough: the real figure comes from the first 10 steps (slow reference kernels without flash-linear-attention)
    const minutes = Math.max(3, Math.round(tokens / perSec / 60)) + 8; // load + merge + export
    return { minutes, text: minutesText(minutes), rough: true, basis: "a rough guess; the real time is measured from the first 10 steps" };
  },
  prepare: (job) => {
    const files = (job.data.items || []).filter((i) => i.kind === "documents" || i.kind === "chat").map((i) => ({ path: i.path, name: i.name, kind: i.kind }));
    return [
      { type: "write", path: W.join(job.dirs.data, "inputs.json"), text: JSON.stringify({ files, chunkChars: job.settings.chunkChars }, null, 1) },
      { type: "spawn", label: "reading the documents", exe: trainerPaths(job.env, job.roots).py, args: [W.join(PY_DIR, "prepare_text.py"), "--inputs", W.join(job.dirs.data, "inputs.json"), "--out", W.join(job.dirs.data, "train.jsonl"), "--chunk-chars", String(job.settings.chunkChars)], cwd: job.dirs.work, env: { ...OFFLINE_ENV, CUDA_VISIBLE_DEVICES: "" } },
    ];
  },
  commands: (job) => {
    const p = trainerPaths(job.env, job.roots), s = job.settings;
    return [{
      label: "training", weight: 1, exe: p.py, cwd: job.dirs.work, env: { ...OFFLINE_ENV },
      args: [W.join(PY_DIR, "train_llm.py"), "--base", baseOf(job.model), "--train", W.join(job.dirs.data, "train.jsonl"), "--out", job.dirs.work, "--bits", String(s.bits), "--epochs", String(s.epochs), "--lr", String(s.lr), "--rank", String(s.rank), "--max-len", String(s.maxLen), "--batch", String(s.batch), "--grad-accum", String(s.gradAccum), "--seed", String(s.seed)],
    }];
  },
  parse: parseTrainerLine,
  install: (job) => {
    const p = trainerPaths(job.env, job.roots);
    const outDir = W.join(p.finetunes, job.name), stem = ggufStem(job);
    return [ // no mkdir: install_llm.py makes the folder only when a file that loads moves in, so a failed install leaves nothing in the model menu
      { type: "spawn", label: "merging and exporting the chat model", exe: p.py, cwd: job.dirs.work, env: { ...OFFLINE_ENV, CUDA_VISIBLE_DEVICES: "" }, weight: 1,
        args: [W.join(PY_DIR, "install_llm.py"), "--base", baseOf(job.model), "--adapter", W.join(job.dirs.work, "adapter"), "--out", outDir, "--name", stem, "--quant", "Q4_K_M", "--llama-cpp", p.llamaCpp, "--quantize", p.quantize, "--work", job.dirs.work] },
      { type: "write", path: W.join(outDir, "card.json"), text: JSON.stringify(cardOf(job, { gguf: W.join(outDir, `${stem}-Q4_K_M.gguf`) }), null, 1) },
    ];
  },
  targets: (job) => [W.join(trainerPaths(job.env, job.roots).finetunes, job.name)], // the whole folder: an older model of that name keeps its file and card
  results: (job) => { const p = trainerPaths(job.env, job.roots), stem = ggufStem(job); const f = W.join(p.finetunes, job.name, `${stem}-Q4_K_M.gguf`); return { files: [f], howToUse: `Pick "${stem}" in the model menu (the chat model list shows the new file in ${W.join(p.finetunes, job.name)}).` }; },
};

// ---------------------------------------------------------------- D2 SDXL LoRA (OneTrainer)
const IMAGE_BATCH = 1;
const sdxlRecipe = {
  id: "sdxl-lora", kind: "image", label: "SDXL LoRA (OneTrainer)", trainerName: "OneTrainer", dataKinds: ["images"], limits: {}, maxMinutes: 360, ramGB: 24, vramFor: () => 22000,
  ranges: { targetSteps: [100, 20000], lr: [1e-6, 1e-2], rank: [4, 128], resolution: [512, 1536], batch: [1, 8] },
  detect: detectFiles("OneTrainer", (p) => [p.oneTrainerPy, p.oneTrainerScript, p.sdxlPreset]),
  defaults: () => ({ targetSteps: 1500, lr: 3e-4, rank: 32, alpha: 16, resolution: 1024, batch: IMAGE_BATCH }),
  epochsFor: (images, s) => clamp(Math.ceil(s.targetSteps / Math.max(1, Math.ceil(images / s.batch))), 1, 400),
  estimate(summary, s) { const epochs = this.epochsFor(summary.images || 1, s); const steps = epochs * Math.ceil((summary.images || 1) / s.batch); const minutes = Math.round(steps * 1.6 / 60) + 6; return { minutes, text: minutesText(minutes), rough: true, basis: "a rough guess from about 1.6 s a step at 1024 px" }; },
  prepare(job) {
    const imgs = numbered(itemsOf(job, "images"), W.join(job.dirs.data, "images"));
    const steps = [{ type: "mkdir", path: W.join(job.dirs.data, "images") }];
    for (const it of imgs) {
      steps.push({ type: "copy", from: it.path, to: it.to });
      const capTo = W.join(job.dirs.data, "images", `${it.n}.txt`);
      steps.push(captionStep(job, it, capTo));
    }
    const epochs = this.epochsFor(imgs.length, job.settings);
    steps.push({ type: "onetrainer-config", preset: trainerPaths(job.env, job.roots).sdxlPreset, out: W.join(job.dirs.work, "onetrainer.json"), overlay: this.overlay(job, epochs) });
    return steps;
  },
  overlay(job, epochs) {
    const s = job.settings;
    return {
      model_type: "STABLE_DIFFUSION_XL_10_BASE", training_method: "LORA", base_model_name: baseOf(job.model),
      output_model_destination: W.join(job.dirs.out, `${job.name}.safetensors`), output_model_format: "SAFETENSORS",
      resolution: String(s.resolution), batch_size: s.batch, learning_rate: s.lr, epochs, lora_rank: s.rank, lora_alpha: s.alpha,
      workspace_dir: W.join(job.dirs.work, "workspace"), cache_dir: W.join(job.dirs.work, "cache"),
      concepts: [{ name: job.trigger, path: W.join(job.dirs.data, "images"), enabled: true, include_subdirectories: false }],
      backup_after: Math.max(1, Math.floor(epochs / 5)), backup_after_unit: "EPOCH", save_every: Math.max(1, Math.floor(epochs / 5)), save_every_unit: "EPOCH", samples: [],
    };
  },
  commands(job) {
    const p = trainerPaths(job.env, job.roots);
    return [{ label: "training", weight: 1, exe: p.oneTrainerPy, cwd: p.oneTrainer, env: { ...OFFLINE_ENV }, args: [W.join("scripts", "train.py"), "--config-path", W.join(job.dirs.work, "onetrainer.json")] }];
  },
  parse: parseTrainerLine,
  install(job) {
    const p = trainerPaths(job.env, job.roots);
    const from = W.join(job.dirs.out, `${job.name}.safetensors`), to = W.join(p.loras, `${job.name}.safetensors`);
    return [{ type: "mkdir", path: p.loras }, { type: "copy", from, to, refuseIfExists: true }, { type: "write", path: W.join(job.dirs.out, "card.json"), text: JSON.stringify(cardOf(job, { lora: to }), null, 1) }];
  },
  results: (job) => { const p = trainerPaths(job.env, job.roots); const f = W.join(p.loras, `${job.name}.safetensors`); return { files: [f], howToUse: `The LoRA ${job.name}.safetensors is in your LoRA folder (${p.loras}). Use the word "${job.trigger}" in the prompt.` }; },
};

// ---------------------------------------------------------------- D3 Krea 2 LoRA (musubi-tuner)
// Video clips train WHOLE (musubi frame_extraction "full", up to WAN_MAX_FRAMES = 5 s at 16 fps, the length Wan makes): musubi's own
// guide says "full" when each clip is one complete motion, which is what the owner trains (an expression, a squish, a wave). The old
// head windows [1, 25, 45] saw only the first 2.8 s (quality test 26-Nov: the squish happens at 1.5-4 s). One item per clip an epoch.
// 480x272: measured 26-Nov, 81 frames at 640x368 ran 44 s a step on the 5090 (240 steps an expert = ~6 h); motion LoRAs train at low
// resolution as a rule, and the start picture carries the look in image-to-video.
// A clip longer than 5 s trains on its first 5 s.
// What a musubi job (Krea 2, Wan 2.2) asks the lease for. The lease unloads the chat model for it either way, then refuses to start when
// less than this plus its 1536 MiB margin is free. 30000 left 86 MiB of slack on a clean card (31622 free, refuter F5), so a browser could
// stop a Start. The trainers size --blocks_to_swap from the memory that IS free after the unload (Wan used 14.8 GB at 25 blocks), so the
// lease only has to rule out a card that something else has filled.
export const MUSUBI_LEASE_NEED_MIB = 20000;
export const WAN_MAX_FRAMES = 81;
export const WAN_ITEMS_PER_CLIP = 1;
export const WAN_RES = [480, 272];
export const WAN_SEC_PER_STEP = 18;
const datasetToml = (job, { video = false } = {}) => {
  const cache = fwd(W.join(job.dirs.work, "cache"));
  if (!video) return `[general]\nresolution = [1024, 1024]\ncaption_extension = ".txt"\nbatch_size = 1\nenable_bucket = true\n\n[[datasets]]\nimage_directory = "${fwd(W.join(job.dirs.data, "images"))}"\ncache_directory = "${cache}"\nnum_repeats = 1\n`;
  return `[general]\nresolution = [${WAN_RES.join(", ")}]\ncaption_extension = ".txt"\nbatch_size = 1\nenable_bucket = true\nbucket_no_upscale = false\n\n[[datasets]]\nvideo_directory = "${fwd(W.join(job.dirs.data, "videos"))}"\ncache_directory = "${cache}"\nframe_extraction = "full"\nmax_frames = ${WAN_MAX_FRAMES}\n`;
};
export const blocksToSwapFor = (freeMiB, { fullFree, perBlockMiB, max }) => (!Number.isFinite(freeMiB) ? max : freeMiB >= fullFree ? 0 : clamp(Math.ceil((fullFree - freeMiB) / perBlockMiB), 1, max));
const strippedName = (src) => `${W.basename(src, W.extname(src))}-dit.safetensors`;
export const KREA_COPY_FLOOR_GB = 100; // the training copy is refused if it would leave the drive with less than this free

const krea2Recipe = {
  id: "krea2-lora", kind: "image", label: "Krea 2 LoRA (musubi-tuner)", trainerName: "musubi-tuner (Krea 2)", dataKinds: ["images"], limits: {}, maxMinutes: 480, ramGB: 40, vramFor: () => MUSUBI_LEASE_NEED_MIB,
  ranges: { targetSteps: [100, 20000], lr: [1e-6, 1e-2], rank: [4, 128] },
  detect: detectFiles("musubi-tuner (Krea 2)", (p) => [p.musubi, p.musubiPy, W.join(p.musubi, MUSUBI.krea2.train), p.kreaTE, p.kreaVae, p.kreaTokenizer]),
  defaults: () => ({ targetSteps: 1200, lr: 1e-4, rank: 32, alpha: 32 }),
  epochsFor: (images, s) => clamp(Math.ceil(s.targetSteps / Math.max(1, images)), 1, 300),
  estimate(summary, s) { const epochs = this.epochsFor(summary.images || 1, s); const steps = epochs * (summary.images || 1); const minutes = Math.round(steps * 4 / 60) + 6; return { minutes, text: minutesText(minutes), rough: true, basis: "about 4 s a step with 8-bit weights (measured 26-Nov: 1200 steps in 74 min), plus about 2 minutes to make the 26 GB training copy, which is deleted when the job ends" }; },
  prepare(job) {
    const p = trainerPaths(job.env, job.roots);
    const imgs = numbered(itemsOf(job, "images"), W.join(job.dirs.data, "images"));
    const steps = [{ type: "mkdir", path: W.join(job.dirs.data, "images") }, { type: "mkdir", path: W.join(job.dirs.work, "cache") }];
    for (const it of imgs) {
      steps.push({ type: "copy", from: it.path, to: it.to });
      const capTo = W.join(job.dirs.data, "images", `${it.n}.txt`);
      steps.push(captionStep(job, it, capTo));
    }
    steps.push({ type: "write", path: W.join(job.dirs.work, "dataset.toml"), text: datasetToml(job) });
    return steps;
  },
  // The Lustify file carries ComfyUI's prefix on every tensor name and musubi loads strict=True, so the job trains on a prefix-stripped
  // copy (~26 GB, ~80 s with the check). Owner 26-Nov: not kept between jobs. It is made in this job's work folder as the FIRST command
  // of the GPU time (one training job runs at a time, so only one copy ever exists; preparing runs for every job of a plan at once) and
  // the job runner deletes it when the job ends, whatever the ending (cleanup below).
  trainingCopy: (job) => W.join(job.dirs.work, strippedName(baseOf(job.model))),
  cleanup(job) { const c = this.trainingCopy(job); return [c, `${c}.part`, `${c}.meta.json`, `${c}.meta.json.tmp`]; }, // strip_prefix writes the note through a .tmp first
  commands(job, rt = {}) {
    const p = trainerPaths(job.env, job.roots), m = MUSUBI.krea2, s = job.settings;
    const imgs = itemsOf(job, "images").length, epochs = this.epochsFor(imgs, s), save = Math.max(1, Math.floor(epochs / 5));
    const toml = W.join(job.dirs.work, "dataset.toml"), dit = this.trainingCopy(job);
    const B = blocksToSwapFor(rt.freeVramMiB, { fullFree: 28672, perBlockMiB: 700, max: 26 });
    const env = { ...OFFLINE_ENV, HF_HOME: p.musubiHfHome }; // live smoke 26-Nov: musubi's Krea 2 text loader reads the Qwen3-VL-4B tokenizer from the Hub cache (no flag for a local dir); offline, so it must already be in musubi's OWN cache
    return [
      { label: "making the Krea 2 training copy (about 26 GB, deleted when the job ends)", weight: 0.03, exe: p.py, cwd: job.dirs.work, env: { ...OFFLINE_ENV, CUDA_VISIBLE_DEVICES: "" }, args: [W.join(PY_DIR, "strip_prefix.py"), "--src", baseOf(job.model), "--dst", dit, "--prefix", "model.diffusion_model.", "--verify", "--keep-free-gb", String(KREA_COPY_FLOOR_GB)] },
      { label: "caching picture latents", weight: 0.1, exe: p.musubiPy, cwd: p.musubi, env, args: [m.cacheLatents, "--dataset_config", toml, "--vae", p.kreaVae] },
      { label: "caching text", weight: 0.05, exe: p.musubiPy, cwd: p.musubi, env, args: [m.cacheText, "--dataset_config", toml, "--text_encoder", p.kreaTE, "--batch_size", String(m.cacheTextBatch)] },
      { label: "training", weight: 0.85, exe: p.musubiPy, cwd: p.musubi, env, blocksToSwap: B,
        args: [...m.launch, m.train, "--dit", dit, "--vae", p.kreaVae, "--text_encoder", p.kreaTE, "--dataset_config", toml, "--network_module", m.network, "--network_dim", String(s.rank), "--network_alpha", String(s.alpha), ...flat(m.trainFlags), "--learning_rate", String(s.lr), "--max_train_epochs", String(epochs), "--save_every_n_epochs", String(save), "--blocks_to_swap", String(B), "--output_dir", job.dirs.out, "--output_name", job.name] },
    ];
  },
  parse: parseTrainerLine,
  async install(job, rt = {}) {
    const p = trainerPaths(job.env, job.roots);
    const from = W.join(job.dirs.out, `${job.name}.safetensors`), to = W.join(p.loras, `${job.name}.safetensors`);
    // no ComfyUI conversion: the 26-Nov picture test loaded musubi's own file in ComfyUI with 0 keys dropped, while convert_lora.py's
    // "other" copy dropped 64 (quality-271\krea-results.json). The file musubi saves is the one to use.
    void rt;
    return [
      { type: "mkdir", path: p.loras }, { type: "copy", from, to, refuseIfExists: true },
      { type: "write", path: W.join(job.dirs.out, "card.json"), text: JSON.stringify(cardOf(job, { lora: to, note: "Trained on the Lustify file (the model the LoRA will be used with). Loads in ComfyUI as it is." }), null, 1) },
      inBetweenSaves(job, [""]),
    ];
  },
  results: (job) => { const p = trainerPaths(job.env, job.roots); const f = W.join(p.loras, `${job.name}.safetensors`); return { files: [f], howToUse: `The LoRA ${job.name}.safetensors is in your LoRA folder (${p.loras}). Load it on the Krea 2 model and use the word "${job.trigger}" in the prompt.` }; },
};

// ---------------------------------------------------------------- D4 Wan 2.2 I2V A14B LoRA (musubi-tuner), low noise then high noise
const wanDit = (model) => { const base = baseOf(model); const high = base.replace(/low_noise/i, "high_noise"); return { high, low: high.replace(/high_noise/i, "low_noise") }; };
// musubi's wan_train_network.py: fp16 DiT weights train only with fp16 mixed precision, bf16 weights only with bf16 (live smoke
// 26-Nov: "DiT weights are in fp16, mixed precision must be fp16 or no"; the Comfy Wan 2.2 files are fp16). The number format comes
// from the file header the registry read (of the trainable copy when there is one), else from the DiT file's name; bf16 otherwise.
export function ditPrecision(model, ditPath) {
  const d = String((model?.trainWith ? model.trainWith.dtype : model?.dtype) || "").toUpperCase();
  if (d === "F16") return "fp16";
  if (d === "BF16") return "bf16";
  const n = W.basename(String(ditPath || "")).toLowerCase();
  return /bf16/.test(n) ? "bf16" : /fp16/.test(n) ? "fp16" : "bf16";
}
const withPrecision = (args, prec) => args.map((a, i) => (i > 0 && args[i - 1] === "--mixed_precision" ? prec : a));
const wanRecipe = {
  id: "wan22-i2v-lora", kind: "video", label: "Wan 2.2 Image-to-Video 14B LoRA (musubi-tuner)", trainerName: "musubi-tuner (Wan 2.2)", dataKinds: ["videos"], imageIgnoredReason: "Wan 2.2 I2V 14B trains on video clips in this version",
  limits: {}, maxMinutes: 720, ramGB: 40, minFreeRamGB: 6, vramFor: () => MUSUBI_LEASE_NEED_MIB,
  ranges: { targetSteps: [50, 10000], lr: [1e-6, 1e-2], rank: [4, 128] },
  detect: detectFiles("musubi-tuner (Wan 2.2)", (p) => [p.musubi, p.musubiPy, W.join(p.musubi, MUSUBI.wan.train), p.wanT5, p.wanVae, p.wanTokenizer]),
  note: `Each clip trains on its first ${(WAN_MAX_FRAMES / 16).toFixed(0)} seconds (${WAN_MAX_FRAMES} frames at 16 fps) at ${WAN_RES.join("x")}: cut a longer clip into 5-second parts to use all of it.`,
  // 240 steps an expert: the 26-Nov video test (15 clips) gave a clear pass with it, ~2.5 h in all; 600 was ~6 h
  defaults: () => ({ targetSteps: 240, lr: 2e-4, rank: 32 }),
  epochsFor: (clips, s) => clamp(Math.ceil(s.targetSteps / Math.max(1, clips * WAN_ITEMS_PER_CLIP)), 1, 200),
  // measured 26-Nov on the 5090: 17.8-18.1 s a step (480x272, 81 frames, 25 blocks swapped); ~2 min caching, ~3-4 min loading each expert
  estimate(summary, s) { const epochs = this.epochsFor(summary.videos || 1, s); const steps = epochs * (summary.videos || 1) * WAN_ITEMS_PER_CLIP * 2; const minutes = Math.round(steps * WAN_SEC_PER_STEP / 60) + 10; return { minutes, text: minutesText(minutes), rough: false, basis: `measured: about ${WAN_SEC_PER_STEP} s a step on this PC, low noise first and then high noise (the real time is measured again from the first 10 steps)` }; },
  prepare(job) {
    const p = trainerPaths(job.env, job.roots);
    const vids = numbered(itemsOf(job, "videos"), W.join(job.dirs.data, "videos")).map((v) => ({ ...v, to: W.join(job.dirs.data, "videos", `${v.n}.mkv`) }));
    const steps = [{ type: "mkdir", path: W.join(job.dirs.data, "videos") }, { type: "mkdir", path: W.join(job.dirs.work, "cache") }];
    for (const v of vids) {
      steps.push({ type: "spawn", label: `re-encoding clip ${v.n} to 16 fps`, exe: p.ffmpeg || "ffmpeg", cwd: job.dirs.work, env: {}, args: ["-y", "-hide_banner", "-loglevel", "error", "-i", v.path, "-vf", "fps=16", "-an", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv420p", v.to] }); // lossless FFV1 in .mkv: the studio's ffmpeg is an LGPL build with no libx264 (smoke 26-Nov: "Unknown encoder"), and lossless adds no second round of compression; musubi's PyAV reads it
      const capTo = W.join(job.dirs.data, "videos", `${v.n}.txt`);
      steps.push(typeof v.captionText === "string" && v.captionText.trim() ? { type: "write", path: capTo, text: v.captionText } : typeof v.captionText !== "string" && v.caption ? { type: "copy", from: v.caption, to: capTo } : { type: "write", path: capTo, text: `a video of ${job.trigger}` });
    }
    steps.push({ type: "write", path: W.join(job.dirs.work, "dataset.toml"), text: datasetToml(job, { video: true }) });
    return steps;
  },
  commands(job, rt = {}) {
    const p = trainerPaths(job.env, job.roots), m = MUSUBI.wan, s = job.settings;
    const clips = itemsOf(job, "videos").length, epochs = this.epochsFor(clips, s), save = Math.max(1, Math.floor(epochs / 4));
    const toml = W.join(job.dirs.work, "dataset.toml"), dit = wanDit(job.model);
    // measured 26-Nov (5090, fp8 base, 832x480, up to 45 frames): with no swap the trainer needed ~39 GB (30.2 GB on the card + 8.7 GB
    // spilled into shared memory, where a step took minutes); an fp8 block of the 14B model is ~350 MiB; 39 of its 40 blocks can swap
    const B = blocksToSwapFor(rt.freeVramMiB, { fullFree: 40000, perBlockMiB: 350, max: 39 });
    const env = { ...OFFLINE_ENV, HF_HOME: p.musubiHfHome }; // musubi's own Hub cache, as for Krea 2
    const prec = ditPrecision(job.model, dit.low); // both the accelerate launcher's and the script's own --mixed_precision
    const train = (side, label) => ({ label, weight: 0.4, exe: p.musubiPy, cwd: p.musubi, env, blocksToSwap: B,
      args: withPrecision([...m.launch, m.train, "--task", m.task, "--dit", dit[side], "--vae", p.wanVae, "--t5", p.wanT5, "--dataset_config", toml, "--network_module", m.network, "--network_dim", String(s.rank), ...flat(m.trainFlags), "--learning_rate", String(s.lr), "--min_timestep", String(m[side].min), "--max_timestep", String(m[side].max), "--blocks_to_swap", String(B), "--max_train_epochs", String(epochs), "--save_every_n_epochs", String(save), "--seed", "42", "--output_dir", job.dirs.out, "--output_name", `${job.name}${m[side].suffix}`], prec) });
    return [
      { label: "caching video latents", weight: 0.12, exe: p.musubiPy, cwd: p.musubi, env, args: [m.cacheLatents, "--dataset_config", toml, "--vae", p.wanVae, "--i2v"] },
      { label: "caching text", weight: 0.08, exe: p.musubiPy, cwd: p.musubi, env, args: [m.cacheText, "--dataset_config", toml, "--t5", p.wanT5, "--batch_size", String(m.cacheTextBatch)] },
      train("low", "training the low-noise expert"), train("high", "training the high-noise expert"),
    ];
  },
  parse: parseTrainerLine,
  install(job) {
    const p = trainerPaths(job.env, job.roots), out = [];
    const steps = [{ type: "mkdir", path: p.loras }];
    for (const side of ["low", "high"]) { const name = `${job.name}${MUSUBI.wan[side].suffix}.safetensors`; steps.push({ type: "copy", from: W.join(job.dirs.out, name), to: W.join(p.loras, name), refuseIfExists: true }); out.push(W.join(p.loras, name)); }
    steps.push({ type: "write", path: W.join(job.dirs.out, "card.json"), text: JSON.stringify(cardOf(job, { loras: out }), null, 1) });
    steps.push(inBetweenSaves(job, [MUSUBI.wan.low.suffix, MUSUBI.wan.high.suffix]));
    return steps;
  },
  results: (job) => { const p = trainerPaths(job.env, job.roots); return { files: ["_low_noise", "_high_noise"].map((x) => W.join(p.loras, `${job.name}${x}.safetensors`)), howToUse: `Two LoRAs are in your LoRA folder (${p.loras}): ${job.name}_low_noise.safetensors and ${job.name}_high_noise.safetensors. Load the low one on the low-noise model and the high one on the high-noise model.` }; },
};

// ---------------------------------------------------------------- D5 ACE-Step LoRA
export const aceVariantOf = (modelPath) => { const dir = W.basename(modelPath); const v = dir.replace(/^acestep-v15-/, ""); return { variant: dir, base: v.replace(/-/g, "_") }; };
const aceRecipe = {
  id: "ace-lora", kind: "audio", label: "ACE-Step LoRA", trainerName: "the ACE-Step trainer", dataKinds: ["audio"], limits: {}, maxMinutes: 600, ramGB: 24, vramFor: () => 24000,
  note: "LoRAs of this model gave no audible likeness in our voice tests (9-Nov); it can still learn a style.",
  ranges: { epochs: [10, 2000], lr: [1e-6, 1e-2], rank: [4, 256] },
  detect: detectFiles("the ACE-Step trainer", (p) => [p.acePy, p.aceTrain]),
  defaults: (summary) => ({ epochs: (summary?.audio || 1) < 10 ? 300 : 100, lr: 1e-4, rank: 64, alpha: 128, batch: 1, gradAccum: 4 }),
  estimate(summary, s) { const minutes = Math.round((summary.audio || 1) * s.epochs * 2.8 / 60) + 15; return { minutes, text: minutesText(minutes), rough: true, basis: "a rough guess from about 2.8 s per file per epoch" }; },
  // the ACE trainer wants its data under its own folder, which already holds the owner's hand-made sets (datasets\draco, rxhul): every
  // folder this job makes carries the job's id, and each is refused if it is already there (refuter F1, 27-Nov: a dropped folder named
  // "Draco" would have overwritten datasets\draco\dataset.json and trained on the old files with the new)
  dirsOf(job) { const p = trainerPaths(job.env, job.roots), tag = `${job.name}-${String(job.id || "").replace(/^ft-/, "")}`.replace(/-$/, ""); return { ds: W.join(p.ace, "datasets", tag), tensors: W.join(p.ace, "datasets", `${tag}_tensors`), lora: W.join(p.ace, "lora", tag) }; },
  prepare(job) {
    const d = this.dirsOf(job), a = numbered(itemsOf(job, "audio"), d.ds);
    const steps = [{ type: "mkdir", path: d.ds, refuseIfExists: true }, { type: "refuse-if-exists", paths: [d.tensors, d.lora] }];
    const samples = [];
    for (const it of a) {
      steps.push({ type: "copy", from: it.path, to: it.to });
      samples.push({ filename: W.basename(it.to), audio_path: it.to, caption: `${job.trigger}, music`, lyrics: "" });
    }
    steps.push({ type: "write", path: W.join(d.ds, "dataset.json"), text: JSON.stringify({ metadata: { custom_tag: job.trigger, tag_position: "prepend", genre_ratio: 0 }, samples }, null, 1) });
    return steps;
  },
  commands(job) {
    const p = trainerPaths(job.env, job.roots), d = this.dirsOf(job), s = job.settings, v = aceVariantOf(job.model.path);
    const checkpoints = W.dirname(job.model.path);
    const common = ["--checkpoint-dir", checkpoints, "--model-variant", v.variant, "--base-model", v.base];
    const env = { ...OFFLINE_ENV, PYTHONPATH: p.aceRepo };
    return [
      { label: "preparing the audio", weight: 0.1, exe: p.acePy, cwd: p.ace, env, args: [p.aceTrain, "--yes", "fixed", ...common, "--preprocess", "--audio-dir", d.ds, "--dataset-json", W.join(d.ds, "dataset.json"), "--tensor-output", d.tensors, "--dataset-dir", d.tensors, "--output-dir", d.lora] },
      { label: "training", weight: 0.9, exe: p.acePy, cwd: p.ace, env, args: [p.aceTrain, "--yes", "fixed", ...common, "--dataset-dir", d.tensors, "--output-dir", d.lora, "--epochs", String(s.epochs), "--save-every", String(Math.max(5, Math.floor(s.epochs / 10))), "--lr", String(s.lr), "--rank", String(s.rank), "--alpha", String(s.alpha), "--batch-size", String(s.batch), "--gradient-accumulation", String(s.gradAccum)] },
    ];
  },
  parse(line, cmd, state) {
    const s = String(line);
    const ep = /Epoch\s+(\d+)\s*\/\s*(\d+)/i.exec(s), loss = /loss[=: ]+([0-9.]+)/i.exec(s);
    if (!ep) return parseTrainerLine(line, cmd, state) || (loss ? { loss: Number(loss[1]) } : null);
    const out = {};
    if (ep) { out.step = Number(ep[1]); out.total = Number(ep[2]); out.frac = clamp(out.step / Math.max(1, out.total), 0, 1); }
    if (loss) out.loss = Number(loss[1]);
    return out;
  },
  install(job) {
    const d = this.dirsOf(job);
    return [{ type: "write", path: W.join(d.lora, "card.json"), text: JSON.stringify(cardOf(job, { lora: W.join(d.lora, "final"), note: this.note }), null, 1) }];
  },
  // nothing for the job runner to check before install: the ACE trainer itself writes the result into this job's own lora folder (made new
  // per job and refused at Start if present), and the install copies nothing. Checking results() here failed every good ACE job (refuter round 2).
  targets: () => [],
  results(job) { const d = this.dirsOf(job); return { files: [W.join(d.lora, "final", "adapter_model.safetensors")], howToUse: `The ACE-Step LoRA is in ${d.lora} (final and checkpoints folders). ${this.note}` }; },
};

function cardOf(job, extra = {}) {
  const sum = job.data?.summary || {};
  return { name: job.name, base: job.model?.name, baseFamily: job.model?.family, recipe: job.recipeId, trigger: job.trigger, data: sum, settings: job.settings, trainedAt: new Date(job.finishedAt || Date.now()).toISOString(), ...extra };
}

export const ALL_RECIPES = [llmRecipe, sdxlRecipe, krea2Recipe, wanRecipe, aceRecipe];

// settings from the page: only known keys, clamped to the recipe's ranges; anything else is dropped
export function normalizeSettings(recipe, given = {}, defaults = {}) {
  const out = { ...defaults };
  for (const [k, v] of Object.entries(given || {})) {
    if (!(k in defaults)) continue;
    const n = Number(v);
    if (!Number.isFinite(n)) continue;
    const r = recipe.ranges?.[k];
    out[k] = r ? clamp(n, r[0], r[1]) : n;
  }
  return out;
}

// A recipe bound to one env and one set of roots: its functions see them as job.env and job.roots (never stored in a job record).
export function createRecipes({ env = process.env, roots = {} } = {}) {
  const bind = (r) => {
    const w = Object.create(r);
    w.detect = (e = env, exists) => r.detect(e, exists, roots);
    for (const fn of ["prepare", "commands", "install", "results"]) if (typeof r[fn] === "function") w[fn] = (job, rt) => r[fn].call(w, { ...job, env, roots }, rt);
    return w;
  };
  const bound = new Map(ALL_RECIPES.map((r) => [r.id, bind(r)]));
  return { get: (id) => bound.get(id) || null, list: () => [...bound.values()], paths: () => trainerPaths(env, roots), env, roots };
}
