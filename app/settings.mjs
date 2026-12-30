// Every path the program needs comes from here. Nothing else in the program names a drive or a folder of this PC.
// Order (later wins): the defaults below -> settings.json -> settings.local.json -> what the Settings page saved (data/settings.saved.json).
// A relative path is relative to the program's own folder. "~" is the user's home folder. An empty value means "not set up on this PC".
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const APP_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export const DEFAULTS = Object.freeze({
  port: 8770,
  listen: "127.0.0.1",          // "0.0.0.0" lets other machines on your network open the page; an access key is then required
  accessKey: "",
  dataDir: "data",
  saveFolder: "saved",          // where "save a copy of the finished model" points unless you choose another place
  modelRoots: { llm: "models/llm", image: "models/image", video: "models/video", audio: "models/audio" },
  moreModelFolders: "",         // further folders searched for text models, separated by ";"
  manifest: "",                 // the list of model copies kept on a storage server (optional)
  sources: "",                  // which trainable copy stands for a run-only model (optional)
  python: { train: "python", qwen4: "" },
  llamaCpp: { convertDir: "", quantize: "", perplexity: "" },
  llamaCppQwen4: { convertDir: "", quantize: "", perplexity: "" },
  trainers: { musubi: "", oneTrainer: "", aceStep: "" },
  // turning PDFs and pictures of pages into text. An empty python means the training one.
  ocr: { python: "", llamaServer: "", modelDir: "", tessdata: "", port: 8771 },
  ffmpeg: "ffmpeg",
  ffprobe: "ffprobe",
  vision: { url: "", model: "" },                     // an OpenAI-style chat server that can look at pictures, for captions
  advisor: { url: "" },                               // another OpenAI-style server to ask for advice about a corpus (the ones on this PC are found by themselves)
  restic: { exe: "", repo: "", passwordFile: "" },    // only for pulling model copies from a storage server
  gpu: { mode: "auto", studioUrl: "http://127.0.0.1:3000", holdScript: "evidence/moe-swap-lab/hold_lease.py", busyAboveMiB: 6000 },
  watchRuns: [],                // folders of training runs made outside this program, shown on the dashboard (read only)
  vast: { keyFile: "~/.config/finetuner/vast_api_key", fallbackKeyFile: "~/.config/vastai/vast_api_key", sshKey: "~/.config/finetuner/vast_ssh_key" }, // the fallback is the key the vastai tool keeps
});

const PLAIN = (v) => v && typeof v === "object" && !Array.isArray(v);
export function merge(base, over) {
  if (!PLAIN(over)) return base;
  const out = { ...base };
  for (const [k, v] of Object.entries(over)) out[k] = PLAIN(v) && PLAIN(base?.[k]) ? merge(base[k], v) : v;
  return out;
}

export function readJsonFile(file, fallback = null) {
  let text;
  try { text = fs.readFileSync(file, "utf8"); } catch (e) { if (e.code === "ENOENT") return fallback; throw e; }
  try { return JSON.parse(text.replace(/^\uFEFF/, "")); } catch (e) { throw new Error(`${file} is not valid JSON (${e.message})`); }
}

export function writeJsonFile(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp-${process.pid}-${Math.random().toString(36).slice(2, 7)}`;
  fs.writeFileSync(tmp, JSON.stringify(value, null, 1), "utf8");
  for (let i = 0; ; i++) { // Windows refuses a rename over a file a reader has open for a moment
    try { fs.renameSync(tmp, file); return; } catch (e) { if (i >= 8 || !["EPERM", "EACCES", "EBUSY"].includes(e.code)) throw e; Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 15 * (i + 1)); }
  }
}

export const expandPath = (p, root = APP_ROOT) => {
  const s = String(p || "").trim();
  if (!s) return "";
  if (s === "~" || s.startsWith("~/") || s.startsWith("~\\")) return path.join(os.homedir(), s.slice(2));
  return path.isAbsolute(s) ? path.normalize(s) : path.resolve(root, s);
};
// a bare program name ("python", "ffmpeg") is left for the PATH; anything with a slash is a path
export const expandExe = (p, root = APP_ROOT) => (/[\\/~]/.test(String(p || "")) ? expandPath(p, root) : String(p || "").trim());

export function loadSettings({ root = APP_ROOT, file = process.env.FINETUNER_SETTINGS || "" } = {}) {
  let s = structuredClone(DEFAULTS);
  const files = file ? [expandPath(file, root)] : [path.join(root, "settings.json"), path.join(root, "settings.local.json")];
  for (const f of files) s = merge(s, readJsonFile(f, {}));
  const dataDir = expandPath(process.env.FINETUNER_DATA || s.dataDir, root);
  s = merge(s, readJsonFile(path.join(dataDir, "settings.saved.json"), {}));
  const P = (v) => expandPath(v, root), X = (v) => expandExe(v, root);
  return {
    ...s,
    root,
    port: Number(process.env.FINETUNER_PORT || s.port),
    dataDir,
    saveFolder: P(s.saveFolder),
    modelRoots: Object.fromEntries(Object.entries(s.modelRoots).map(([k, v]) => [k, P(v)])),
    moreModelFolders: String(s.moreModelFolders || "").split(";").map((x) => P(x.trim())).filter(Boolean).join(";"),
    manifest: P(s.manifest), sources: P(s.sources),
    python: { train: X(s.python.train), qwen4: X(s.python.qwen4) },
    llamaCpp: { convertDir: P(s.llamaCpp.convertDir), quantize: X(s.llamaCpp.quantize), perplexity: X(s.llamaCpp.perplexity) },
    llamaCppQwen4: { convertDir: P(s.llamaCppQwen4.convertDir), quantize: X(s.llamaCppQwen4.quantize), perplexity: X(s.llamaCppQwen4.perplexity) },
    trainers: Object.fromEntries(Object.entries(s.trainers).map(([k, v]) => [k, P(v)])),
    ocr: { python: X(s.ocr.python) || X(s.python.train), llamaServer: P(s.ocr.llamaServer), modelDir: P(s.ocr.modelDir), tessdata: P(s.ocr.tessdata), port: Number(s.ocr.port) || 8771 },
    ffmpeg: X(s.ffmpeg), ffprobe: X(s.ffprobe),
    restic: { exe: X(s.restic.exe), repo: s.restic.repo, passwordFile: P(s.restic.passwordFile) },
    watchRuns: (s.watchRuns || []).map(P).filter(Boolean),
    vast: { ...s.vast, keyFile: P(s.vast.keyFile), fallbackKeyFile: s.vast.fallbackKeyFile ? P(s.vast.fallbackKeyFile) : "", sshKey: P(s.vast.sshKey) },
  };
}

// The Finetuner's recipes read their tool folders from environment variables. Set every one, so that no path built into
// the copied code is ever used on a PC where the setting is empty.
export function recipeEnv(settings, base = process.env) {
  const none = path.join(settings.dataDir, "not-set-up");
  const v = (x) => x || none;
  return {
    ...base,
    AGENT_FINETUNE_PYTHON: v(settings.python.train),
    AGENT_LLAMACPP_CONVERT_DIR: v(settings.llamaCpp.convertDir),
    AGENT_LLAMA_QUANTIZE: v(settings.llamaCpp.quantize),
    AGENT_MUSUBI_DIR: v(settings.trainers.musubi),
    AGENT_ONETRAINER_DIR: v(settings.trainers.oneTrainer),
    AGENT_ACESTEP_TRAIN_DIR: v(settings.trainers.aceStep),
  };
}
