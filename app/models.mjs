// What a model on disk is, and whether text training can start from it. Reads headers only, never the weights.
// "My models" (added by browsing to them) are kept in data/models.json; the ones found in the model folders come from
// the Finetuner's own list (lib/finetune).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { readSafetensorsHeader, readGgufHeader } from "../lib/finetune/headers.mjs";
import { paramsFromLabel } from "../lib/finetune/registry.mjs";
import { readJsonFile, writeJsonFile } from "./settings.mjs";

// the GGUF kinds the training library (transformers) can unpack back into trainable weights
export const GGUF_TRAINABLE = new Set(["llama", "mistral", "mistral3", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "gpt-oss", "gptoss", "phi3", "bloom", "falcon", "stablelm", "gpt2", "starcoder2", "mamba", "nemotron", "gemma2", "gemma3", "gemma4", "lfm2", "deci", "minimax-m2", "t5"]);
// GGUF kinds this program unpacks itself (trainers/unpack_gguf.py), and those of them that need the model's shape from elsewhere
export const UNPACK_SHAPED = new Set(["qwen35", "qwen35moe", "qwen4exp"]);
const UNPACK_PLAIN = new Set(["qwen2", "qwen3"]);
// what unpacking a GGUF would take: { kind, needsShape, gb of disk }
function unpackOf(arch, paramsB, fileGB) {
  const gbNeeded = arch === "qwen4exp" ? 111 : Math.round(paramsB ? paramsB * 2 : fileGB * 3.5);
  return { kind: "gguf", needsShape: UNPACK_SHAPED.has(arch), gb: gbNeeded };
}
const QUANT_DTYPES = new Set(["I8", "U8", "I4", "U4", "F8_E4M3", "F8_E5M2"]);

const gb = (bytes) => Math.round(bytes / 1e7) / 100;
const round1 = (n) => (n ? Math.round(n * 10) / 10 : null);

// which GGUF files belong to one model (a big one is split: name-00001-of-00002.gguf)
export function ggufParts(file) {
  const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(path.basename(file));
  if (!m) return [file];
  return Array.from({ length: Number(m[3]) }, (_, i) => path.join(path.dirname(file), `${m[1]}-${String(i + 1).padStart(5, "0")}-of-${m[3]}.gguf`));
}

// card: MiB of the graphics card, or 0 when unknown
// wholeExperts: a mixture of experts whose experts 4-bit packing cannot shrink, so it needs full size
export function fitNote(paramsB, cardMiB, { gguf = false, moeRotates = false, wholeExperts = false } = {}) {
  if (!paramsB || !cardMiB) return { fits: true, bits: "16", note: "" };
  const cardGB = (cardMiB * 1048576) / 1e9;
  const full = paramsB * 2, four = wholeExperts ? full : paramsB * 0.62;
  if (moeRotates) return { fits: true, bits: "16", note: "The expert layers take turns on the card, so it fits although it is large." };
  if (full <= cardGB * 0.82) return { fits: true, bits: "16", note: `Fits this card in full precision (about ${Math.round(full)} GB of ${Math.round(cardGB)}).` };
  if (!gguf && four <= cardGB * 0.82) return { fits: true, bits: "4", note: `Too big for full precision here (about ${Math.round(full)} GB); it fits in 4-bit.` };
  if (wholeExperts && !gguf) return { fits: false, bits: "16", note: `Too big for this card: about ${Math.round(full)} GB, and 4-bit cannot shrink a mixture of experts like this one. Rent a bigger card.` };
  return { fits: false, bits: "16", note: gguf ? `Too big: a GGUF file unpacks to full precision, about ${Math.round(full)} GB, and this card has ${Math.round(cardGB)}. Use the model's original folder, or rent a bigger card.` : `Too big for this card even in 4-bit (about ${Math.round(four)} GB). Rent a bigger card.` };
}

export async function inspectModel(file, { cardMiB = 0 } = {}) {
  const p = path.resolve(String(file || "").replace(/^"|"$/g, ""));
  const out = { path: p, name: path.basename(p), format: "", kind: "llm", arch: "", paramsB: null, gb: 0, ok: false, why: "", note: "", details: {} };
  const no = (why) => ({ ...out, why });
  let st;
  try { st = fs.statSync(p); } catch { return no("there is nothing at that place"); }

  if (st.isDirectory()) {
    const names = fs.readdirSync(p);
    const st_ = names.filter((n) => /\.safetensors$/i.test(n));
    if (!names.includes("config.json")) {
      const gg = names.filter((n) => /\.gguf$/i.test(n) && !/^mmproj/i.test(n));
      if (gg.length === 1 || (gg.length && gg.every((n) => /-\d{5}-of-/.test(n)))) return inspectModel(path.join(p, gg.sort()[0]), { cardMiB });
      return no(gg.length ? "this folder holds several GGUF files: pick the one you want" : "this folder has no config.json, so it is not a model folder");
    }
    const cfg = readJsonFile(path.join(p, "config.json"), {});
    const text = cfg.text_config || cfg;
    out.format = "folder";
    out.arch = String(cfg.model_type || text.model_type || "?");
    out.gb = gb(st_.reduce((n, f) => n + fs.statSync(path.join(p, f)).size, 0));
    if (!st_.length) return no("there are no .safetensors weight files in this folder");
    if (cfg.quantization_config?.quant_method === "fp8") return { ...no("an FP8 copy: unpack it once into 16-bit, then it can be taught"), unpack: { kind: "fp8", gb: Math.round(out.gb * 1.8) } };
    if (cfg.quantization_config) return no(`these weights are already quantised (${cfg.quantization_config.quant_method || "unknown method"}): training needs the original 16-bit weights`);
    let params = 0, quant = 0;
    for (const f of st_) {
      const h = await readSafetensorsHeader(path.join(p, f));
      params += h.params;
      for (const [d, n] of Object.entries(h.dtypes)) if (QUANT_DTYPES.has(d)) quant += n;
    }
    if (quant > params * 0.3) return no("these weights are quantised: training needs the original 16-bit weights");
    out.paramsB = round1(params / 1e9);
    const experts = Number(text.num_experts || text.num_local_experts || text.n_routed_experts) || 0;
    const moe = /moe/i.test(out.arch) || /moe/i.test(String(text.model_type || "")) || experts > 0;
    out.details = { layers: text.num_hidden_layers || null, hidden: text.hidden_size || null, vocab: text.vocab_size || null, context: text.max_position_embeddings || null, heads: text.num_attention_heads || null, experts: experts || null };
    if (!names.some((n) => /^(tokenizer\.json|tokenizer\.model|tokenizer_config\.json|vocab\.json)$/.test(n))) return no("this folder has no tokenizer files, so text cannot be turned into tokens for it");
    const rotates = moe && /qwen4|qwen3_5_moe/i.test(out.arch);
    if (names.includes("unpacked-from.json")) out.unpacked = true;
    const fit = fitNote(params / 1e9, cardMiB, { moeRotates: rotates, wholeExperts: moe && !rotates });
    return { ...out, moe, ok: true, fits: fit.fits, bits: fit.bits, note: fit.note };
  }

  if (/\.gguf$/i.test(p)) {
    const h = await readGgufHeader(p).catch((e) => ({ error: e.message }));
    if (h.error) return no(h.error);
    const arch = String(h.kv["general.architecture"] || "").toLowerCase();
    const parts = ggufParts(p).filter((f) => fs.existsSync(f));
    const bytes = parts.reduce((n, f) => n + fs.statSync(f).size, 0);
    out.format = "gguf"; out.arch = arch; out.gb = gb(bytes);
    out.name = path.basename(p).replace(/(-\d{5}-of-\d{5})?\.gguf$/i, "");
    out.paramsB = round1(paramsFromLabel(h.kv["general.size_label"]) ?? paramsFromLabel(path.basename(p)));
    const layers = Object.entries(h.kv).find(([k]) => k.endsWith(".block_count"))?.[1] ?? null;
    out.details = { layers, quantisation: /(I?Q\d[_A-Z0-9]*|F16|BF16|F32)(?=(-\d{5}-of-\d{5})?\.gguf$)/i.exec(path.basename(p))?.[1] || null };
    if (arch === "clip" || /^mmproj/i.test(path.basename(p))) return no("this is the picture-reading part of a model, not a model to train");
    if (UNPACK_SHAPED.has(arch)) return { ...no("a packed copy: unpack it once, then it can be taught (it keeps its own weights)"), unpack: unpackOf(arch, out.paramsB, out.gb) };
    if (!GGUF_TRAINABLE.has(arch)) return no(`unpacking a "${arch}" GGUF is not built yet. Its original model can be taught instead.`);
    if (parts.length > 1) return UNPACK_PLAIN.has(arch) ? { ...no("a split GGUF: unpack it once, then it can be taught"), unpack: unpackOf(arch, out.paramsB, out.gb) }
      : no("a split GGUF of this kind cannot be unpacked yet: merge the parts first, or use the original model");
    const fit = fitNote(out.paramsB, cardMiB, { gguf: true });
    return { ...out, moe: /moe/.test(arch), ok: true, fits: fit.fits, bits: "16", note: `${fit.note} Note: what was lost when this file was quantised stays lost; the original folder trains better.`.trim() };
  }

  if (/\.safetensors$/i.test(p)) {
    const dir = path.dirname(p);
    if (fs.existsSync(path.join(dir, "config.json"))) return inspectModel(dir, { cardMiB });
    out.format = "safetensors"; out.gb = gb(st.size);
    return no("a single weights file has no settings or tokenizer beside it, so text training cannot start from it. Pick the model's folder (the one with config.json). Picture, video and sound models are chosen from the list instead.");
  }
  return no("choose a model folder, a .gguf file or a .safetensors file (.bin, .pt and .ckpt files can run code when opened, so they are not read)");
}

// ---------------------------------------------------------------- finding what is on this PC
// The list the Finetuner inherited only knows the models it has recipes for. This looks at the folders themselves, so
// that nothing on the disk is left out without a reason.

const NOT_TEXT = /^(wan|flux|sd1|sdxl|sd3|ltxv?|lumina2?|hyvid|clip|pig|cosmos)$/;
// search models do not write, but they can be taught to find the right passage (trainers/dense/train_search.py)
export function searchKind(name, arch = "") {
  if (/rerank/i.test(name)) return "rerank";
  if (/embed|(^|[-_])bge([-_]|$)/i.test(name) || /^(bert|roberta|distilbert|xlm-roberta|mpnet|nomic_bert|nomic-bert)$/i.test(arch) || /^(Bert|Roberta|XLMRoberta|DistilBert|MPNet|NomicBert)Model$/i.test(arch)) return "embed";
  return "";
}

function notAWriter(name, arch) {
  if (/rerank/i.test(name)) return "a re-ranker: it scores search results and does not write text";
  if (/embed|(^|[-_])bge([-_]|$)/i.test(name) || /^(bert|roberta|distilbert|xlm-roberta|mpnet|nomic_bert|nomic-bert)$/.test(arch)) return "an embedding model: it turns text into numbers for search and does not write";
  if (/(^|[-_])ocr([-_.]|$)|^surya/i.test(name)) return "a page-reading (OCR) model. The Prepare step uses it. Teaching it would need pages with their correct text beside them, and that is not built yet";
  if (/^(clip|siglip|blip|whisper|wav2vec2|timesfm|vit|dinov2|sam|chronos|t5_encoder)/.test(arch)) return /^(timesfm|chronos)/.test(arch) ? "a number forecasting model. Teaching it would need series of numbers, not documents, and that is not built yet" : "a picture model. Teaching it would need pictures with their descriptions beside them, and that is not built yet";
  return "";
}

const dirents = (d) => { try { return fs.readdirSync(d, { withFileTypes: true }); } catch { return []; } };
function walk(dir, depth, out) {
  const all = dirents(dir);
  if (all.some((e) => e.name === "config.json") && all.some((e) => /\.safetensors$/i.test(e.name))) { out.push({ path: dir }); return; }
  // a folder holding a program (a code repository) is not where models are kept, and can be enormous
  if (depth > 0 && all.some((e) => e.name === ".git" || e.name === "package.json")) return;
  for (const e of all) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) { if (depth < 4 && !/^\.|^node_modules$|llama\.cpp|^v?env(-|$)/i.test(e.name)) walk(p, depth + 1, out); continue; }
    if (!/\.gguf$/i.test(e.name) || /mmproj|^ggml-vocab/i.test(e.name) || /-(?!00001)\d{5}-of-\d{5}\.gguf$/i.test(e.name)) continue;
    let size = 0; try { size = fs.statSync(p).size; } catch { continue; }
    if (size >= 50e6) out.push({ path: p }); // smaller files are steering vectors and test pieces, not models
  }
}

// where download tools keep their copies; the environment variables are the tools' own
function caches(env = process.env) {
  const home = os.homedir();
  return {
    hf: env.HF_HUB_CACHE || path.join(env.HF_HOME || path.join(home, ".cache", "huggingface"), "hub"),
    lmstudio: env.LMSTUDIO_MODELS || path.join(home, ".lmstudio", "models"),
    ollama: env.OLLAMA_MODELS || path.join(home, ".ollama", "models"),
  };
}

async function ollamaModels(root) {
  const out = [], base = path.join(root, "manifests");
  const visit = (d, parts) => {
    for (const e of dirents(d)) {
      if (e.isDirectory()) visit(path.join(d, e.name), [...parts, e.name]);
      else {
        let layer; try { layer = JSON.parse(fs.readFileSync(path.join(d, e.name), "utf8")).layers.find((l) => l.mediaType === "application/vnd.ollama.image.model"); } catch { continue; }
        if (layer) out.push({ path: path.join(root, "blobs", String(layer.digest).replace(":", "-")), name: `${parts.at(-1)}:${e.name}`, arch: "", format: "ollama", gb: gb(layer.size), ok: false, group: "no", source: "Ollama", why: "" });
      }
    }
  };
  visit(base, []);
  // an Ollama copy is a GGUF under another name: its header says what kind
  for (const m of out) {
    const h = await readGgufHeader(m.path).catch(() => null);
    m.arch = String(h?.kv["general.architecture"] || "").toLowerCase();
    m.paramsB = round1(paramsFromLabel(h?.kv["general.size_label"]));
    if (GGUF_TRAINABLE.has(m.arch)) { m.unpack = unpackOf(m.arch, m.paramsB, m.gb); m.why = "Ollama's copy: unpack it once, then it can be taught"; }
    else m.why = h ? `Ollama's copy of a "${m.arch}" model: unpacking this kind is not built yet. Its original can be taught from Hugging Face.` : fs.existsSync(m.path) ? "Ollama's copy could not be read" : "Ollama lists this model but its weight file is gone. Pull it again in Ollama, then unpack it here.";
  }
  return out;
}

const known = new Map(); // what was read before; a header is only read again when the file changed
async function inspectKept(p, cardMiB) {
  let st; try { st = fs.statSync(fs.existsSync(path.join(p, "config.json")) ? path.join(p, "config.json") : p); } catch { return inspectModel(p, { cardMiB }); }
  const key = `${p}|${st.mtimeMs}|${st.size}|${cardMiB}`;
  if (!known.has(key)) known.set(key, await inspectModel(p, { cardMiB }));
  return known.get(key);
}

export async function findModels({ settings, cardMiB = 0, env = process.env }) {
  const c = caches(env), found = [];
  for (const root of [settings.modelRoots?.llm, ...String(settings.moreModelFolders || "").split(";"), c.lmstudio].filter(Boolean)) walk(root, 0, found);
  for (const e of dirents(c.hf)) {
    if (!e.isDirectory() || !e.name.startsWith("models--")) continue;
    for (const snap of dirents(path.join(c.hf, e.name, "snapshots"))) {
      const p = path.join(c.hf, e.name, "snapshots", snap.name), names = dirents(p).map((x) => x.name);
      if (names.includes("config.json") && names.some((n) => /\.safetensors$/i.test(n))) { found.push({ path: p, name: e.name.split("--").at(-1), source: "download cache" }); break; }
    }
  }
  const out = [], seen = new Set();
  for (const f of found) {
    const key = path.resolve(f.path).toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    const m = await inspectKept(f.path, cardMiB).catch((e) => ({ path: f.path, name: path.basename(f.path), format: "", arch: "", gb: 0, ok: false, why: e.message }));
    if (NOT_TEXT.test(m.arch)) continue;
    const name = f.name || m.name, search = searchKind(name, m.arch), other = notAWriter(name, m.arch);
    if (search && m.ok && m.format === "folder") {
      out.push({ ...m, path: path.resolve(f.path), name, source: f.source || "", task: search, group: "search", why: "", note: search === "embed" ? "Turns text into numbers for search. It learns to find the right passage for a question." : "Scores search results. It learns to put the right passage first." });
      continue;
    }
    out.push({ ...m, path: path.resolve(f.path), name, source: f.source || "", ok: m.ok && !other, why: other || m.why, unpack: other ? undefined : m.unpack, group: other || !m.ok ? "no" : m.format === "gguf" ? "gguf" : "ready" });
  }
  return [...out, ...await ollamaModels(c.ollama)].sort((a, b) => a.name.localeCompare(b.name));
}

export function createMyModels({ settings }) {
  const file = path.join(settings.dataDir, "models.json");
  const list = () => readJsonFile(file, []);
  return {
    list,
    add(p) { const all = list().filter((x) => x.path !== p); all.unshift({ path: p, addedAt: new Date().toISOString() }); writeJsonFile(file, all.slice(0, 100)); },
    remove(p) { writeJsonFile(file, list().filter((x) => x.path !== p)); }, // the model's files are not touched
  };
}
