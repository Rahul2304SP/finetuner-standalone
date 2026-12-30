// TASK-271 Part A: the model registry. Scans the model roots (headers only), groups files into models and parts, and gives each model
// ONE status: ready | on-hetzner | needs-trainer | needs-weights | not-supported (with the reason). Pure apart from the injected fs.
//   roots         : { llm, image, video, audio } folders (a test passes fixture roots)
//   manifestPath  : the Hetzner pipeline's trainable-manifest.json ({ models: { key: { status, original_path, gb, hetzner_snapshot, ... } } }), read only
//   sourcesPath   : trainable-sources.json ({ items: [{ local, source, reason?, note?, needs? }] }), read only: which trainable source stands for a run-only model
//   pulls()       : the pulled copies the agent itself restored ({ key: { path, time } })
//   recipes       : { get(id) -> recipe | null }, a recipe has detect(env, exists) -> { installed, trainer, missing } and limits
import nodeFs from "node:fs/promises";
import path from "node:path";
import { readSafetensorsHeader, readGgufHeader } from "./headers.mjs";
import { CHAT_FAMILIES, GGUF_NON_CHAT, HF_HELPER_TYPES, UNKNOWN_FAMILY, chatFamilyOf, mediaFamilyOf, partKindOf } from "./families.mjs";

export const MIN_MODEL_BYTES = 40 * 1024 * 1024;
export const STATUSES = ["ready", "on-hetzner", "needs-trainer", "needs-weights", "not-supported"];
const SKIP_DIR = (name) => /^wt-/i.test(name) || name === "Studio" || name.startsWith(".") || /^_incoming$/i.test(name) || /^_16bit-staging$/i.test(name) || /^(venv|site-packages|node_modules|__pycache__)$/i.test(name);
const TRAINABLE_DTYPES = new Set(["F16", "BF16", "F32"]);
const MAX_DEPTH = 9, MAX_DIRS = 60_000;

const posix = (p) => String(p).replace(/\\/g, "/");
export const normPath = (p) => posix(p).replace(/\/+$/, "").toLowerCase();
const isAbsLocal = (s) => /^[A-Za-z]:[\\/]/.test(String(s)) || String(s).startsWith("\\\\");
// a generic file name ("model", "decoder") is shown with its folder
const titleOf = (stem, folder) => (/^(model|weights|decoder|encoder|vocoder|quantizer|pytorch_model|diffusion_pytorch_model|model_\d.*)$/i.test(stem) ? `${folder}/${stem}` : stem);
const GB = (bytes) => Math.round((bytes / 1e9) * 100) / 100;

// "27B", "35B-A3B", "Qwen3.5-9B-Q4_K_M" -> billions of parameters (total), or null
export function paramsFromLabel(text) {
  const t = String(text || "");
  const m = /(?:^|[^A-Za-z0-9.])(\d+(?:\.\d+)?)\s*([BM])(?![A-Za-z])/i.exec(t.replace(/A\d+(?:\.\d+)?B/gi, "")) ;
  if (!m) return null;
  const v = Number(m[1]);
  return m[2].toUpperCase() === "M" ? v / 1000 : v;
}

async function readJson(fsx, file) {
  try { return JSON.parse((await fsx.readFile(file, "utf8")).replace(/^﻿/, "")); } catch { return null; }
}

// ---------------------------------------------------------------- scan
export async function scanRoots({ fsx = nodeFs, roots, minBytes = MIN_MODEL_BYTES }) {
  const found = { models: [], parts: [], skipped: { small: 0, otherFormat: 0, orphanShards: 0, errors: [], notRead: [] }, files: 0, dirs: 0 };
  let dirBudget = MAX_DIRS;

  async function infoOfSafetensors(file, rel, name) {
    const h = await readSafetensorsHeader(file, { fsx });
    const keys = h.keys;
    const scaled = keys.some((k) => /(scale_weight|weight_scale|scale_input|input_scale)$/.test(k));
    const quant = keys.some((k) => /convrot|\.qweight$|absmax|quant_state/.test(k));
    const lora = keys.length > 0 && keys.filter((k) => /lora/i.test(k)).length > keys.length * 0.3;
    return { header: h, hint: [scaled ? "scaled" : "", quant ? "quantised" : ""].filter(Boolean).join(" "), loraLike: lora, keys, shapes: h.shapes, dominant: h.dominant, paramsB: h.params / 1e9, rel, name };
  }

  async function addPart(kind, file, rootKind, size) { found.parts.push({ id: `${rootKind}:${posix(file)}`, kind, name: path.basename(file), path: file, gb: GB(size), root: rootKind }); }

  async function walk(dir, rootKind, rootDir, depth) {
    // the walk's bounds are SAID, never silent (27-Nov, NEVER TRUNCATE): a folder past either is listed in skipped.notRead and the page says so
    if (depth > MAX_DEPTH) { found.skipped.notRead.push(`${dir}: more than ${MAX_DEPTH} folders deep, not read`); return; }
    if (dirBudget-- <= 0) { if (!found.skipped.notRead.some((n) => n.startsWith("the scan stopped"))) found.skipped.notRead.push(`the scan stopped after ${MAX_DIRS} folders: models past that point are not listed (the next was ${dir})`); return; }
    found.dirs++;
    let items;
    try { items = await fsx.readdir(dir, { withFileTypes: true }); } catch (e) { found.skipped.errors.push(`${dir}: ${e.code || e.message}`); return; }
    const rel = posix(path.relative(rootDir, dir));
    const base = path.basename(dir);
    // Trained Voices: one entry per voice folder (a known app folder), nothing inside is read
    if (base === "Trained Voices" && path.dirname(dir) === rootDir) {
      for (const it of items) {
        if (!it.isDirectory() || it.name.startsWith("_") || it.name.startsWith(".")) continue;
        const p = path.join(dir, it.name);
        found.models.push({ rootKind, id: `${rootKind}:${posix(path.relative(rootDir, p))}`, title: it.name, where: rel, format: "voice", path: p, files: [], gb: 0, paramsB: null, dominant: null, hint: "", runOnly: false, familyHint: { name: it.name.toLowerCase(), rel: posix(path.relative(rootDir, p)).toLowerCase(), format: "voice" }, mmproj: [] });
      }
      return;
    }
    const files = items.filter((i) => i.isFile());
    const stFiles = files.filter((f) => /\.safetensors$/i.test(f.name));
    const hasConfig = files.some((f) => f.name === "config.json");
    // an HF-layout folder (config.json + safetensors) is one model
    if (hasConfig && stFiles.length) {
      const sized = [];
      for (const f of stFiles) { const p = path.join(dir, f.name); const st = await fsx.stat(p).catch(() => null); if (st) sized.push({ p, size: st.size }); }
      const total = sized.reduce((a, b) => a + b.size, 0);
      if (total < minBytes) { found.skipped.small += sized.length; }
      else {
        const cfg = await readJson(fsx, path.join(dir, "config.json")) || {};
        const nameLow = base.toLowerCase(), relLow = rel.toLowerCase();
        let params = 0, dominantCount = {}, keys = [], shapes = {}, hint = "";
        let lora = false;
        try {
          for (const s of sized) {
            const i = await infoOfSafetensors(s.p, rel, nameLow);
            params += i.header.params; for (const [d, n] of Object.entries(i.header.dtypes)) dominantCount[d] = (dominantCount[d] || 0) + n;
            if (keys.length < 5000) keys = keys.concat(i.keys.slice(0, 5000 - keys.length));
            Object.assign(shapes, i.shapes); if (i.hint) hint = i.hint; lora = lora || i.loraLike;
          }
        } catch (e) { found.skipped.errors.push(`${dir}: ${e.message}`); }
        const dominant = Object.entries(dominantCount).sort((a, b) => b[1] - a[1])[0]?.[0] || "?";
        const configType = cfg.model_type || (Array.isArray(cfg.architectures) ? String(cfg.architectures[0] || "") : "");
        const info = { format: "folder", name: nameLow, rel: relLow, keys, shapes, paramsB: params / 1e9, hint, dominant, configType, loraLike: lora };
        const pk = partKindOf(info) || (HF_HELPER_TYPES.has(String(configType).toLowerCase()) ? "helper" : null);
        found.files += sized.length;
        if (pk) { await addPart(pk, dir, rootKind, total); return; }
        found.models.push({ rootKind, id: `${rootKind}:${rel}`, title: base, where: posix(path.relative(rootDir, path.dirname(dir))), format: "folder", path: dir, files: sized.map((s) => ({ path: s.p, gb: GB(s.size), bytes: s.size })), gb: GB(total), paramsB: info.paramsB, dominant, hint, runOnly: !TRAINABLE_DTYPES.has(dominant) || Boolean(hint), familyHint: info, mmproj: [] });
        return;
      }
    }
    // single files
    const ggufShards = new Map(); // head path -> extra bytes
    const gguf = [];
    const dirModels = [];
    const mm = [];
    for (const f of files) {
      const ext = path.extname(f.name).toLowerCase();
      const p = path.join(dir, f.name);
      if (![".safetensors", ".gguf"].includes(ext)) { if ([".ckpt", ".pt", ".pth", ".bin", ".onnx"].includes(ext)) { const st = await fsx.stat(p).catch(() => null); if (st && st.size >= minBytes) found.skipped.otherFormat++; } continue; }
      const st = await fsx.stat(p).catch(() => null);
      if (!st) continue;
      if (st.size < minBytes) { found.skipped.small++; continue; }
      found.files++;
      const nameLow = f.name.toLowerCase(), relLow = posix(path.relative(rootDir, p)).toLowerCase();
      try {
        if (ext === ".gguf") {
          const shard = /-(\d{5})-of-(\d{5})\.gguf$/i.exec(f.name);
          if (shard && Number(shard[1]) > 1) { // a shard tail joins its first shard
            const head = path.join(dir, f.name.replace(/-\d{5}-of-/i, "-00001-of-"));
            ggufShards.set(head, (ggufShards.get(head) || 0) + st.size);
            continue;
          }
          const h = await readGgufHeader(p, { fsx });
          const arch = String(h.kv["general.architecture"] || "").toLowerCase();
          if (arch === "clip" || /^mmproj/i.test(f.name)) { mm.push({ p, size: st.size }); continue; }
          const blocks = Object.entries(h.kv).find(([k]) => k.endsWith(".block_count"))?.[1] ?? null;
          const experts = Object.entries(h.kv).find(([k]) => k.endsWith(".expert_count"))?.[1] ?? null;
          const sizeLabel = h.kv["general.size_label"] || "";
          const info = { format: "gguf", arch, name: nameLow, rel: relLow, keys: null, shapes: {}, paramsB: paramsFromLabel(sizeLabel) ?? paramsFromLabel(f.name), hint: "", dominant: "GGUF", configType: "", blocks, experts: experts || 0, sizeLabel };
          gguf.push({ p, size: st.size, info, title: f.name.replace(/\.gguf$/i, ""), kvName: h.kv["general.name"] || "" });
        } else {
          const i = await infoOfSafetensors(p, rel ? `${rel}/${f.name}` : f.name, nameLow);
          const info = { format: "safetensors", name: nameLow, rel: relLow, keys: i.keys, shapes: i.shapes, paramsB: i.paramsB, hint: i.hint, dominant: i.dominant, loraLike: i.loraLike, configType: "" };
          const pk = partKindOf(info);
          if (pk) { await addPart(pk, p, rootKind, st.size); continue; }
          dirModels.push({ rootKind, id: `${rootKind}:${posix(path.relative(rootDir, p))}`, title: titleOf(f.name.replace(/\.safetensors$/i, ""), base), where: rel, format: "safetensors", path: p, files: [{ path: p, gb: GB(st.size), bytes: st.size }], gb: GB(st.size), paramsB: info.paramsB, dominant: info.dominant, hint: info.hint, runOnly: !TRAINABLE_DTYPES.has(info.dominant) || Boolean(info.hint), familyHint: { ...info, keys: null }, familyKeys: info.keys, mmproj: [] });
        }
      } catch (e) { found.skipped.errors.push(`${p}: ${e.message}`); }
    }
    for (const g of gguf) {
      const extra = ggufShards.get(g.p) || 0;
      ggufShards.delete(g.p);
      const isChat = CHAT_FAMILIES.some((f) => f.gguf.includes(g.info.arch));
      const pk = isChat ? (/embedding|rerank/.test(g.info.name) ? "helper" : null) : partKindOf({ ...g.info, loraLike: false });
      if (pk) { await addPart(pk, g.p, rootKind, g.size + extra); continue; }
      dirModels.push({ rootKind, id: `${rootKind}:${posix(path.relative(rootDir, g.p))}`, title: g.title, where: rel, format: "gguf", path: g.p, files: [{ path: g.p, gb: GB(g.size + extra), bytes: g.size + extra }], gb: GB(g.size + extra), paramsB: g.info.paramsB, dominant: "GGUF", hint: "", runOnly: true, familyHint: g.info, mmproj: [], blocks: g.info.blocks, experts: g.info.experts, sizeLabel: g.info.sizeLabel });
    }
    found.skipped.orphanShards += ggufShards.size;
    // mmproj files attach to the chat models of their own folder, never listed alone
    for (const m of mm) {
      const owners = dirModels.filter((d) => d.format === "gguf");
      if (owners.length) for (const o of owners) o.mmproj.push(m.p); else await addPart("mmproj", m.p, rootKind, m.size);
    }
    found.models.push(...dirModels);
    for (const it of items) if (it.isDirectory() && !SKIP_DIR(it.name)) await walk(path.join(dir, it.name), rootKind, rootDir, depth + 1);
  }

  for (const [rootKind, rootDir] of Object.entries(roots)) {
    if (!rootDir) continue;
    const st = await fsx.stat(rootDir).catch(() => null);
    if (!st?.isDirectory()) continue;
    await walk(rootDir, rootKind, rootDir, 0);
  }
  return found;
}

// Wan-style pairs: ..._high_noise_... and ..._low_noise_... of one folder are ONE model with two files
function groupPairs(models, familyOf) {
  const out = [], pending = new Map();
  // works on copies: build() runs this on every get() over the same scanned entries, and editing them in place grew the name
  // ("high+high+low_noise", live smoke 26-Nov), the size and the file list on every rebuild
  for (const m0 of models) {
    const m = { ...m0, files: [...(m0.files || [])] };
    const fam = familyOf(m);
    const key = fam?.pair && m.format === "safetensors" && /(high|low)_noise/i.test(m.path) ? m.path.replace(/(high|low)_noise/i, "{noise}") : null;
    if (!key) { out.push(m); continue; }
    const side = /high_noise/i.test(m.path) ? "high" : "low";
    const hit = pending.get(key);
    if (!hit) { m.files = [{ ...m.files[0], role: side }]; pending.set(key, m); out.push(m); continue; }
    hit.files.push({ ...m.files[0], role: side });
    hit.files.sort((a, b) => (a.role === "high" ? -1 : 1) - (b.role === "high" ? -1 : 1));
    hit.path = hit.files[0].path;
    hit.gb = Math.round((hit.gb + m.gb) * 100) / 100;
    hit.paramsB = Math.max(hit.paramsB || 0, m.paramsB || 0);
    hit.title = hit.title.replace(/(high|low)_noise/i, "high+low_noise");
    pending.delete(key);
  }
  return out;
}

// ---------------------------------------------------------------- families and status
function familyFor(m) {
  const info = m.familyHint;
  if (info.format === "voice") return mediaFamilyOf({ ...info, arch: "" }) || UNKNOWN_FAMILY;
  const info2 = { ...info, keys: m.familyKeys || info.keys, loraLike: false };
  if (info.format === "gguf" || info.format === "folder") {
    const c = chatFamilyOf(info);
    // a chat-shaped folder inside the audio, image or video root is a stage of that model (Vevo2's content-style models, SongPrep-7B:
    // listed as ready chat models on 26-Nov). Training it on documents would not teach the audio/picture model anything: shown under
    // its root's kind, not trainable
    if (c && m.rootKind && m.rootKind !== "llm") return { ...UNKNOWN_FAMILY, id: "media-part", label: `${c.label} inside ${m.rootKind === "audio" ? "an audio" : m.rootKind === "image" ? "an image" : "a video"} model`, kind: m.rootKind, why: `a language-model part of ${m.rootKind === "audio" ? "an audio" : m.rootKind === "image" ? "an image" : "a video"} model (found in the ${m.rootKind} folder): it is not a chat model, and the portal does not train it` };
    if (c) return { ...c, kind: "llm" };
  }
  if (info.format === "gguf" && m.rootKind === "llm" && !GGUF_NON_CHAT.has(info.arch) && !mediaFamilyOf(info2)) return { ...UNKNOWN_FAMILY, kind: "llm" };
  const media = mediaFamilyOf(info2);
  if (media) return media;
  if (info.format === "folder" && m.rootKind === "llm") return { ...UNKNOWN_FAMILY, kind: "llm" };
  return { ...UNKNOWN_FAMILY, kind: m.rootKind };
}

const sourceFor = (sources, m) => {
  const own = new Set([normPath(m.path), ...m.files.map((f) => normPath(f.path))]);
  const dir = normPath(path.dirname(m.path));
  const items = sources?.items || [];
  return items.find((i) => own.has(normPath(i.local))) || items.find((i) => normPath(i.local) === dir) || null;
};

export function createRegistry({ fsx = nodeFs, roots, manifestPath = null, sourcesPath = null, pulls = () => ({}), recipes, env = process.env, now = () => Date.now(), log = () => {}, minBytes = MIN_MODEL_BYTES }) {
  let scan = null, scanKey = "", inflight = null, lastAt = 0;

  const exists = async (p) => Boolean(await fsx.stat(p).catch(() => null));
  const fileSig = async (p) => { if (!p) return "-"; const s = await fsx.stat(p).catch(() => null); return s ? `${s.mtimeMs}:${s.size}` : "missing"; };
  async function signature() {
    const parts = [];
    for (const [k, d] of Object.entries(roots)) parts.push(`${k}=${d ? (await fsx.stat(d).catch(() => null))?.mtimeMs ?? "x" : "-"}`);
    parts.push(await fileSig(manifestPath), await fileSig(sourcesPath));
    return parts.join("|");
  }

  async function doScan() {
    const raw = await scanRoots({ fsx, roots, minBytes });
    scan = raw; lastAt = now();
    return raw;
  }

  function trainerOf(recipeId) {
    const r = recipeId ? recipes?.get?.(recipeId) : null;
    return r || null;
  }

  async function statusOf(m, fam, ctx, depth = 0) {
    const out = { status: "not-supported", reason: "no recipe for this model yet", recipe: fam.recipe || null, trainer: null, trainWith: null, pull: null, needs: [] };
    if (fam.why) return { ...out, reason: fam.why };
    // is the recipe usable for THIS model's size, and is its trainer installed?
    const judge = async (target, via) => {
      const recipe = trainerOf(fam.recipe);
      if (!fam.recipe) {
        if (fam.trainer) return { ...out, status: "needs-trainer", reason: `${fam.trainer}`, trainer: { name: fam.trainer, installed: false, missing: [] }, trainWith: via };
        return { ...out, reason: UNKNOWN_FAMILY.why };
      }
      if (!recipe) return { ...out, status: "needs-trainer", reason: `the recipe ${fam.recipe} is not available in this agent`, trainer: { name: fam.recipe, installed: false, missing: [] }, trainWith: via };
      const maxB = recipe.limits?.maxParamsB;
      const pb = target.paramsB;
      if (maxB && pb && pb > maxB) return { ...out, reason: `too big to train on a 32 GB card (about ${Math.round(pb)}B parameters; this recipe stops at ${maxB}B)`, trainWith: via };
      const det = await recipe.detect(env, exists);
      const trainer = { name: det.trainer || recipe.trainerName || recipe.id, installed: Boolean(det.installed), missing: det.missing || [] };
      if (!det.installed) return { ...out, status: "needs-trainer", reason: `${trainer.name} is not installed yet${trainer.missing.length ? ` (missing: ${trainer.missing.join(", ")})` : ""}`, trainer, trainWith: via };
      return { ...out, status: "ready", reason: via ? `trains on ${via.path || via.entryId || via.key}` : "ready to train", trainer, trainWith: via };
    };
    if (!m.runOnly) return judge(m, null);
    // run-only: which trainable copy stands for it?
    const item = sourceFor(ctx.sources, m);
    if (!item) {
      if (!fam.recipe && fam.trainer) return judge(m, null); // no trainer for the family at all: said as needs-trainer
      return { ...out, status: fam.recipe ? "needs-weights" : "not-supported", reason: fam.recipe ? `this file is run-only (${m.dominant === "GGUF" ? "quantised GGUF" : `${m.dominant} ${m.hint}`.trim()}); the trainable 16-bit weights are not listed for it yet` : out.reason };
    }
    out.needs = Array.isArray(item.needs) ? item.needs : [];
    const note = item.note ? ` (${item.note})` : "";
    if (!item.source) {
      const reason = String(item.reason || "no trainable copy exists");
      return { ...out, status: /convert|no 16-bit/i.test(reason) ? "needs-weights" : "not-supported", reason };
    }
    if (isAbsLocal(item.source)) { // a local path: the registry entry that owns it
      const target = ctx.byPath.get(normPath(item.source));
      if (!target || target === m || target.runOnly || depth > 0) return { ...out, status: "needs-weights", reason: `the trainable copy ${item.source} is not usable${note || (target === m ? " (convert it to safetensors first)" : "")}`.replace("  ", " ") };
      const tfam = ctx.familyOf.get(target.id) || fam;
      const r = await judge(target, { entryId: target.id, path: target.path, dtype: target.dominant || null }); // dtype: the recipe picks musubi's precision from it
      return { ...r, reason: `${r.reason}${note}` };
    }
    const entry = ctx.manifest?.models?.[item.source] || null;
    if (!entry) return { ...out, status: "needs-weights", reason: `the trainable copy ${item.source} is not in the Hetzner list yet${note}` };
    const pulled = ctx.pulls[item.source];
    const localPath = entry.original_path && ((entry.status === "local") || (pulled && normPath(pulled.path) === normPath(entry.original_path))) && (await exists(entry.original_path)) ? entry.original_path : null;
    if (localPath) {
      const r = await judge({ paramsB: m.paramsB }, { key: item.source, path: localPath, dtype: ctx.byPath.get(normPath(localPath))?.dominant || null });
      return { ...r, reason: `${r.reason}${note}` };
    }
    if (entry.status === "hetzner" || (entry.status === "local" && entry.hetzner_snapshot)) {
      return { ...out, status: "on-hetzner", reason: `the 16-bit copy (${item.source}, ${entry.gb} GB) is on Hetzner: pull it to train${note}`, pull: { key: item.source, gb: entry.gb ?? null, snapshot: entry.hetzner_snapshot || null }, trainWith: { key: item.source, path: entry.original_path || null } };
    }
    return { ...out, status: "needs-weights", reason: `the trainable copy ${item.source} is ${entry.status === "error" ? "marked as an error in the Hetzner list" : "not on this PC"}${note}` };
  }

  async function build() {
    const raw = scan;
    const famCache = new Map();
    const familyOfModel = (m) => { if (!famCache.has(m)) famCache.set(m, familyFor(m)); return famCache.get(m); };
    const grouped = groupPairs(raw.models, familyOfModel);
    const manifest = manifestPath ? await readJson(fsx, manifestPath) : null;
    const sources = sourcesPath ? await readJson(fsx, sourcesPath) : null;
    const pullsNow = (await pulls()) || {};
    const byPath = new Map();
    const familyOf = new Map();
    for (const m of grouped) { const f = familyOfModel(m); familyOf.set(m.id, f); for (const file of m.files) byPath.set(normPath(file.path), m); byPath.set(normPath(m.path), m); }
    const ctx = { manifest, sources, pulls: pullsNow, byPath, familyOf };
    const models = [];
    for (const m of grouped) {
      const fam = familyOf.get(m.id);
      const kind = fam.kind || m.rootKind;
      const st = await statusOf(m, fam, ctx);
      models.push({
        id: m.id, name: m.title, where: m.where, kind, family: fam.id, familyLabel: fam.label, format: m.format, path: m.path,
        files: m.files, gb: m.gb, paramsB: m.paramsB ? Math.round(m.paramsB * 10) / 10 : null, dtype: m.dominant, runOnly: m.runOnly, moe: Boolean(fam.moe || (m.experts && m.experts > 0)),
        vision: Boolean(fam.vision || m.mmproj.length), mmproj: m.mmproj, ...st,
      });
    }
    models.sort((a, b) => ["llm", "image", "video", "audio"].indexOf(a.kind) - ["llm", "image", "video", "audio"].indexOf(b.kind) || a.familyLabel.localeCompare(b.familyLabel) || a.name.localeCompare(b.name));
    const byStatus = Object.fromEntries(STATUSES.map((s) => [s, 0]));
    const byKind = { llm: 0, image: 0, video: 0, audio: 0 };
    for (const e of models) { byStatus[e.status] = (byStatus[e.status] || 0) + 1; byKind[e.kind] = (byKind[e.kind] || 0) + 1; }
    const kinds = { llm: [], image: [], video: [], audio: [] };
    for (const e of models) (kinds[e.kind] || (kinds[e.kind] = [])).push(e);
    return { scannedAt: new Date(lastAt).toISOString(), models, kinds, parts: raw.parts, counts: { models: models.length, parts: raw.parts.length, byStatus, byKind, filesRead: raw.files, dirs: raw.dirs }, skipped: raw.skipped, manifest: { ok: Boolean(manifest?.models), keys: Object.keys(manifest?.models || {}).length }, sources: { ok: Boolean(sources?.items), items: (sources?.items || []).length } };
  }

  return {
    // refresh: force a rescan. Otherwise a root's top-level mtime or the manifest/sources file changing rescans.
    async get({ refresh = false } = {}) {
      const sig = await signature();
      if (refresh || !scan || sig !== scanKey) {
        if (!inflight) inflight = doScan().then((r) => { scanKey = sig; return r; }).finally(() => { inflight = null; });
        await inflight;
      }
      return build(); // statuses are always recomputed: a trainer installed since the scan, a pull that finished
    },
    async find(id) { return (await this.get()).models.find((m) => m.id === id) || null; },
    scannedCount: () => (scan ? scan.models.length : 0),
  };
}
