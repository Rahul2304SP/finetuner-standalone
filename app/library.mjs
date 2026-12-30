// The routes behind the page's pickers and libraries: browsing this PC, models chosen by hand, tokenizers, documents
// attached to a corpus, a corpus of pictures/clips/sound handed to the Finetuner, and "save a copy to".
// Anything that reads or writes a place on this PC by its path answers to this PC only (see server.mjs).
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import crypto from "node:crypto";
import { sendJson, readJson } from "./http.mjs";
import { inspectModel, createMyModels, findModels } from "./models.mjs";
import { optimise, thisPc } from "./optimise.mjs";
import { createOriginals } from "./originals.mjs";
import { createUnpack } from "./unpack.mjs";
import { createTokenizers } from "./tokenizers.mjs";
import { readJsonFile, writeJsonFile, expandPath } from "./settings.mjs";
import { newBatchId, sanitizeName, sanitizeFolder } from "../lib/finetune/uploads.mjs";
import { KIND_EXT } from "../lib/finetune/recipes.mjs";
import { createMediaRentals } from "./rentmedia.mjs";

// a huge work folder on the owner's PC: listing it stalls the machine, so no folder of this name is ever listed
const NEVER_LIST = /(^|[\\/])_dedupe([\\/]|$)/i;
export const DOC_EXT = ["txt", "md", "rst", "html", "htm", "xhtml", "csv", "tsv", "json", "eml", "pdf", "docx", "xlsx", "xlsm", "rtf", "jsonl", "gz", "zst"];
export const PAGE_EXT = ["png", "jpg", "jpeg", "tif", "tiff", "webp", "bmp"]; // scans and photos of pages, turned into text by "Prepare"
export const MEDIA_EXT = [...KIND_EXT.images, ...KIND_EXT.videos, ...KIND_EXT.audio];
const extOf = (n) => path.extname(n).slice(1).toLowerCase();
export const mediaKind = (n) => (KIND_EXT.images.includes(extOf(n)) ? "images" : KIND_EXT.videos.includes(extOf(n)) ? "videos" : KIND_EXT.audio.includes(extOf(n)) ? "audio" : null);

export function uniquePath(p) {
  const e = path.extname(p), stem = p.slice(0, p.length - e.length);
  let out = p;
  for (let i = 2; fs.existsSync(out); i++) out = `${stem}-${i}${e}`;
  return out;
}

// -> the folder the copies are now in. Nothing that is already there is overwritten.
export async function saveCopy(items, to, name) {
  const found = items.filter((p) => p && fs.existsSync(p));
  if (!found.length) throw new Error("there was nothing to copy");
  const dest = uniquePath(path.join(to, String(name || "model").replace(/[^A-Za-z0-9._ -]+/g, "-").slice(0, 80) || "model"));
  fs.mkdirSync(dest, { recursive: true });
  for (const from of found) await fs.promises.cp(from, path.join(dest, path.basename(from)), { recursive: true });
  return dest;
}

export async function browse(where, want, settings) {
  if (!where) {
    const drives = process.platform === "win32" ? "CDEFGHIJKLMNOPQRSTUVWXYZ".split("").map((l) => `${l}:\\`).filter((d) => fs.existsSync(d)) : ["/"];
    const places = [["Home", os.homedir()], ["Models for text", settings.modelRoots?.llm], ["This program", settings.root]].filter(([, p]) => p && fs.existsSync(p));
    return { path: "", parent: null, entries: [...places.map(([name, p]) => ({ name, path: p, dir: true, place: true })), ...drives.map((d) => ({ name: d, path: d, dir: true, drive: true }))] };
  }
  const full = path.resolve(where);
  if (NEVER_LIST.test(full)) throw new Error("that folder is never listed: it is a very large work folder");
  const wanted = want === "model" ? (n) => ["gguf", "safetensors"].includes(extOf(n)) : want === "docs" ? (n) => DOC_EXT.includes(extOf(n)) || MEDIA_EXT.includes(extOf(n)) || PAGE_EXT.includes(extOf(n)) : () => false;
  const dir = await fs.promises.opendir(full);
  const entries = [];
  let seen = 0, more = false;
  for await (const d of dir) {
    if (++seen > 4000) { more = true; break; }
    if (d.name.startsWith(".") || d.name.startsWith("$") || d.name === "System Volume Information" || d.name.toLowerCase() === "_dedupe") continue;
    const p = path.join(full, d.name);
    if (d.isDirectory()) entries.push({ name: d.name, path: p, dir: true });
    else if (d.isFile() && wanted(d.name)) { let size = 0; try { size = fs.statSync(p).size; } catch { /* locked */ } entries.push({ name: d.name, path: p, dir: false, size }); }
  }
  entries.sort((a, b) => Number(b.dir) - Number(a.dir) || a.name.localeCompare(b.name, undefined, { numeric: true }));
  const up = path.dirname(full);
  return { path: full, parent: up === full ? "" : up, entries, more };
}

export function createLibrary(ctx, api) {
  const { settings, gpu, finetune, media, log } = ctx;
  const models = createMyModels({ settings });
  const originals = createOriginals({ settings });
  const unpack = createUnpack({ settings, originals, runs: api.runs, myModels: models });
  const tokenizers = createTokenizers({ settings });
  const { corpora } = api;
  const saveFile = path.join(settings.dataDir, "save-after.json");

  const cardMiB = async () => (await gpu.memory())?.totalMiB || 0;

  // ---------------------------------------------------------------- documents attached to a corpus
  const addedDir = (id) => path.join(corpora.dirOf(id), "added");

  async function attach(req, id, url) {
    const c = corpora.need(id);
    if (c.kind === "papers") throw new Error("a research paper set grows through its downloader (Fetch new papers). For your own files, make a new corpus.");
    const folder = sanitizeFolder(url.searchParams.get("folder") || "");
    if (!folder.ok) throw new Error(folder.reason);
    let name = String(url.searchParams.get("name") || "").split(/[\\/]/).pop().replace(/[<>:"|?*\x00-\x1f]/g, "_").replace(/^[. ]+/, "").replace(/[. ]+$/, "");
    const e = extOf(name);
    const allowed = c.kind === "media" ? [...MEDIA_EXT, "txt"] : [...DOC_EXT, ...PAGE_EXT];
    if (!name || !allowed.includes(e)) throw new Error(c.kind === "media" ? `a .${e || "?"} file is not a picture, clip or sound this corpus takes` : `a .${e || "?"} file is not a document this corpus reads`);
    if (name.length > 160) name = `${name.slice(0, 150)}.${e}`;
    const dir = path.join(addedDir(id), folder.name);
    fs.mkdirSync(dir, { recursive: true });
    const to = uniquePath(path.join(dir, name)), part = `${to}.part`;
    try {
      await new Promise((resolve, reject) => {
        const out = fs.createWriteStream(part);
        let size = 0;
        req.on("data", (chunk) => { size += chunk.length; if (size > 20 * 1024 ** 3) { out.destroy(); req.unpipe(out); reject(new Error("one file is limited to 20 GB")); } });
        req.on("aborted", () => reject(new Error("the upload was cut off")));
        out.on("error", reject);
        out.on("finish", resolve);
        req.pipe(out);
      });
      if (!fs.statSync(part).size) throw new Error("the file is empty");
      fs.renameSync(part, to);
    } catch (err) { fs.rmSync(part, { force: true }); throw err; }
    corpora.forget(id);
    return { name: path.basename(to) };
  }

  // one folder level, as the Finetuner reads a batch: files at the top, and files in named sub-folders
  function filesIn(root, accept, max = 3000) {
    const out = [];
    const read = (dir, folder) => {
      let names = [];
      try { names = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
      for (const d of names) {
        if (out.length >= max) return;
        if (/^[._]/.test(d.name) || d.name.endsWith(".part")) continue;
        const p = path.join(dir, d.name);
        if (d.isDirectory() && !folder) read(p, d.name);
        else if (d.isFile() && accept(d.name)) out.push({ name: d.name, folder, rel: folder ? `${folder}/${d.name}` : d.name, path: p, size: fs.statSync(p).size, kind: mediaKind(d.name) });
      }
    };
    read(root, "");
    return out;
  }
  function filesOf(id, max) {
    const c = corpora.need(id);
    const accept = c.kind === "media" ? (n) => MEDIA_EXT.includes(extOf(n)) || extOf(n) === "txt" : (n) => DOC_EXT.includes(extOf(n)) || PAGE_EXT.includes(extOf(n));
    const added = filesIn(addedDir(id), accept, max).map((f) => ({ ...f, added: true }));
    const source = expandPath(c.path, settings.root);
    const own = source && path.resolve(source) !== path.resolve(addedDir(id)) && !NEVER_LIST.test(source) ? filesIn(source, accept, max) : [];
    return [...added, ...own].slice(0, max);
  }

  function detach(id, rel) {
    const file = path.resolve(addedDir(id), String(rel || ""));
    if (!file.startsWith(path.resolve(addedDir(id)) + path.sep) || !fs.existsSync(file)) throw new Error("that file is not one you attached");
    const to = uniquePath(path.join(settings.dataDir, "removed-files", id, path.basename(file)));
    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.renameSync(file, to); // moved aside, not deleted
    corpora.forget(id);
    return { movedTo: to };
  }

  // hand a pictures/video/sound corpus to the Finetuner as one of its batches (hard links, so nothing is copied twice)
  function batchFor(id) {
    const c = corpora.need(id);
    if (c.kind !== "media") throw new Error("only a corpus of pictures, video or sound is handed over this way");
    const files = filesOf(id, 2001);
    if (!files.some((f) => f.kind)) throw new Error("this corpus has no pictures, clips or sound yet: attach some first");
    if (files.length > 2000) throw new Error("one training run takes at most 2,000 files: split this corpus");
    const sig = crypto.createHash("sha256").update(files.map((f) => `${f.rel}:${f.size}`).sort().join("\n")).digest("hex");
    const stateFile = path.join(corpora.dirOf(id), "batch.json");
    const was = readJsonFile(stateFile);
    const uploads = path.join(settings.dataDir, "finetune", "uploads");
    if (was?.sig === sig && fs.existsSync(path.join(uploads, was.batch))) return { batch: was.batch, skipped: was.skipped || [] };
    const batch = newBatchId();
    const dir = path.join(uploads, batch);
    fs.mkdirSync(dir, { recursive: true });
    const skipped = [];
    for (const f of files) {
      const name = sanitizeName(f.name), folder = sanitizeFolder(f.folder);
      if (!name.ok || !folder.ok) { skipped.push({ name: f.rel, why: name.reason || folder.reason }); continue; }
      const target = uniquePath(path.join(dir, folder.name, name.name));
      fs.mkdirSync(path.dirname(target), { recursive: true });
      try { fs.linkSync(f.path, target); } catch { fs.copyFileSync(f.path, target); }
    }
    const captions = was && path.join(uploads, was.batch, "captions.json");
    if (captions && fs.existsSync(captions)) fs.copyFileSync(captions, path.join(dir, "captions.json"));
    writeJsonFile(stateFile, { batch, sig, skipped });
    return { batch, skipped };
  }

  // ---------------------------------------------------------------- "save a copy to", for the Finetuner's own jobs
  async function saveAfterTick() {
    const list = readJsonFile(saveFile, []);
    let changed = false;
    for (const want of list) {
      if (want.done) continue;
      const job = await finetune.jobs.get(want.job);
      if (!job || ["failed", "cancelled"].includes(job.state)) { want.done = true; want.error = "the job did not finish"; changed = true; continue; }
      if (job.state !== "done") continue;
      try { want.saved = await saveCopy(job.result?.files || [], want.to, job.name); } catch (e) { want.error = e.message; log(`save a copy of ${job.name}: ${e.message}`); }
      want.done = true;
      changed = true;
    }
    if (changed) writeJsonFile(saveFile, list);
  }
  let timer = null;
  function start() { if (!timer) { timer = setInterval(() => saveAfterTick().catch((e) => log(e.message)), 15_000); timer.unref(); } }

  const checkFolder = (p) => {
    const full = String(p || "").trim().replace(/^"|"$/g, "");
    if (!path.isAbsolute(full) || NEVER_LIST.test(full)) throw new Error("choose a folder to save into (a full path)");
    return path.normalize(full);
  };

  // ---------------------------------------------------------------- routes
  async function answer(req, res, url) {
    const p = url.pathname;
    if (p === "/api/app/browse" && req.method === "GET") return await browse(url.searchParams.get("path") || "", url.searchParams.get("want") || "folder", settings);
    if (p === "/api/app/mkdir" && req.method === "POST") {
      const body = await readJson(req, 4000);
      const name = String(body.name || "").trim();
      if (!name || /[<>:"|?*\\/\x00-\x1f]/.test(name) || /^\.+$/.test(name)) throw new Error("that is not a usable folder name");
      const made = path.join(checkFolder(body.path), name);
      fs.mkdirSync(made, { recursive: true });
      return { path: made };
    }
    if (p === "/api/app/save-after") {
      if (req.method === "GET") return { wanted: readJsonFile(saveFile, []).slice(-50) };
      if (req.method !== "POST") return null;
      const body = await readJson(req, 4000);
      const to = checkFolder(body.to);
      if (!(await finetune.jobs.get(body.job))) throw new Error("no such job");
      writeJsonFile(saveFile, [...readJsonFile(saveFile, []).filter((w) => w.job !== body.job).slice(-200), { job: body.job, to, done: false }]);
      return { to };
    }

    if (p === "/api/originals/use" && req.method === "POST") return originals.stub(String((await readJson(req, 2000)).repo || "").trim());
    if (p === "/api/optimise" && req.method === "POST") {
      const body = await readJson(req, 8000);
      const state = gpu.state ? await gpu.state() : { mode: "direct", card: await gpu.memory() };
      return optimise({ method: body.method === "scratch" ? "scratch" : "finetune", base: String(body.base || ""), current: body.settings || {}, pc: await thisPc(state.card, state.mode) });
    }
    if (p === "/api/models" && req.method === "GET") {
      const memory = await gpu.memory();
      const card = memory?.totalMiB || 0;
      const found = await findModels({ settings, cardMiB: card });
      // for each model: the name a rented machine would fetch it by, and for a packed copy the original behind it
      const known = found.map((m) => (m.ok && m.format === "folder" ? { ...m, repo: originals.repoOf(m.path) } : { ...m, original: /page-reading|picture model|forecasting/.test(m.why || "") ? null : originals.originalOf(m.path, found, m) }));
      return { cardMiB: card, cards: memory?.cards || 1, found: known, backup: originals.listed(), mine: await Promise.all(models.list().map(async (m) => ({ ...(await inspectModel(m.path, { cardMiB: card })), repo: originals.repoOf(m.path), mine: true }))) };
    }
    if (p.startsWith("/api/models/") && req.method === "POST") {
      const body = await readJson(req, 4000);
      if (p === "/api/models/remove") { models.remove(String(body.path)); return {}; }
      if (p === "/api/models/unpack") return unpack.start(String(body.path || "")); // an Ollama copy has no file ending to inspect by
      const found = await inspectModel(body.path, { cardMiB: await cardMiB() });
      if (p === "/api/models/inspect") return { model: found };
      if (p === "/api/models/add") { if (!found.ok) throw new Error(found.why); models.add(found.path); return { model: { ...found, mine: true } }; }
      return null;
    }

    if (p === "/api/tokenizers" && req.method === "GET") return tokenizers.list();
    if (p.startsWith("/api/tokenizers/") && req.method === "POST") {
      const body = await readJson(req, 20_000);
      if (p === "/api/tokenizers/download") return { started: tokenizers.download(Array.isArray(body.ids) ? body.ids : []) };
      if (p === "/api/tokenizers/add") {
        const from = String(body.path || "").replace(/^"|"$/g, "");
        if (!fs.existsSync(from)) throw new Error("there is nothing at that place");
        return { id: /\.gguf$/i.test(from) ? await tokenizers.addFromGguf(from, body.name) : tokenizers.addFromFolder(from, body.name) };
      }
      if (p === "/api/tokenizers/encode") return { results: (await tokenizers.encode(Array.isArray(body.ids) ? body.ids.map(String) : [], body.text)).map((r) => ({ ...r, id: path.basename(r.folder), folder: undefined })) };
      if (p === "/api/tokenizers/remove") { tokenizers.remove(String(body.id)); return {}; }
      return null;
    }

    if (p === "/api/media/flux2") {
      if (req.method === "GET") { const { model, trainer } = mediaRentals.fluxHere(); return { model, trainer, pull: "black-forest-labs/FLUX.2-dev" }; }
      const made = await mediaRentals.createHere(await readJson(req, 4000));
      return { run: { id: made.id } };
    }
    if (p === "/api/vast/media" || p === "/api/vast/media/plan") {
      if (req.method !== "POST") return null;
      const body = await readJson(req, 4000);
      if (p.endsWith("/plan")) { const { spec, items, captioned } = mediaRentals.plan(body); return { plan: { name: spec.name, items, captioned } }; }
      const made = await mediaRentals.create(body);
      return { run: { id: made.id } };
    }

    const m = /^\/api\/corpora\/([a-z0-9-]+)\/(attach|files|detach|thumb|batch)$/.exec(p);
    if (!m) return null;
    const [, id, what] = m;
    if (!corpora.get(id)) return { code: 404, error: "no such corpus" };
    if (what === "files" && req.method === "GET") return { files: filesOf(id, 600).map(({ path: _p, ...f }) => f) };
    if (what === "thumb" && req.method === "GET") {
      const f = filesOf(id, 600).find((x) => x.rel === url.searchParams.get("file") && (x.kind === "images" || x.kind === "videos"));
      if (!f) return { code: 404, error: "no such picture" };
      const jpg = await media.thumb(f.path, AbortSignal.timeout(30_000), f.kind);
      res.writeHead(200, { "Content-Type": "image/jpeg", "Content-Length": jpg.length, "Cache-Control": "max-age=3600", "X-Content-Type-Options": "nosniff" });
      res.end(jpg);
      return "sent";
    }
    if (req.method !== "POST") return null;
    if (what === "attach") return await attach(req, id, url);
    const body = await readJson(req, 4000);
    if (what === "detach") return detach(id, body.file);
    if (what === "batch") return batchFor(id);
    return null;
  }

  async function route(req, res, url) {
    if (!/^\/api\/(app\/(browse|mkdir|save-after)|optimise|originals|models|tokenizers|vast\/media|media\/flux2|corpora\/[a-z0-9-]+\/(attach|files|detach|thumb|batch))(\/|$)/.test(url.pathname)) return false;
    let out;
    try { out = (await answer(req, res, url)) || { code: 404, error: "nothing here" }; } catch (e) { out = { code: 400, error: e.message }; }
    if (out === "sent") return true;
    if (out.error && out.code) { req.resume?.(); sendJson(res, out.code, { status: "error", response: out.error }); }
    else sendJson(res, 200, { ...out, status: "success" });
    return true;
  }

  // picture and video models on a rented card: they need the corpus's files, which only this part knows how to list
  const mediaRentals = createMediaRentals({ settings, vast: api.vast, corpora, runs: api.runs, filesOf, ...(api.spawn ? { start: api.spawn } : {}) });
  Object.assign(api.runs.calls, mediaRentals.calls);

  return { route, start, models, tokenizers, filesOf, batchFor, saveAfterTick, mediaRentals };
}
