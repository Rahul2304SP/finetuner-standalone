// Corpuses: one folder each, data/corpora/<id>/, holding corpus.json (what it is), its list of documents and its history.
// The documents themselves stay where they are. The reading is done by corpus/catalogue.py (read only on the source).
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { expandPath, readJsonFile, writeJsonFile } from "./settings.mjs";
import { parseLine } from "./runs.mjs";

export const KINDS = [
  { id: "folder", label: "A folder of documents", help: "txt, md, pdf, docx, html, csv, eml, xlsx, rtf or jsonl files, in any sub-folders." },
  { id: "papers", label: "A research paper set", help: "Prepared by corpus/tools (arXiv, PubMed Central, bioRxiv and ready-made sets)." },
  { id: "records", label: "A converted law and accounting set", help: "text\\ and text-licence-needed\\ folders of .jsonl.zst records." },
  { id: "media", label: "Pictures, video or sound", help: "For picture, video and sound models. One sub-folder per subject if you like." },
];
const EDITABLE = ["name", "kind", "path", "baseModel", "tokenizer", "method", "licenceNeeded", "minChars", "languages", "fields", "openLicenceOnly", "heldOneIn", "pendingList", "fetch", "training", "notes", "watchHours", "saveTo", "icon", "colour", "modality", "cats"];

export function createCorpora({ settings, log = () => {} }) {
  const root = path.join(settings.dataDir, "corpora");
  const idOk = (id) => /^[a-z0-9][a-z0-9-]{0,40}$/.test(String(id));
  const dirOf = (id) => { if (!idOk(id)) throw new Error("no such corpus"); return path.join(root, id); };
  const defFile = (id) => path.join(dirOf(id), "corpus.json");
  const catalogue = path.join(settings.root, "corpus", "catalogue.py");

  function get(id) {
    const def = idOk(id) ? readJsonFile(path.join(root, id, "corpus.json")) : null;
    return def ? { ...def, id } : null;
  }
  const need = (id) => { const c = get(id); if (!c) throw new Error("no such corpus"); return c; };
  function list() {
    let names = [];
    try { names = fs.readdirSync(root); } catch { /* none yet */ }
    return names.map((n) => { try { return get(n); } catch (e) { log(e.message); return null; } }).filter(Boolean).sort((a, b) => a.name.localeCompare(b.name));
  }

  function clean(input, was = {}) {
    const def = { ...was };
    for (const k of EDITABLE) if (input[k] !== undefined) def[k] = input[k];
    def.name = String(def.name || "").trim().slice(0, 80);
    if (!def.name) throw new Error("give the corpus a name");
    if (!KINDS.some((k) => k.id === def.kind)) throw new Error("choose what kind of corpus it is");
    def.path = String(def.path || "").trim().replace(/^"|"$/g, "");
    // no folder of its own: the corpus is made of the files attached to it
    if (!def.path && !["folder", "media"].includes(def.kind)) throw new Error("give the folder the documents are in");
    if (def.path && !fs.existsSync(expandPath(def.path, settings.root))) throw new Error(`that folder does not exist on this PC: ${def.path}`);
    def.method = def.method === "scratch" ? "scratch" : "finetune";
    if (def.licenceNeeded !== "include") def.licenceNeeded = "exclude";
    def.watchHours = Math.min(720, Math.max(0, Number(def.watchHours) || 0)); // 0 = the watcher is off
    // arXiv categories that narrow a paper set, such as cs.LG
    if (def.cats !== undefined) def.cats = (Array.isArray(def.cats) ? def.cats : []).map(String).filter((x) => /^[A-Za-z][A-Za-z.-]{1,19}$/.test(x)).slice(0, 40);
    if (!def.cats?.length) delete def.cats;
    // a program to run is code: it is only ever set by a file on this PC, never by the web page
    if (input.fetch !== undefined && !was.fetch) delete def.fetch;
    if (was.fetch) def.fetch = was.fetch;
    return def;
  }

  function create(input) {
    const base = String(input.name || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 30) || "corpus";
    let id = base;
    for (let i = 2; fs.existsSync(path.join(root, id)); i++) id = `${base}-${i}`;
    const def = { id, ...clean(input), createdAt: new Date().toISOString() };
    if (!def.path) { def.path = path.join(root, id, "added"); fs.mkdirSync(def.path, { recursive: true }); }
    // a paper set gets this program's own downloader; a narrowed one reads another set's folder, so it does not download
    if (def.kind === "papers" && !def.cats) def.fetch = { script: "corpus/tools/paper_watch.py", args: ["run"], env: { PAPER_WATCH_ROOT: path.join(expandPath(def.path, settings.root), "live") } };
    writeJsonFile(defFile(id), def);
    return def;
  }
  function update(id, input) {
    const def = { ...clean({ ...input }, need(id)), id };
    if (!def.path) def.path = path.join(root, id, "added");
    writeJsonFile(defFile(id), def);
    fs.rmSync(path.join(dirOf(id), "status.json"), { force: true });
    return def;
  }
  // moved aside, never deleted; the documents are not touched at all
  function remove(id) {
    need(id);
    const to = path.join(settings.dataDir, "removed-corpora", `${id}-${Date.now()}`);
    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.renameSync(dirOf(id), to);
    return to;
  }

  // the definition the Python tools read: with full paths, whatever the settings were written with
  function resolved(id) {
    const c = need(id);
    const out = { ...c, path: expandPath(c.path, settings.root), pendingList: c.pendingList ? expandPath(c.pendingList, settings.root) : "" };
    const file = path.join(dirOf(id), "resolved.json");
    writeJsonFile(file, out);
    return { def: out, file };
  }
  const toolArgs = (id, command, extra = []) => [settings.python.train || "python", "-I", catalogue, command, "--def", resolved(id).file, "--data", dirOf(id), ...extra];

  function ask(id, command, extra = [], timeout = 600_000) {
    const argv = toolArgs(id, command, extra);
    return new Promise((resolve, reject) => {
      execFile(argv[0], argv.slice(1), { windowsHide: true, timeout, maxBuffer: 32 * 1024 * 1024, env: { ...process.env, PYTHONIOENCODING: "utf-8" } }, (err, stdout, stderr) => {
        const result = String(stdout).split(/\r?\n/).map(parseLine).filter((o) => o?.result).pop()?.result;
        if (result && result.ok !== false) return resolve(result);
        reject(new Error(result?.error || String(stderr || err?.message || "the corpus tool gave no answer").trim().split(/\r?\n/).slice(-2).join(" ")));
      });
    });
  }

  const busy = new Map();
  async function status(id, { refresh = false } = {}) {
    const c = need(id);
    const file = path.join(dirOf(c.id), "status.json");
    const had = readJsonFile(file);
    if (had && !refresh) return had;
    if (c.kind === "media") { const s = { ...countMedia(id), at: new Date().toISOString() }; writeJsonFile(file, s); return s; }
    if (!busy.has(id)) busy.set(id, ask(id, "status").then((r) => { const s = { ...r, at: new Date().toISOString() }; writeJsonFile(file, s); return s; }).finally(() => busy.delete(id)));
    return busy.get(id);
  }
  // pictures, clips and sound are only counted: there is no text to check
  function countMedia(id) {
    const c = need(id);
    const out = { ok: true, kind: "media", built: true, images: 0, videos: 0, audio: 0, bytes: 0 };
    const seen = new Set();
    const look = (dir, depth) => {
      let names = [];
      try { names = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
      for (const d of names) {
        if (/^[._]/.test(d.name)) continue;
        const p = path.join(dir, d.name);
        if (d.isDirectory() && depth < 1) look(p, depth + 1);
        else if (d.isFile() && !seen.has(p)) {
          seen.add(p);
          const e = path.extname(d.name).slice(1).toLowerCase();
          const k = ["png", "jpg", "jpeg", "webp", "bmp"].includes(e) ? "images" : ["mp4", "mov", "mkv", "webm", "avi"].includes(e) ? "videos" : ["wav", "mp3", "flac", "m4a", "ogg"].includes(e) ? "audio" : null;
          if (k) { out[k]++; out.bytes += fs.statSync(p).size; }
        }
      }
    };
    look(expandPath(c.path, settings.root), 0);
    look(path.join(dirOf(id), "added"), 0);
    out.usable = out.images + out.videos + out.audio;
    return out;
  }

  const cached = (id, name) => readJsonFile(path.join(dirOf(id), `${name}.json`));
  const forget = (id) => fs.rmSync(path.join(dirOf(id), "status.json"), { force: true });

  // how many more could be fetched right now (paper corpora: asked at the sources; nothing is downloaded)
  async function waiting(id) {
    const c = need(id);
    if (c.kind !== "papers") throw new Error("counting at the source exists for paper corpuses only. For this one, the counts above show what is on disk and not yet trained.");
    const live = path.join(resolved(id).def.path, "live");
    const result = await new Promise((resolve, reject) => {
      execFile(settings.python.train || "python", ["-I", path.join(settings.root, "corpus", "waiting.py"), "--root", live], { windowsHide: true, timeout: 600_000 }, (err, stdout, stderr) => {
        const r = String(stdout).split(/\r?\n/).map(parseLine).filter((o) => o?.result).pop()?.result;
        r ? resolve(r) : reject(new Error(String(stderr || err?.message).slice(-300)));
      });
    });
    writeJsonFile(path.join(dirOf(id), "waiting.json"), result);
    return result;
  }

  function exclude(id, key, on = true) {
    const file = path.join(dirOf(need(id).id), "excluded.txt");
    let keys = [];
    try { keys = fs.readFileSync(file, "utf8").split("\n").filter(Boolean); } catch { /* none yet */ }
    const set = new Set(keys);
    const k = String(key).replace(/[\r\n]/g, "");
    if (!k) throw new Error("which document?");
    on ? set.add(k) : set.delete(k);
    fs.writeFileSync(file, [...set].map((x) => x + "\n").join(""), "utf8");
    forget(id);
    return set.size;
  }

  // the run that scans (read new files) or fetches (run the corpus's own download program)
  function jobPlan(id, what) {
    const c = need(id);
    if (c.kind === "media") throw new Error("a pictures, video or sound corpus has nothing to read: attach files and they are counted");
    if (what === "scan") return { type: "scan", lane: "light", corpus: id, title: `Read new documents: ${c.name}`, steps: () => [{ name: "scan", label: "Reading new and changed files", argv: toolArgs(id, "scan"), needsResult: true }] };
    if (what === "fetch") {
      if (!c.fetch?.script) throw new Error("this corpus has no download program. Add documents to its folder, then press Read new documents.");
      const script = expandPath(c.fetch.script, settings.root);
      if (!fs.existsSync(script)) throw new Error(`its download program is not on this PC: ${script}`);
      const env = Object.fromEntries(Object.entries(c.fetch.env || {}).map(([k, v]) => [k, expandPath(v, settings.root)]));
      // this program's own downloader always writes into the folder the corpus points at now, also after it was moved
      if (c.fetch.script === "corpus/tools/paper_watch.py") env.PAPER_WATCH_ROOT = path.join(expandPath(c.path, settings.root), "live");
      return { type: "fetch", lane: "light", corpus: id, title: `Fetch new documents: ${c.name}`, steps: () => [{ name: "fetch", label: "Downloading what is new", argv: [settings.python.train || "python", script, ...(c.fetch.args || [])], cwd: path.dirname(script), env }] };
    }
    throw new Error("unknown job");
  }

  return { root, KINDS, list, get, need, create, update, remove, resolved, toolArgs, ask, status, cached, forget, waiting, exclude, jobPlan, dirOf };
}
