// TASK-271 Part E (uploads): training files go to <root>\uploads\<batch>\ on this PC and nowhere else. The name is sanitised, only
// allowed extensions are taken, one file is capped at 20 GB and a batch at the router's caps. The body is streamed to disk.
import nodeFs from "node:fs/promises";
import path from "node:path";
import { KIND_EXT, } from "./recipes.mjs";
import { DEFAULT_CAPS, kindOfFile } from "./router.mjs";

const W = path.win32;
export const MAX_FILE_BYTES = 20 * 1024 ** 3;
export const ALLOWED_EXT = new Set(Object.values(KIND_EXT).flat());
const RESERVED = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;
export const MAX_NAME = 120;

// -> { ok, name } | { ok: false, reason }. Never returns a path part, a drive letter, a stream suffix or a reserved device name.
export function sanitizeName(raw) {
  let s = String(raw ?? "");
  if (s.includes("\0")) return { ok: false, reason: "the file name has an unreadable character" };
  s = s.split(/[\\/]/).pop();                       // no path parts: only the last segment is kept
  s = s.replace(/[^A-Za-z0-9._ -]/g, "_");          // drive letters (:), stream suffixes (::$DATA) and everything else odd become _
  s = s.replace(/^[. ]+/, "").replace(/[. ]+$/, ""); // no hidden files, no trailing dots or spaces (Windows drops them)
  const e = path.extname(s).slice(1).toLowerCase();
  if (!s || !e) return { ok: false, reason: "the file has no usable name or extension" };
  if (!ALLOWED_EXT.has(e)) return { ok: false, reason: `a .${e} file is not something the finetuner reads (allowed: ${[...ALLOWED_EXT].join(", ")})` };
  let stem = s.slice(0, s.length - e.length - 1).replace(/[. ]+$/, "");
  if (!stem) return { ok: false, reason: "the file has no usable name" };
  if (stem.length > MAX_NAME) return { ok: false, reason: `the file name is ${stem.length} characters before its extension and the limit is ${MAX_NAME} (to keep Windows paths short): rename the file and add it again (a name is never cut)` };
  if (RESERVED.test(stem.split(".")[0])) stem = `_${stem}`;
  return { ok: true, name: `${stem}.${e}` };
}

// A folder name (the top-level folder a file was dropped in): ONE segment, [A-Za-z0-9._ -], at most 60 characters (a longer one is refused, never cut), never a path part, a drive, a UNC path, a
// dot name or a reserved device name. "" means the file was dropped on its own (the group "Loose files", stored at the batch root).
export const MAX_FOLDER = 60;
export function sanitizeFolder(raw) {
  const s0 = String(raw ?? "");
  if (s0.trim() === "") return { ok: true, name: "" };
  if (s0.includes("\0") || /[\\/:]/.test(s0)) return { ok: false, reason: "a folder name is one name: no path, drive or network part" };
  let s = s0.replace(/[^A-Za-z0-9._ -]/g, "_").replace(/^[. ]+/, "").replace(/[. ]+$/, "");
  if (!s) return { ok: false, reason: "that folder name is not usable" };
  if (s.length > MAX_FOLDER) return { ok: false, reason: `the folder name is ${s.length} characters and the limit is ${MAX_FOLDER} (to keep Windows paths short): rename the folder and add it again (a name is never cut)` };
  if (RESERVED.test(s.split(".")[0])) s = `_${s}`;
  return { ok: true, name: s };
}

export const BATCH_RE = /^[a-z0-9][a-z0-9-]{5,40}$/;
export const newBatchId = (now = Date.now, rand = () => Math.random().toString(36).slice(2, 7)) => `b-${now().toString(36)}-${rand()}`;

export function createUploads({ root, fsx = nodeFs, createWriteStream, caps = DEFAULT_CAPS, now = Date.now, probeSeconds = null }) {
  const base = W.join(root, "uploads");
  const dirOf = (batch) => W.join(base, batch);
  const inside = (p) => { const r = W.resolve(p).toLowerCase(), b = W.resolve(base).toLowerCase() + "\\"; return r.startsWith(b); };

  async function listBatch(batch) {
    if (!BATCH_RE.test(String(batch))) return null;
    let names;
    try { names = await fsx.readdir(dirOf(batch)); } catch { return null; }
    const files = [];
    for (const n of names) {
      if (n === "captions.json" || n.startsWith(".") || /^captions.json.tmp-/.test(n) || /.part-/.test(n)) continue; // the helper's own files are not uploads; nor is a loose upload still being written (.part-), as inside a folder
      const st = await fsx.stat(W.join(dirOf(batch), n)).catch(() => null);
      if (st?.isFile()) files.push({ name: n, folder: "", rel: n, size: st.size, kind: kindOfFile(n), path: W.join(dirOf(batch), n) });
      else if (st?.isDirectory()) { // a dropped folder: its files, one level (deeper folders were flattened into it by the page)
        for (const m of await fsx.readdir(W.join(dirOf(batch), n)).catch(() => [])) {
          if (m.startsWith(".") || /.part-/.test(m)) continue;
          const p = W.join(dirOf(batch), n, m), s2 = await fsx.stat(p).catch(() => null);
          if (s2?.isFile()) files.push({ name: m, folder: n, rel: `${n}/${m}`, size: s2.size, kind: kindOfFile(m), path: p });
        }
      }
    }
    return files;
  }

  // Receive one file. req: a readable stream with .headers; returns { ok, status, name, size, batch } or { ok:false, status, reason }
  async function receive({ req, batch, name, folder = "" }) {
    const fold = sanitizeFolder(folder);
    if (!fold.ok) { req.resume?.(); return { ok: false, status: 400, reason: fold.reason }; }
    const clean = sanitizeName(name);
    if (!clean.ok) { req.resume?.(); return { ok: false, status: 400, reason: clean.reason }; }
    const id = batch ? String(batch) : newBatchId(now);
    if (!BATCH_RE.test(id)) { req.resume?.(); return { ok: false, status: 400, reason: "that batch id is not valid" }; }
    const existing = (await listBatch(id)) || [];
    if (existing.length >= caps.files) { req.resume?.(); return { ok: false, status: 413, reason: `a batch holds at most ${caps.files} files` }; }
    const have = existing.reduce((n, f) => n + f.size, 0);
    const declared = Number(req.headers?.["content-length"]);
    if (Number.isFinite(declared) && declared > MAX_FILE_BYTES) { req.resume?.(); return { ok: false, status: 413, reason: `one file is limited to ${MAX_FILE_BYTES / 1024 ** 3} GB` }; }
    if (Number.isFinite(declared) && have + declared > caps.bytes) { req.resume?.(); return { ok: false, status: 413, reason: `a batch is limited to ${(caps.bytes / 1024 ** 3).toFixed(0)} GB` }; }
    const targetDir = fold.name ? W.join(dirOf(id), fold.name) : dirOf(id);
    await fsx.mkdir(targetDir, { recursive: true });
    let final = clean.name;
    const taken = new Set(existing.filter((f) => f.folder === fold.name).map((f) => f.name.toLowerCase()));
    const e = path.extname(final), stem = final.slice(0, final.length - e.length);
    for (let n = 2; taken.has(final.toLowerCase()); n++) final = `${stem}-${n}${e}`;
    const to = W.join(targetDir, final), partial = `${to}.part-${Math.random().toString(36).slice(2, 7)}`;
    if (!inside(to)) return { ok: false, status: 400, reason: "that name is not allowed" };
    let total = 0, tooBig = null;
    try {
      await new Promise((resolve, reject) => {
        const out = createWriteStream(partial);
        req.on("data", (chunk) => {
          total += chunk.length;
          if (!tooBig && (total > MAX_FILE_BYTES || have + total > caps.bytes)) { tooBig = total > MAX_FILE_BYTES ? `one file is limited to ${MAX_FILE_BYTES / 1024 ** 3} GB` : `a batch is limited to ${(caps.bytes / 1024 ** 3).toFixed(0)} GB`; req.unpipe?.(out); out.destroy(); resolve(); }
        });
        req.on("error", reject); out.on("error", reject); out.on("finish", resolve);
        req.on("aborted", () => reject(new Error("the upload was cut off")));
        req.pipe(out);
      });
      if (tooBig) { await fsx.unlink(partial).catch(() => {}); req.resume?.(); return { ok: false, status: 413, reason: tooBig }; }
      if (total === 0) { await fsx.unlink(partial).catch(() => {}); return { ok: false, status: 400, reason: "the file is empty" }; }
      await fsx.rename(partial, to);
      let seconds = null;
      if (probeSeconds && ["videos", "audio"].includes(kindOfFile(final))) { try { seconds = await probeSeconds(to); } catch { seconds = null; } }
      return { ok: true, status: 200, batch: id, folder: fold.name, name: final, size: total, kind: kindOfFile(final), seconds };
    } catch (e) {
      await fsx.unlink(partial).catch(() => {});
      return { ok: false, status: 400, reason: e.message };
    }
  }

  // Only inside <root>\uploads; the batch id is validated first and the resolved path is checked again
  async function removeBatch(batch) {
    if (!BATCH_RE.test(String(batch))) return { ok: false, status: 400, reason: "that batch id is not valid" };
    const dir = dirOf(batch);
    if (!inside(W.join(dir, "x"))) return { ok: false, status: 400, reason: "that batch is outside the uploads folder" };
    const st = await fsx.stat(dir).catch(() => null);
    if (!st?.isDirectory()) return { ok: false, status: 404, reason: "no such batch" };
    await fsx.rm(dir, { recursive: true, force: true });
    return { ok: true, status: 200 };
  }

  return { receive, listBatch, removeBatch, dirOf, base, inside };
}
