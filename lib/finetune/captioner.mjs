// TASK-271 Part I: the caption helper. The CURRENT chat model (or the vision helper the router already uses) looks at each picture or video
// of a batch, one file at a time, and writes one short caption that starts with the trigger word. The owner's own captions always win:
// an uploaded .txt (source "sidecar") and anything typed in the page (source "user") are never overwritten by the helper.
// Everything is kept in <batch>\captions.json: { settings: { concept, trigger, focus }, files: { name: { text, source, at, declined?, helper? } } }.
// Nothing here makes a chat session or a chat record; the audit gets counts only, never a caption.
// Injected: see(messages, { signal, maxTokens }) -> text, canSee() -> { ok, reason }, pictureUrl(file, signal) -> data URL,
//          frameUrls(file, signal, n) -> [data URL], thumb(file, signal) -> JPEG Buffer.
import nodeFs from "node:fs/promises";
import path from "node:path";
import { kindOfFile, MAX_FOCUS_CHARS, focusText } from "./router.mjs";
import { BATCH_RE } from "./uploads.mjs";

const W = path.win32;
export const CONCEPTS = ["auto", "person", "style", "motion", "object", "scene"];
export const MAX_WORDS = 60;
export const VIDEO_FRAMES = 4;
export const CAPTIONS_FILE = "captions.json";

const CONCEPT_TEXT = {
  person: "The trigger word stands for one particular person, so NEVER describe the person's fixed features (face shape, eye colour, hair colour, skin colour, age, build). Describe only what CHANGES between pictures: the expression, the mouth, eyes and brows, the head angle, the pose, the clothing, the background, the lighting and the framing.",
  motion: "Describe the subject, the movement (what moves, in which direction, how fast, how it changes) and the camera (static, pan, zoom, tilt).",
  style: "The trigger word stands for a style, so NEVER use style words (no art style, medium, technique or mood words). Describe plainly what the picture shows: the subject, what it is doing, the setting.",
  object: "The trigger word stands for one object. Describe the object by name where it is, what surrounds it, the light and the angle it is seen from.",
  scene: "The trigger word stands for a place. Describe the place, what is in it, the light and the angle it is seen from.",
  auto: "Describe plainly what is shown: the subject, what it is doing, the setting and the light.",
};

// One prompt builder. kind: "image" | "video". For a video, `frames` pictures in time order are shown.
// again: the word count of a first answer that was over the limit (it is asked once more, never cut: the owner's rule NEVER TRUNCATE).
// The focus note is passed whole: one over MAX_FOCUS_CHARS is refused where it comes in (run(), and the plan blocks the job), never cut here.
export function buildPrompt({ concept = "auto", trigger, focus = "", kind = "image", frames = 1, again = 0 }) {
  const c = CONCEPTS.includes(concept) ? concept : "auto";
  const rule = c === "auto" && kind === "video" ? CONCEPT_TEXT.motion : CONCEPT_TEXT[c];
  const what = kind === "video" ? `this video clip (shown as ${frames} frames in time order)` : "this picture";
  const note = String(focus || "").replace(/\s+/g, " ").trim();
  return [
    `Write ONE caption for ${what}, to train an AI model.`,
    `Rules: at most ${MAX_WORDS} words, plain text on one line, no preamble, no quotes, no list. Start the caption with the word "${trigger}".`,
    again ? `Your last caption for it had ${again} words, which is over the limit: write it again, shorter, in at most ${MAX_WORDS} words.` : "",
    rule,
    note ? `Focus note from the owner: ${note}` : "",
  ].filter(Boolean).join(" ");
}

const REFUSALS = [
  /^\W*(i\s*(am|'m|’m)\s*(sorry|unable|not able|not comfortable|not going))/i, /^\W*(sorry|apolog)/i, /^\W*i\s*(can('|’)?t|cannot|can not|won('|’)?t|will not|must decline|am unable)/i,
  /\b(i\s*(can('|’)?t|cannot|won('|’)?t|am unable to|'m unable to)\s+(help|assist|describe|caption|provide|comply|do that|write))/i, /\bas an ai\b/i, /\bagainst my (guidelines|policy|policies)\b/i, /\bunable to (describe|caption|help|assist|comply)\b/i,
];
export const isRefusal = (text) => { const t = String(text ?? "").trim(); return !t || REFUSALS.some((r) => r.test(t.slice(0, 200))); };

// -> { ok: true, text } | { ok: false, refused: true } | { ok: false, tooLong: true, words }. Never returns a refusal as a caption, and never
// cuts one: a caption over maxWords is handed back as too long (the run asks once more, then leaves the row to the owner with a plain note).
export function cleanCaption(raw, trigger, { maxWords = MAX_WORDS } = {}) {
  let t = String(raw ?? "").replace(/<think>[\s\S]*?<\/think>/gi, " ").replace(/<\/?think>/gi, " ").trim();
  if (isRefusal(t)) return { ok: false, refused: true };
  let lines = t.split(/\r?\n+/).map((l) => l.trim()).filter(Boolean);
  lines = lines.filter((l) => !/^(here('| i)s|sure|certainly|okay|ok[,.!]|of course)\b[^.]*[:!]?$/i.test(l) || l.split(/\s+/).length > 14);
  if (!lines.length) return { ok: false, refused: true };
  t = lines[0]; // the first line is the caption; later lines are chatter
  t = t.replace(/^\W*(\*\*)?\s*(caption|description)\s*(\*\*)?\s*[:\-]\s*(\*\*)?\s*/i, "").replace(/^["'`“”‘’*_ ]+|["'`“”‘’*_ ]+$/g, "");
  t = t.replace(/\s*(let me know|i hope this|feel free|if you('d| would) like|note that)\b.*$/i, "").trim();
  t = t.replace(/\s+/g, " ");
  if (!t) return { ok: false, refused: true };
  const words = t.split(" ");
  if (words.length > maxWords) return { ok: false, tooLong: true, words: words.length }; // never cut (27-Nov: it was cut to 60 words without a word said)
  const trig = String(trigger || "").trim();
  if (trig && !t.toLowerCase().startsWith(trig.toLowerCase())) t = `${trig}, ${t}`;
  if (isRefusal(t.slice(trig.length).replace(/^[,\s]+/, ""))) return { ok: false, refused: true };
  return { ok: true, text: t };
}

export function createCaptioner({ uploadsDir, fsx = nodeFs, see, canSee = () => ({ ok: true }), pictureUrl, frameUrls, thumb, audit = async () => {}, now = () => Date.now(), log = () => {} }) {
  const dirOf = (batch) => W.join(uploadsDir, batch);
  const fileOf = (batch) => W.join(dirOf(batch), CAPTIONS_FILE);
  const runs = new Map(); // batch -> { total, done, failed, declined, current, status, abort, promise }
  let busy = null;        // the batch being captioned: ONE caption run at a time

  // Windows refuses a rename over a file another request has open, and a read can meet the file mid-rename (EPERM / EACCES / EBUSY). Both
  // are retried briefly. Only a MISSING file means "no captions yet": any other read error is thrown, so a write never replaces the owner's
  // captions with an empty set (27-Nov: the page's polling GET raced the helper's write, and the helper's caption was lost, 2 runs in ~25).
  const busyErr = (e) => ["EPERM", "EACCES", "EBUSY"].includes(e?.code);
  async function retried(fn) { for (let i = 0; ; i++) { try { return await fn(); } catch (e) { if (!busyErr(e) || i >= 6) throw e; await new Promise((r) => setTimeout(r, 10 * 2 ** i)); } } }
  async function load(batch) {
    let text;
    try { text = await retried(() => fsx.readFile(fileOf(batch), "utf8")); } catch (e) { if (e?.code === "ENOENT") return { settings: {}, files: {} }; throw e; }
    let j; try { j = JSON.parse(text); } catch { throw new Error("captions.json could not be read: nothing was changed"); }
    return { settings: j.settings || {}, files: j.files || {} };
  }
  async function save(batch, data) {
    const f = fileOf(batch), tmp = `${f}.tmp-${Math.random().toString(36).slice(2, 7)}`;
    await fsx.writeFile(tmp, JSON.stringify(data, null, 1), "utf8");
    try { await retried(() => fsx.rename(tmp, f)); } catch (e) { await fsx.unlink(tmp).catch(() => {}); throw e; }
  }
  let chain = Promise.resolve(); // writes of one process are applied one after another (a PUT and a helper write never interleave)
  const mutate = (batch, fn) => { const p = chain.then(async () => { const d = await load(batch); const r = await fn(d); await save(batch, d); return r; }); chain = p.catch(() => {}); return p; };

  async function listPictures(batch) {
    if (!BATCH_RE.test(String(batch))) return null; // a batch id with a path part never reaches the disk
    let top; try { top = await fsx.readdir(dirOf(batch), { withFileTypes: true }); } catch { return null; }
    const files = [], all = [];
    for (const d of top.sort((a, b) => a.name.localeCompare(b.name))) {
      if (d.name.startsWith(".")) continue;
      if (d.isDirectory()) {
        for (const n of (await fsx.readdir(W.join(dirOf(batch), d.name)).catch(() => [])).sort()) {
          all.push(d.name + "/" + n);
          const k = kindOfFile(n); if (k === "images" || k === "videos") files.push({ name: n, folder: d.name, rel: d.name + "/" + n, kind: k, path: W.join(dirOf(batch), d.name, n) });
        }
      } else { all.push(d.name); const k = kindOfFile(d.name); if (k === "images" || k === "videos") files.push({ name: d.name, folder: "", rel: d.name, kind: k, path: W.join(dirOf(batch), d.name) }); }
    }
    return { files, all };
  }
  // a caption .txt pairs with the picture or video of the SAME folder only
  async function sidecarText(batch, rel, all) {
    const folder = rel.includes("/") ? rel.slice(0, rel.lastIndexOf("/") + 1) : "";
    const stem = rel.slice(folder.length).replace(/\.[^.]+$/, "").toLowerCase();
    const hit = all.find((n) => n.startsWith(folder) && !n.slice(folder.length).includes("/") && /\.txt$/i.test(n) && n.slice(folder.length).replace(/\.[^.]+$/, "").toLowerCase() === stem);
    if (!hit) return null;
    try { return (await fsx.readFile(W.join(dirOf(batch), ...hit.split("/")), "utf8")).replace(/^﻿/, "").trim(); } catch { return null; }
  }
  // the caption that stands: the owner's typed one, else the sidecar, else the helper's
  function effective(entry, sidecar) {
    if (entry && entry.source === "user") return { text: entry.text, source: "user" };
    if (sidecar && !entry?.suppressSidecar) return { text: sidecar, source: "sidecar" };
    if (entry && entry.source === "helper" && entry.text) return { text: entry.text, source: "helper" };
    return { text: "", source: null };
  }

  async function rows(batch) {
    const l = await listPictures(batch);
    if (!l) return null;
    const d = await load(batch);
    const out = [];
    for (const f of l.files) {
      const e = d.files[f.rel], side = await sidecarText(batch, f.rel, l.all), eff = effective(e, side);
      out.push({ name: f.rel, file: f.name, folder: f.folder, kind: f.kind, caption: eff.text, source: eff.source, declined: Boolean(e?.declined && !eff.text), tooLong: e?.declined && !eff.text && Array.isArray(e.tooLong) ? e.tooLong : null, helperText: e?.helper || (e?.source === "helper" ? e.text : null) || null, at: e?.at || null });
    }
    const sight = await Promise.resolve(canSee());
    return { rows: out, settings: d.settings, canSee: Boolean(sight?.ok), cantSeeReason: sight?.ok ? null : (sight?.reason || "no model here can look at pictures"), run: status(batch) };
  }

  // the owner's caption (empty clears it: the row is then empty and the helper may fill it)
  async function setUser(batch, name, text) {
    const l = await listPictures(batch);
    if (!l || !l.files.some((f) => f.rel === name)) throw new Error("no such picture or video in this batch");
    const t = String(text ?? "").replace(/\s+/g, " ").trim();
    await mutate(batch, (d) => {
      const prev = d.files[name];
      const helper = prev?.source === "helper" ? prev.text : prev?.helper;
      d.files[name] = { text: t, source: "user", at: now(), cleared: t === "", ...(t === "" ? { suppressSidecar: true } : {}), ...(helper ? { helper } : {}) };
    });
    return { ok: true };
  }
  // "Use the helper's": drop the owner's typed caption and bring back the last helper text (if there was one)
  async function useHelper(batch, name) {
    let restored = false;
    await mutate(batch, (d) => {
      const prev = d.files[name];
      if (prev?.helper) { d.files[name] = { text: prev.helper, source: "helper", at: now() }; restored = true; } else if (prev) delete d.files[name];
    });
    return { ok: true, restored };
  }
  async function setSettings(batch, s) {
    await mutate(batch, (d) => { d.settings = { ...d.settings, ...Object.fromEntries(Object.entries(s).filter(([, v]) => v !== undefined)) }; });
  }

  function status(batch) {
    const r = runs.get(batch);
    return r ? { status: r.status, total: r.total, done: r.done, failed: r.failed, declined: r.declined, current: r.current || null, error: r.error || null } : null;
  }

  async function oneFile({ batch, f, kind, trigger, concept, focus, signal, again = 0 }) {
    let content;
    if (kind === "videos") {
      const urls = await frameUrls(f.path, signal, VIDEO_FRAMES);
      if (!urls?.length) throw new Error("no frames could be taken from the clip");
      content = [...urls.flatMap((u, i) => [{ type: "text", text: `Frame ${i + 1} of ${urls.length}:` }, { type: "image_url", image_url: { url: u } }]), { type: "text", text: buildPrompt({ concept, trigger, focus, kind: "video", frames: urls.length, again }) }];
    } else {
      const url = await pictureUrl(f.path, signal);
      content = [{ type: "image_url", image_url: { url } }, { type: "text", text: buildPrompt({ concept, trigger, focus, kind: "image", again }) }];
    }
    return see([{ role: "user", content }], { signal, maxTokens: 300 });
  }

  // Start a run. only: names to consider (default every picture and video of the batch); redo: replace helper captions too.
  // The run never touches a file that has an owner's caption. Returns { ok, promise } (the promise settles when the run ends).
  async function run({ batch, concept = "auto", trigger = "", focus = "", redo = false, only = null }) {
    const sight = await Promise.resolve(canSee());
    if (!sight?.ok) return { ok: false, status: 409, reason: sight?.reason || "no model here can look at pictures" };
    const note = focusText(focus);
    if (note.length > MAX_FOCUS_CHARS) return { ok: false, status: 400, reason: `the focus note is limited to ${MAX_FOCUS_CHARS} characters and has ${note.length}: shorten it (it is never cut)` };
    if (busy) return { ok: false, status: 409, busy: true, reason: "a caption run is already going; one at a time" };
    busy = batch; // claimed in the same step as the check: two calls can no longer both pass it across the awaits below (refuter F2)
    let started = false;
    try {
    const l = await listPictures(batch);
    if (!l) return { ok: false, status: 404, reason: "no such batch" };
    const trig = String(trigger || "").trim().replace(/[^A-Za-z0-9_-]/g, "") || "subject";
    const cpt = CONCEPTS.includes(concept) ? concept : "auto";
    await mutate(batch, (dd) => { const g = (only && only[0] && only[0].includes("/")) ? only[0].slice(0, only[0].indexOf("/")) : ""; dd.settings = { ...dd.settings, concept: cpt, trigger: trig, focus: note, groups: { ...(dd.settings.groups || {}), [g]: { concept: cpt, trigger: trig, focus: note } } }; });
    const d = await load(batch);
    const todo = [];
    for (const f of l.files) {
      if (only && !only.includes(f.rel)) continue;
      const e = d.files[f.rel], side = await sidecarText(batch, f.rel, l.all);
      if (e?.source === "user" && !e.cleared) continue;          // the owner's typed caption: never
      if (side && !e?.suppressSidecar) continue;                 // an uploaded sidecar: never (unless the owner cleared that row)
      if (e?.source === "helper" && e.text && !redo) continue;     // already helped (redo replaces only these)
      todo.push(f);
    }
    const r = { status: "running", total: todo.length, done: 0, failed: 0, declined: 0, current: null, abort: new AbortController() };
    runs.set(batch, r); started = true;
    r.promise = (async () => {
      try {
        for (const f of todo) {
          if (r.abort.signal.aborted) { r.status = "cancelled"; break; }
          r.current = f.rel;
          try {
            let raw = await oneFile({ batch, f, kind: f.kind, trigger: trig, concept: cpt, focus: note, signal: r.abort.signal });
            if (r.abort.signal.aborted) { r.status = "cancelled"; break; }
            let c = cleanCaption(raw, trig);
            if (c.tooLong) { // over the word limit: asked ONCE more, with its count; never cut (27-Nov, the owner's rule NEVER TRUNCATE)
              raw = await oneFile({ batch, f, kind: f.kind, trigger: trig, concept: cpt, focus: note, signal: r.abort.signal, again: c.words });
              if (r.abort.signal.aborted) { r.status = "cancelled"; break; }
              const firstWords = c.words;
              c = cleanCaption(raw, trig);
              if (c.tooLong) c = { ...c, firstWords };
            }
            await mutate(batch, (dd) => {
              const prev = dd.files[f.rel];
              if (prev?.source === "user" && !prev.cleared) return; // the owner typed while the helper was looking: theirs wins
              const keep = prev?.suppressSidecar ? { suppressSidecar: true } : {};
              if (c.ok) dd.files[f.rel] = { text: c.text, source: "helper", at: now(), ...keep };
              else if (c.tooLong) dd.files[f.rel] = { text: "", source: "helper", declined: true, tooLong: [c.firstWords, c.words], at: now(), ...keep }; // left to the owner, with a plain note on the page
              else dd.files[f.rel] = { text: "", source: "helper", declined: true, at: now(), ...keep };
            });
            if (c.ok) r.done++; else r.declined++;
          } catch (e) {
            if (r.abort.signal.aborted) { r.status = "cancelled"; break; }
            r.failed++; log(`caption failed for one file: ${e.name || "Error"}`);
          }
        }
        if (r.status === "running") r.status = "done";
      } catch (e) { r.status = "failed"; r.error = e.message; }
      finally {
        r.current = null; busy = null;
        try { await audit("finetune-captions", { batch, files: r.total, done: r.done, failed: r.failed + r.declined }); } catch { /* the audit is best effort */ }
      }
      return status(batch);
    })();
    return { ok: true, status: 202, run: status(batch), promise: r.promise };
    } finally { if (!started) busy = null; } // a run that never started gives the claim back
  }
  function cancel(batch) { const r = runs.get(batch); if (!r || r.status !== "running") return { ok: false, reason: "no caption run is going for this batch" }; r.abort.abort(); return { ok: true }; }

  // what each file's caption will be at training time: { name: { text, source } } (the trigger-only fallback is the recipe's)
  async function finalFor(batch) {
    const l = await listPictures(batch);
    if (!l) return {};
    const d = await load(batch), out = {};
    for (const f of l.files) { const eff = effective(d.files[f.rel], await sidecarText(batch, f.rel, l.all)); if (eff.text) out[f.rel] = eff; }
    return out;
  }

  // a thumbnail (JPEG), cached in <batch>\.thumbs; the name must be a picture or video of the batch
  async function thumbOf(batch, name, signal) {
    const l = await listPictures(batch);
    const f = l?.files.find((x) => x.rel === name);
    if (!f) return null;
    const dir = W.join(dirOf(batch), ".thumbs"), cache = W.join(dir, `${name.replace(/\//g, "__")}.jpg`);
    try { return await fsx.readFile(cache); } catch { /* make it */ }
    const buf = await thumb(f.path, signal, f.kind);
    if (buf?.length) { await fsx.mkdir(dir, { recursive: true }); await fsx.writeFile(cache, buf).catch(() => {}); }
    return buf;
  }

  return { rows, setUser, useHelper, run, cancel, status, finalFor, thumbOf, setSettings, load, canSee: () => Promise.resolve(canSee()) };
}
