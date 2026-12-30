// TASK-271 Part B: the router. Pure. A model entry (or "auto") plus the uploaded files -> a plan: jobs[] (one per kind trained),
// ignored[] (each file with its reason), warnings[]. Nothing here touches the disk or the GPU.
import path from "node:path";
import { KIND_EXT, normalizeSettings, slugName } from "./recipes.mjs";

export const DEFAULT_CAPS = Object.freeze({ files: 2000, bytes: 50 * 1024 ** 3, videoMinutes: 60 });
// the owner's focus note for the caption helper: one longer than this is REFUSED with a plain note (the plan blocks the job; a helper run says so), never cut
export const MAX_FOCUS_CHARS = 500;
export const focusText = (s) => String(s ?? "").replace(/\s+/g, " ").trim();
const CONCEPT_SET = new Set(["auto", "person", "style", "motion", "object", "scene"]);
export const DOC_WARNING = "Training teaches style and wording. For facts, the agent's document search scored 84% against 54% for a fine-tuned model in our own test; keep using search for facts.";
export const AUTO_DEFAULTS = Object.freeze({
  text: { kind: "llm", family: "qwen35", nameRe: /(^|[^0-9])9b/i, label: "Qwen3.5-9B" },
  image: { kind: "image", family: "krea2", nameRe: /./, label: "Lustify Krea 2" },
  video: { kind: "video", family: "wan22-i2v-14b", nameRe: /fp16/i, label: "Wan 2.2 I2V 14B" },
  audio: { kind: "audio", family: "ace-step", nameRe: /xl-sft/i, label: "ACE-Step XL-sft" },
});
const KIND_FOR_EXT = (() => { const m = new Map(); for (const [k, list] of Object.entries(KIND_EXT)) for (const e of list) m.set(e, k); return m; })();
export const extOf = (name) => path.extname(String(name)).slice(1).toLowerCase();
export const stemOf = (name) => path.basename(String(name), path.extname(String(name))).toLowerCase();
export const kindOfFile = (name) => KIND_FOR_EXT.get(extOf(name)) || null;

// the model's own kind -> the data kind it learns from
const MODEL_DATA = { llm: ["documents", "chat"], image: ["images"], video: ["videos"], audio: ["audio"] };
const JOB_KIND = { llm: "text", image: "image", video: "video", audio: "audio" };
const KIND_OF_JOB = { documents: "text", chat: "text", images: "image", videos: "video", audio: "audio" };

const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const mins = (m) => (m < 1 ? "under a minute" : m < 60 ? `${Math.round(m)} min` : `${(m / 60).toFixed(1)} h`);

// size estimates when a probe is not available (bytes -> minutes), flagged as estimates
const videoMinutesOf = (f) => (Number.isFinite(f.seconds) ? f.seconds / 60 : f.size / (1.2 * 1024 * 1024) / 60);
const audioMinutesOf = (f) => (Number.isFinite(f.seconds) ? f.seconds / 60 : f.size / (0.18 * 1024 * 1024) / 60);
const charsOf = (f) => {
  if (Number.isFinite(f.chars)) return f.chars;
  const e = extOf(f.name);
  if (e === "pdf") return Math.max(1, Math.round(f.size / 75_000)) * 2500;
  if (e === "docx") return Math.round(f.size * 2.2);
  return f.size;
};
const pagesOf = (f) => (extOf(f.name) === "pdf" ? Math.max(1, Math.round(f.size / 75_000)) : Math.max(1, Math.round(charsOf(f) / 2500)));

// sort the files into kinds, pair captions, say why anything is ignored
export function classifyFiles(files = []) {
  const ignored = [], by = { images: [], videos: [], audio: [], documents: [], chat: [] }, captions = new Map();
  const mediaStems = new Set(); // "<folder>|<stem>": a caption .txt pairs with a picture or video of the SAME folder only
  const fk = (f) => `${f.folder || ""}|`;
  for (const f of files) { const k = kindOfFile(f.name); if (k === "images" || k === "videos") mediaStems.add(fk(f) + stemOf(f.name)); }
  const captionFiles = [];
  for (const f of files) {
    const k = kindOfFile(f.name);
    if (!k) { ignored.push({ name: f.name, reason: `not a kind of file the finetuner reads (${extOf(f.name) || "no extension"})` }); continue; }
    if (!(f.size > 0)) { ignored.push({ name: f.name, reason: "the file is empty" }); continue; }
    if (extOf(f.name) === "txt" && mediaStems.has(fk(f) + stemOf(f.name))) { captionFiles.push(f); continue; }
    by[k].push({ ...f, kind: k });
  }
  // a .txt with the same stem as an image or video is that file's caption, not a document
  for (const c of captionFiles) {
    const owner = [...by.images, ...by.videos].find((m) => (m.folder || "") === (c.folder || "") && stemOf(m.name) === stemOf(c.name));
    if (owner) { owner.caption = c.path || c.name; owner.captionName = c.name; captions.set(owner.rel || owner.name, c.name); }
    else by.documents.push({ ...c, kind: "documents" });
  }
  return { by, ignored, captions };
}

function capsRefusal(files, by, caps) {
  const usable = Object.values(by).reduce((n, l) => n + l.length, 0);
  const bytes = files.reduce((n, f) => n + (f.size || 0), 0);
  if (files.length > caps.files) return `too many files: ${files.length} (the limit is ${caps.files} per batch)`;
  if (bytes > caps.bytes) return `too much data: ${(bytes / 1024 ** 3).toFixed(1)} GB (the limit is ${(caps.bytes / 1024 ** 3).toFixed(0)} GB per batch)`;
  const vm = by.videos.reduce((n, f) => n + videoMinutesOf(f), 0);
  if (vm > caps.videoMinutes) return `too much video: about ${Math.round(vm)} minutes (the limit is ${caps.videoMinutes} minutes per batch)`;
  return usable ? null : null;
}

// a caption that stands: the batch's own answer (the owner's or the helper's text) when the caller gives one, else the paired .txt
const hasCaption = (f) => (typeof f.captionText === "string" ? f.captionText.trim() !== "" : Boolean(f.caption));
function summaryFor(jobKind, by) {
  if (jobKind === "text") {
    const docs = by.documents, chat = by.chat;
    return { documents: docs.length, chatFiles: chat.length, characters: docs.reduce((n, f) => n + charsOf(f), 0), pages: docs.reduce((n, f) => n + pagesOf(f), 0), chatRows: chat.reduce((n, f) => n + (Number.isFinite(f.rows) ? f.rows : Math.max(1, Math.round(f.size / 700))), 0), bytes: [...docs, ...chat].reduce((n, f) => n + f.size, 0), estimated: true };
  }
  if (jobKind === "image") return { images: by.images.length, captioned: by.images.filter(hasCaption).length, bytes: by.images.reduce((n, f) => n + f.size, 0) };
  if (jobKind === "video") return { videos: by.videos.length, captioned: by.videos.filter(hasCaption).length, minutes: Math.round(by.videos.reduce((n, f) => n + videoMinutesOf(f), 0) * 10) / 10, bytes: by.videos.reduce((n, f) => n + f.size, 0), estimated: by.videos.some((f) => !Number.isFinite(f.seconds)) };
  return { audio: by.audio.length, minutes: Math.round(by.audio.reduce((n, f) => n + audioMinutesOf(f), 0) * 10) / 10, bytes: by.audio.reduce((n, f) => n + f.size, 0), estimated: by.audio.some((f) => !Number.isFinite(f.seconds)) };
}

const sentenceOf = (job) => {
  const s = job.summary, m = job.model.name;
  const data = job.kind === "text" ? [s.documents ? plural(s.documents, "document") + ` (about ${s.characters.toLocaleString("en-GB")} characters)` : "", s.chatFiles ? plural(s.chatFiles, "chat file") : ""].filter(Boolean).join(" and ")
    : job.kind === "image" ? `${plural(s.images, "picture")}${s.captioned ? `, ${s.captioned} with captions` : ""}`
      : job.kind === "video" ? `${plural(s.videos, "video clip")} (about ${s.minutes} minutes)` : `${plural(s.audio, "audio file")} (about ${s.minutes} minutes)`;
  const what = job.kind === "text" ? "a text LoRA, then a new chat model" : job.kind === "image" ? "a picture LoRA" : job.kind === "video" ? "a video LoRA" : "an audio LoRA";
  return `Will train ${what} on ${m} with ${data}. The chat is paused while this trains, ${job.estimate.text}.`;
};

// Pick the default entry for a kind: the first ready one of the default family
export function pickDefault(models, which) {
  const d = AUTO_DEFAULTS[which];
  const list = models.filter((m) => m.kind === d.kind && m.family === d.family);
  const named = list.filter((m) => d.nameRe.test(`${m.name} ${m.path}`) && !/fp8/i.test(m.name));
  const pool = (named.length ? named : list).slice().sort((x, y) => Number(x.runOnly) - Number(y.runOnly)); // the 16-bit copy first
  const ready = pool.find((m) => m.status === "ready");
  return { model: ready || null, reason: ready ? null : list.length ? `${d.label} is not ready: ${(named[0] || list[0]).reason}` : `${d.label} is not on this PC` };
}

// recipes: { get(id) }, models: the registry's entries
export function route({ model = "auto", files = [], name = "", models = [], recipes, caps = {}, now = () => Date.now(), settings = {}, trigger: triggerIn = "", concept = "auto", focus = "", helper = { canSee: false, reason: "" }, overrides = {}, order = [] }) {
  const cap = { ...DEFAULT_CAPS, ...caps };
  const jobName = slugName(name, `ft-${new Date(now()).toISOString().slice(0, 10).replace(/-/g, "")}`);
  const trigger = String(triggerIn || "").replace(/[^A-Za-z0-9_]/g, "") || jobName.replace(/-/g, "");
  const { by, ignored, captions } = classifyFiles(files);
  const warnings = [], jobs = [];
  const base = { ok: false, name: jobName, trigger, jobs, ignored, warnings, totals: { files: files.length, bytes: files.reduce((n, f) => n + (f.size || 0), 0) } };
  if (!files.length) return { ...base, reason: "there are no files to train on: add some first" };
  const refusal = capsRefusal(files, by, cap);
  if (refusal) return { ...base, reason: refusal };

  const chosen = model === "auto" ? null : (typeof model === "object" ? model : models.find((m) => m.id === model));
  if (model !== "auto" && !chosen) return { ...base, reason: "that model is not in the list" };

  const plans = []; // { jobKind, entry, byKinds, blockedReason }
  const ignore = (list, reason) => { for (const f of list) ignored.push({ name: f.rel || f.name, reason }); };
  // ONE JOB PER GROUP: a group is one folder x one kind of job (loose files are the group of folder "")
  const folderOf = (f) => f.folder || "";
  const folders = [...new Set(Object.values(by).flat().map(folderOf))].sort((a, b) => (a === "" ? -1 : b === "" ? 1 : a.localeCompare(b)));
  const inFolder = (k, fo) => by[k].filter((f) => folderOf(f) === fo);
  const allOf = (...kinds) => kinds.flatMap((k) => by[k]);

  if (chosen) {
    const mk = chosen.kind;
    const okKinds = MODEL_DATA[mk] || [];
    for (const k of Object.keys(by)) {
      if (okKinds.includes(k)) continue;
      if (!by[k].length) continue;
      let reason;
      if (mk === "llm") reason = chosen.vision && (k === "images" || k === "videos") ? "training the picture side of a chat model comes later" : `${chosen.name} is a chat model; pick an image, video or audio model or Auto`;
      else if (mk === "video" && k === "images") reason = recipes?.get(chosen.recipe)?.imageIgnoredReason || `${chosen.name} trains on video clips in this version`;
      else if (k === "documents" || k === "chat") reason = `${chosen.name} is ${mk === "image" ? "an image" : mk === "video" ? "a video" : "an audio"} model; documents and chat files teach a chat model: pick one or Auto`;
      else reason = `${chosen.name} is ${mk === "image" ? "an image" : mk === "video" ? "a video" : "an audio"} model and cannot learn from ${k === "images" ? "pictures" : k === "videos" ? "videos" : "audio"}: pick a matching model or Auto`;
      ignore(by[k], reason);
    }
    for (const fo of folders) if (okKinds.flatMap((k) => inFolder(k, fo)).length) plans.push({ jobKind: JOB_KIND[mk], entry: chosen, kinds: okKinds, folder: fo });
    if (!plans.length) return { ...base, reason: `nothing here can train ${chosen.name}: ${chosen.kind === "llm" ? "add documents (txt, md, pdf, docx, html, rtf) or a chat file (jsonl)" : chosen.kind === "image" ? "add pictures" : chosen.kind === "video" ? "add video clips" : "add audio files"}` };
  } else {
    const present = [...new Set(Object.entries(by).filter(([, l]) => l.length).map(([k]) => KIND_OF_JOB[k]))];
    if (!present.length) return { ...base, reason: "none of these files is something the finetuner can learn from" };
    const picked = {};
    for (const fo of folders) for (const which of ["text", "image", "video", "audio"]) {
      if (!present.includes(which)) continue;
      const kinds = Object.entries(KIND_OF_JOB).filter(([, w]) => w === which).map(([k]) => k);
      const files = kinds.flatMap((k) => inFolder(k, fo));
      if (!files.length) continue;
      const { model: entry, reason } = (picked[which] ||= pickDefault(models, which));
      if (!entry) { ignore(files, `Auto cannot pick a model for these: ${reason}`); continue; }
      plans.push({ jobKind: which, entry, kinds, folder: fo });
    }
    if (!plans.length) return { ...base, reason: "Auto found no ready model for these files (see the list of ignored files)" };
  }

  for (const p of plans) {
    const recipe = recipes?.get(p.entry.recipe);
    const sub = Object.fromEntries(Object.keys(by).map((k) => [k, p.kinds.includes(k) ? inFolder(k, p.folder) : []]));
    const summary = summaryFor(p.jobKind, sub);
    let blocked = null;
    if (!recipe) blocked = p.entry.reason || "no recipe for this model yet";
    else if (p.entry.status !== "ready") blocked = `${p.entry.name} is ${p.entry.status}: ${p.entry.reason}`;
    const defaults = recipe?.defaults ? recipe.defaults(summary, p.entry) : {};
    const jobSettings = recipe ? normalizeSettings(recipe, settings, defaults) : {};
    const estimate = recipe?.estimate ? recipe.estimate(summary, jobSettings, p.entry) : { minutes: null, text: "a time that is measured once it starts" };
    const items = p.kinds.flatMap((k) => sub[k]).map((f) => ({ name: f.name, folder: f.folder || "", rel: f.rel || f.name, path: f.path || null, size: f.size, kind: f.kind, caption: f.caption || null, captionName: f.captionName || null, captionText: typeof f.captionText === "string" ? f.captionText : null, captionSource: f.captionSource || null }));
    const job = { kind: p.jobKind, recipe: p.entry.recipe, model: pickModelFields(p.entry), summary, settings: jobSettings, estimate, vramMiB: recipe?.vramFor ? recipe.vramFor(p.entry, jobSettings) : null, ramGB: recipe?.ramGB ?? null, maxMinutes: recipe?.maxMinutes ?? 60, items, blocked, key: `${p.folder}|${p.jobKind}`, folder: p.folder, group: p.folder || "Loose files" };
    job.sentence = (p.folder ? `Folder "${p.folder}": ` : "") + sentenceOf(job);
    if (p.jobKind === "text" && summary.documents) warnings.push(DOC_WARNING);
    if (p.jobKind === "text" && summary.chatFiles && !summary.documents) job.sentence = job.sentence.replace("a text LoRA", "a text LoRA on your replies");
    if (p.entry.paramsB && p.jobKind === "text" && jobSettings.bits === 4 && p.entry.family === "qwen35") warnings.push("4-bit training is not recommended for this model family by Unsloth; results may be weaker.");
    if (recipe?.note) warnings.push(recipe.note);
    if (p.jobKind === "image" && p.entry.family === "krea2") warnings.push("Trained on the Lustify file, the model the LoRA will be used with; Krea's own guidance is to train on Raw and use the LoRA on Turbo.");
    if (p.jobKind === "image" && p.entry.family === "sdxl") warnings.push("A cancelled OneTrainer run is stopped hard: the last part-way save is kept, but the final save is lost.");
    const missing = (p.jobKind === "image" || p.jobKind === "video") ? items.filter((i) => !(typeof i.captionText === "string" ? i.captionText.trim() : i.caption)).length : 0;
    job.captions = { missing, helper: missing ? (helper.canSee ? "will" : "cannot") : null };
    if (missing && helper.canSee) job.sentence += ` ${missing} file${missing === 1 ? " has" : "s have"} no caption: the helper will caption ${missing === 1 ? "it" : "them"} first, then training.`;
    if (missing && !helper.canSee) warnings.push(`${missing} file${missing === 1 ? " has" : "s have"} no caption and no model here can look at pictures${helper.reason ? ` (${helper.reason})` : ""}: they train with the trigger word only.`);
    if (summary.estimated) warnings.push("Some sizes are estimates until the files are read (video and audio lengths, pages).");
    jobs.push(job);
  }
  // each job's name (default: its folder's), trigger word (default from the folder name: lower case, spaces to _, other characters dropped), concept and focus; made unique
  const slugTrigger = (s) => String(s || "").toLowerCase().replace(/ +/g, "_").replace(/[^a-z0-9_]/g, "");
  // the name typed at the top wins over the folder's (owner smoke 26-Nov: it was ignored whenever the files sat in a folder): one job takes it
  // as typed, several take it with their folder after it; a name typed on a job's own card still wins over both
  const typed = slugName(name, "");
  const fromTop = (j) => (!typed ? null : jobs.length === 1 || !j.folder ? typed : slugName(`${typed}-${j.folder}`, typed));
  const baseName = (j) => slugName(overrides[j.key]?.name, fromTop(j) || (j.folder ? slugName(j.folder, jobName) : jobName));
  const baseCount = {};
  for (const j of jobs) baseCount[baseName(j)] = (baseCount[baseName(j)] || 0) + 1;
  const usedN = new Set(), usedT = new Set();
  for (const j of jobs) {
    const ov = overrides[j.key] || {};
    let n = baseName(j); if (baseCount[n] > 1) n = `${n}-${j.kind}`;
    for (let i = 2; usedN.has(n); i++) n = `${baseName(j)}-${j.kind}-${i}`;
    usedN.add(n); j.name = n;
    // a result's name is kept to 40 characters for its files: a longer one is SAID in the plan, with the name used (27-Nov, NEVER TRUNCATE)
    const full = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
    const wanted = full(ov.name) || (typed ? (jobs.length === 1 || !j.folder ? full(name) : full(`${name}-${j.folder}`)) : full(j.folder));
    if (wanted.length > 40) warnings.push(`the name "${wanted}" is ${wanted.length} characters; a result's name is kept to 40 for its files, so this job is called "${n}": type a shorter name on its card to choose another`);
    let tr = String(ov.trigger || "").replace(/[^A-Za-z0-9_]/g, "") || (j.folder ? slugTrigger(j.folder) : trigger) || "subject";
    for (let i = 2; usedT.has(tr); i++) tr = `${tr.replace(/_[0-9]+$/, "")}_${i}`;
    usedT.add(tr); j.trigger = tr;
    j.concept = CONCEPT_SET.has(ov.concept) ? ov.concept : (CONCEPT_SET.has(concept) ? concept : "auto");
    j.focus = typeof ov.focus === "string" ? ov.focus : String(focus || "");
    if (focusText(j.focus).length > MAX_FOCUS_CHARS && !j.blocked) j.blocked = `the focus note for ${j.group} is limited to ${MAX_FOCUS_CHARS} characters and has ${focusText(j.focus).length}: shorten it (it is never cut)`;
    j.enabled = ov.skip !== true;
  }
  if (Array.isArray(order) && order.length) { const at = (j) => { const i = order.indexOf(j.key); return i < 0 ? 1e6 + jobs.indexOf(j) : i; }; jobs.sort((a, b) => at(a) - at(b)); }
  const live = jobs.filter((j) => j.enabled);
  const startable = live.length > 0 && live.every((j) => !j.blocked);
  const reasonBlocked = live.length === 0 && jobs.length ? "every job is unticked" : live.find((j) => j.blocked)?.blocked || null;
  return { ...base, ok: jobs.length > 0, startable, groups: folders.map((fo) => fo || "Loose files"), reason: jobs.length ? (startable ? null : reasonBlocked) : "nothing to train", captions: Object.fromEntries(captions), concept, focus: String(focus || ""), warnings: [...new Set(warnings)] };
}

const pickModelFields = (m) => ({ id: m.id, name: m.name, kind: m.kind, family: m.family, path: m.path, files: m.files, paramsB: m.paramsB, status: m.status, recipe: m.recipe, trainWith: m.trainWith || null, basePath: m.trainWith?.path || (m.runOnly ? null : m.path), vision: Boolean(m.vision), dtype: m.dtype || null });
