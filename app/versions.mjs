// Versions, states and duplicates of a corpus of records, and what of it goes into training (corpus/versions.py).
//
//   GET  /api/corpora/<id>/versions            everything the page shows; ?brief=1 only what the corpus page shows
//   POST /api/corpora/<id>/versions/count      {select}: the same counts under a choice that is not saved
//   POST /api/corpora/<id>/versions/list       {select, state, source, ..., offset}: the documents behind a number
//   GET  /api/corpora/<id>/versions/work       ?key=: every version of the same work
//   GET  /api/corpora/<id>/versions/asat       ?key=&date=: the version in force on a day
//   GET  /api/corpora/<id>/versions/diff       ?a=&b=: the passages that changed between two versions
//   PUT  /api/corpora/<id>/versions/select     {select}: save what goes into training
//   POST /api/corpora/<id>/versions/rules      {index, silentMeans} or {source, field, word, state}: how a publisher is read
//   POST /api/corpora/<id>/versions/facts      {add: {...}} or {remove, note}: something the owner states about a law
//   POST /api/corpora/<id>/versions/derive     work the states out again from what was read
//   POST /api/corpora/<id>/versions/read       read the corpus again (a run, like reading new documents)
//   POST /api/corpora/<id>/versions/tokens     count tokens on a sample (a run)
//
// Everything that writes works only on the PC the program runs on. The only part of corpus.json changed here is its
// "versions" block. Nothing in the corpus folder is written and no document's text is changed.
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { sendJson, readJson, isLoopbackAddress } from "./http.mjs";
import { readJsonFile, writeJsonFile, expandPath } from "./settings.mjs";
import { createTokenizers } from "./tokenizers.mjs";

// what the corpus page's own read trains on when nothing has been chosen: every usable document, exact copies once
const UNSAVED = { duplicates: "drop" };
const SELECT_KEYS = ["states", "duplicates", "covered", "unchangedRepeats", "off", "history"];
const LIST_FILTERS = { state: "--state", source: "--source", jurisdiction: "--jurisdiction", doc_type: "--doc-type", language: "--language", only: "--only", set: "--set", why: "--why", q: "--q" };
const WRITES = new Set(["select", "rules", "facts", "derive", "read", "tokens"]);

const PLAIN = (v) => v && typeof v === "object" && !Array.isArray(v);
const text = (v, n = 500) => String(v ?? "").trim().slice(0, n);
const lastLine = (out) => String(out).split(/\r?\n/).reverse().map((l) => { try { return JSON.parse(l); } catch { return null; } }).find((o) => o?.result)?.result;
// a refusal of the engine, in words for a person
const said = (message) => String(message || "")
  .replace(/^the rules are wrong: /, "The corpus definition has a mistake: ")
  .replace(/run derive( again)?/g, "press Work it out again")
  .replace(/run build( again| first)?/g, "press Read again");

export function createVersions(ctx, api, { tokenizers } = {}) { // tokenizers: the library, for the tests

  const { settings } = ctx;
  const { corpora, runs } = api;
  const library = tokenizers || (() => createTokenizers({ settings }).list().have);
  const tool = path.join(settings.root, "corpus", "versions.py");
  const dbOf = (id) => path.join(corpora.dirOf(id), "versions.db");
  const python = () => settings.python.train || "python";
  const argv = (id, command, extra = []) => [python(), "-I", "-X", "utf8", tool, command, "--def", corpora.resolved(id).file, "--data", corpora.dirOf(id), ...extra];

  function ask(id, command, extra = [], timeout = 20 * 60_000) {
    const [exe, ...args] = argv(id, command, extra);
    return new Promise((resolve, reject) => {
      execFile(exe, args, { windowsHide: true, timeout, maxBuffer: 64 * 1024 * 1024, env: { ...process.env, PYTHONIOENCODING: "utf-8" } }, (err, stdout, stderr) => {
        const result = lastLine(stdout);
        // check answers ok: false when it has something to report, which is an answer and not a failure
        if (result && (result.ok !== false || result.problems)) return resolve(result);
        reject(new Error(said(result?.error || String(stderr || err?.message || "the versions tool gave no answer").trim().split(/\r?\n/).slice(-2).join(" "))));
      });
    });
  }

  // a choice that is not saved is handed to the engine in a file of its own, removed afterwards
  async function withSelect(id, select, work) {
    if (select === null) return work([]);
    const file = path.join(corpora.dirOf(id), `versions-select-${process.pid}-${Math.random().toString(36).slice(2, 8)}.json`);
    writeJsonFile(file, select);
    try { return await work(["--select", file]); } finally { fs.rmSync(file, { force: true }); }
  }
  const tidySelect = (s) => {
    if (!PLAIN(s)) throw new Error("say what goes into training");
    const bad = Object.keys(s).filter((k) => !SELECT_KEYS.includes(k));
    if (bad.length) throw new Error(`unknown part of the choice: ${bad.join(", ")}`);
    return s;
  };

  const block = (c) => (PLAIN(c.versions) ? c.versions : {});
  const applies = (c) => c.kind === "records" && Array.isArray(block(c).sources) && block(c).sources.length > 0;
  const savedSelect = (c) => (PLAIN(block(c).select) ? block(c).select : null);
  const running = (id) => runs.active().find((r) => r.type === "versions" && r.corpus === id) || null;
  const busyWith = (id) => runs.active().find((r) => r.corpus === id && r.lane === "light") || null;

  // ---------------------------------------------------------------- the tokeniser of the corpus's base model
  const same = (a, b) => { try { return fs.statSync(a).size === fs.statSync(b).size && fs.readFileSync(a).equals(fs.readFileSync(b)); } catch { return false; } };
  function tokenizerFor(c) {
    if (!c.baseModel) return { found: null, baseModel: "", missing: "No base model is chosen for this corpus, so tokens cannot be counted. Characters are shown." };
    const base = expandPath(c.baseModel, settings.root);
    const have = library().filter((t) => fs.existsSync(path.join(t.folder, "tokenizer.json")));
    const from = base.toLowerCase();
    const found = have.find((t) => [from, path.join(from, "tokenizer-compat")].includes(String(t.source || "").toLowerCase().replace(/^from the model in /, "")))
      || have.find((t) => [base, path.join(base, "tokenizer-compat")].some((dir) => same(path.join(dir, "tokenizer.json"), path.join(t.folder, "tokenizer.json"))));
    if (found) return { found: { id: found.id, name: found.name, folder: found.folder }, baseModel: path.basename(base), missing: "" };
    const compat = path.join(base, "tokenizer-compat");
    const at = fs.existsSync(path.join(base, "tokenizer.json")) ? base : fs.existsSync(path.join(compat, "tokenizer.json")) ? compat : "";
    return { found: null, baseModel: path.basename(base), missing: `The tokeniser of ${path.basename(base)} is not in the tokeniser library, so only characters are shown. Add it in the Library, under Tokenisers${at ? `, from ${at}` : ""}.` };
  }

  // ---------------------------------------------------------------- what the page shows
  function head(c, local) {
    const run = running(c.id);
    const last = run ? null : runs.list().find((r) => r.type === "versions" && r.corpus === c.id);
    return {
      corpus: { id: c.id, name: c.name, kind: c.kind, licenceNeeded: c.licenceNeeded || "exclude", languages: c.languages || [], baseModel: c.baseModel || "" },
      local, applies: applies(c), saved: savedSelect(c) !== null, select: savedSelect(c) || UNSAVED,
      running: run ? { id: run.id, stage: run.progress?.stage || run.status, progress: run.progress?.percent ?? null } : null,
      failed: last?.status === "failed" ? said(last.error) : null,
    };
  }
  // what the corpus page already knows: counted by corpus/catalogue.py, which drops exact copies on its own
  function counted(c) {
    const s = corpora.cached(c.id, "status");
    if (!s?.built) return s?.index?.papers ? { listed: s.index.papers } : null; // a paper list still being made
    const copies = (s.problems || []).find(([why]) => why === "duplicate");
    // what a training takes when nothing has been chosen: the usable ones without those kept for testing
    return { trains: s.usable === undefined ? null : s.usable - (s.heldBack || 0), usable: s.usable ?? null, usableChars: s.usableChars ?? null, total: s.total ?? s.kept ?? null, exactCopies: copies ? copies[1] : c.kind === "records" || c.kind === "folder" ? 0 : null };
  }

  async function view(c, { local = true, brief = false } = {}) {
    const out = head(c, local);
    out.catalogue = counted(c);
    if (!out.applies) return out;
    // with nothing chosen the page says what training takes today, which only the corpus's own count knows
    if (!out.saved && !out.catalogue && fs.existsSync(path.join(corpora.dirOf(c.id), "catalogue.db"))) { await corpora.status(c.id).catch(() => {}); out.catalogue = counted(c); }
    if (!fs.existsSync(dbOf(c.id))) return { ...out, built: false, problem: "" };
    const unsaved = out.saved ? null : UNSAVED;
    try {
      const data = await withSelect(c.id, unsaved, (extra) => ask(c.id, "overview", [...extra, ...(brief ? ["--brief"] : [])]));
      if (brief) return { ...out, built: true, total: data.total };
      return { ...out, built: true, data, tokenizer: tokenizerFor(c) };
    } catch (e) {
      // a list made by an earlier version of the program only needs working out again
      return { ...out, built: false, problem: e.message, needsDerive: /Work it out again/.test(e.message) };
    }
  }

  const count = (c, select) => withSelect(c.id, tidySelect(select), (extra) => ask(c.id, "overview", [...extra, "--brief"]));

  async function list(c, body) {
    const extra = [];
    for (const [key, flag] of Object.entries(LIST_FILTERS)) if (body[key] !== undefined && body[key] !== null && body[key] !== "") extra.push(`${flag}=${text(body[key], 300)}`);
    extra.push(`--limit=50`, `--offset=${Math.max(0, Math.floor(Number(body.offset) || 0))}`);
    const select = body.select ? tidySelect(body.select) : savedSelect(c) ? null : UNSAVED;
    return withSelect(c.id, select, (chosen) => ask(c.id, "list", [...extra, ...chosen]));
  }

  // ---------------------------------------------------------------- what writes
  const lines = new Map(); // corpus id -> the change in hand: two changes of one corpus never overlap
  function inTurn(id, work) {
    const next = (lines.get(id) || Promise.resolve()).then(work, work);
    lines.set(id, next.catch(() => {}));
    return next;
  }
  const defFile = (id) => path.join(corpora.dirOf(id), "corpus.json");
  function writeBlock(id, next) {
    const def = readJsonFile(defFile(id));
    writeJsonFile(defFile(id), { ...def, versions: next });
    corpora.forget(id); // the corpus page counts again with the new choice
  }
  const free = (id) => { if (busyWith(id)) throw new Error("This corpus is being read at the moment. Try again when that is done."); };

  async function saveSelect(c, select) {
    free(c.id);
    tidySelect(select);
    if (fs.existsSync(dbOf(c.id))) await count(c, select); // the engine refuses a choice that makes no sense
    writeBlock(c.id, { ...block(corpora.need(c.id)), select });
  }

  // change how the corpus is read, work the states out again, and put the old reading back when that cannot be done
  async function changeReading(id, edit) {
    free(id);
    const was = block(corpora.need(id));
    const next = structuredClone(was);
    edit(next);
    writeBlock(id, next);
    try {
      fs.rmSync(path.join(corpora.dirOf(id), "STOP"), { force: true });
      return await ask(id, "derive");
    } catch (e) {
      writeBlock(id, { ...was, select: block(corpora.need(id)).select });
      throw e;
    }
  }

  function setRule(rules, body) {
    const sources = rules.sources || [];
    if (body.silentMeans !== undefined) {
      const rule = sources[body.index];
      if (!rule) throw new Error("no such rule");
      if (!["current", "unknown"].includes(body.silentMeans)) throw new Error("silence means either in force or not stated");
      rule.silentMeans = body.silentMeans;
      return;
    }
    const source = text(body.source, 200), field = text(body.field, 100), word = text(body.word, 200), state = body.state;
    const named = sources.filter((r) => r.name === source);
    if (!named.length || !field || !word) throw new Error("say which source and which word");
    for (const rule of named) {
      const words = { ...(rule.words || {}) }, table = { ...(words[field] || {}) };
      for (const k of Object.keys(table)) if (k.toLowerCase() === word.toLowerCase()) delete table[k];
      if (state !== null && state !== "") table[word] = String(state); // empty: back to what the rules say
      if (Object.keys(table).length) words[field] = table; else delete words[field];
      if (Object.keys(words).length) rule.words = words; else delete rule.words;
    }
  }

  function setFact(rules, body) {
    const facts = [...(rules.overrides || [])];
    if (body.remove !== undefined) {
      const i = Number(body.remove);
      if (!facts[i] || (facts[i].note || "") !== (body.note || "")) throw new Error("that stated fact has changed in the meantime: look again");
      facts.splice(i, 1);
    } else {
      const a = PLAIN(body.add) ? body.add : {};
      const validTo = text(a.valid_to, 10), note = text(a.note), source = text(a.from), replaced = text(a.replaced_by);
      if (!/^\d{4}-\d\d-\d\d$/.test(validTo)) throw new Error("give the last day it was in force");
      if (!note) throw new Error("say why");
      if (!source) throw new Error("say where the fact comes from");
      const named = (rules.sources || []).some((r) => r.name === a.source);
      const about = named && a.work ? { work: { source: String(a.source), name: String(a.work) } } : a.key ? { match: { key: String(a.key) } } : null;
      if (!about) throw new Error("say which document it is about");
      facts.push({ ...about, state: "ended", valid_to: validTo, ...(replaced ? { replaced_by: replaced } : {}), note, source });
    }
    if (facts.length) rules.overrides = facts; else delete rules.overrides;
  }

  function startRun(c, { read }) {
    free(c.id);
    const tokenizer = tokenizerFor(c);
    if (!read && !tokenizer.found) throw new Error(tokenizer.missing);
    if (!read && !fs.existsSync(dbOf(c.id))) throw new Error("Read the corpus first.");
    const stopFile = path.join(corpora.dirOf(c.id), "STOP");
    const tokens = tokenizer.found && { name: "tokens", label: "Counting tokens on a sample", needsResult: true, allowFail: read, stopFile,
      argv: argv(c.id, "tokens", ["--tokenizer", tokenizer.found.folder, "--name", tokenizer.found.name]) };
    return runs.create({ type: "versions", lane: "light", corpus: c.id, title: `${read ? "Sort versions and duplicates" : "Count tokens"}: ${c.name}`,
      steps: () => [
        ...(read ? [
          { name: "scan", label: "Checking the documents", needsResult: true, argv: corpora.toolArgs(c.id, "scan") },
          { name: "versions", label: "Working out versions, states and copies", needsResult: true, stopFile, argv: argv(c.id, "build") },
        ] : []),
        ...(tokens ? [tokens] : []),
      ] });
  }

  // ---------------------------------------------------------------- the routes
  async function handle(req, url, c, what, local) {
    const q = (name) => url.searchParams.get(name) || "";
    if (req.method === "GET") {
      if (!what) return await view(c, { local, brief: q("brief") === "1" });
      if (!applies(c)) return { code: 400, error: "this corpus has no version rules" };
      if (what === "work") return await ask(c.id, "work", [`--key=${q("key")}`]);
      if (what === "asat") return await ask(c.id, "asat", [`--key=${q("key")}`, `--date=${q("date")}`]);
      if (what === "diff") return await ask(c.id, "diff", [`--key=${q("a")}`, `--key=${q("b")}`]);
      return null;
    }
    if (!applies(c)) return { code: 400, error: "this corpus has no version rules" };
    if (WRITES.has(what) && !local) return { code: 403, error: "this can only be changed on the PC the program runs on" };
    const body = await readJson(req, 100_000);
    if (req.method === "PUT" && what === "select") { await inTurn(c.id, () => saveSelect(c, body.select)); return await view(corpora.need(c.id), { local }); }
    if (req.method !== "POST") return null;
    if (what === "count") return await count(c, body.select);
    if (what === "list") return await list(c, body);
    if (what === "rules") { await inTurn(c.id, () => changeReading(c.id, (r) => setRule(r, body))); return await view(corpora.need(c.id), { local }); }
    if (what === "facts") { await inTurn(c.id, () => changeReading(c.id, (r) => setFact(r, body))); return await view(corpora.need(c.id), { local }); }
    if (what === "derive") {
      await inTurn(c.id, async () => { free(c.id); fs.rmSync(path.join(corpora.dirOf(c.id), "STOP"), { force: true }); await ask(c.id, "derive"); corpora.forget(c.id); });
      return await view(corpora.need(c.id), { local });
    }
    if (what === "read" || what === "tokens") { const run = await inTurn(c.id, async () => startRun(corpora.need(c.id), { read: what === "read" })); return { run: { id: run.id } }; }
    return null;
  }

  async function route(req, res, url) {
    const m = /^\/api\/corpora\/([A-Za-z0-9_-]+)\/versions(?:\/([a-z]+))?$/.exec(url.pathname);
    if (!m) return false;
    let out;
    try {
      const c = corpora.get(m[1]);
      out = c ? (await handle(req, url, c, m[2] || "", isLoopbackAddress(req.socket.remoteAddress))) || { code: 404, error: "nothing here" } : { code: 404, error: "no such corpus" };
    } catch (e) { out = { code: 400, error: said(e.message) }; }
    if (out.error && out.code) { req.resume?.(); sendJson(res, out.code, { status: "error", response: out.error }); }
    else sendJson(res, 200, { ...out, status: "success" });
    return true;
  }

  return { route, view, tokenizerFor };
}
