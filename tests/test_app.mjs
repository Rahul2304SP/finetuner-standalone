// The program end to end, on the processor only, with a tiny model: a corpus is made through the web API, read, trained
// from scratch, scored, put into use; then more documents arrive, a second run is scored against the first and offered.
// Also: stop and continue, and the refusals that protect money and settings. Nothing touches the graphics card, the
// network outside this PC, Vast, or your data folder.
//   node tests/test_app.mjs            (needs the training Python named in the settings, with torch and sentencepiece)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";

process.env.CUDA_VISIBLE_DEVICES = "-1"; // the card is never used here
process.env.OMP_NUM_THREADS = "4";
try { os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* fine */ }

const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-test-"));
process.env.FINETUNER_DATA = path.join(work, "data");

const { createApp } = await import("../server.mjs");
const { loadSettings, APP_ROOT } = await import("../app/settings.mjs");

// a stand-in for the card: runs the step at once
const gpu = {
  state: async () => ({ configured: "direct", mode: "direct", card: null, jobs: [] }),
  submit: (spec) => ({ id: "test", promise: spec.run({ signal: new AbortController().signal, track() {} }) }),
  cancel() {},
};
const settings = loadSettings();
settings.vast.keyFile = path.join(work, "vast_key");
settings.vast.fallbackKeyFile = path.join(work, "no_other_key"); // never the real one: a test must not call Vast

// documents: everyday sentences in random order, so every file differs
const passages = fs.readFileSync(path.join(APP_ROOT, "corpus", "ordinary.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).text);
let seed = 7;
const rand = (n) => (seed = (seed * 48271) % 2147483647) % n;
const docs = path.join(work, "docs");
fs.mkdirSync(docs);
const addDocs = (from, count) => {
  for (let i = from; i < from + count; i++) fs.writeFileSync(path.join(docs, `doc${i}.txt`), `Note number ${i}.\n\n${Array.from({ length: 4 }, () => passages[rand(passages.length)]).join("\n\n")}\n`);
};
addDocs(0, 80);

// a stand-in base model with a tokeniser of its own, so that counting tokens can be tried without touching the library
const baseModel = path.join(work, "base-model");
fs.mkdirSync(baseModel);
fs.writeFileSync(path.join(baseModel, "tokenizer.json"), JSON.stringify({ version: "1.0", truncation: null, padding: null, added_tokens: [], normalizer: null, pre_tokenizer: { type: "WhitespaceSplit" }, post_processor: null, decoder: null, model: { type: "WordLevel", vocab: { "[UNK]": 0 }, unk_token: "[UNK]" } }));
const tokenizers = () => [{ id: "tiny", name: "Tiny", folder: baseModel, source: `from the model in ${baseModel}` }];

const app = await createApp({ settings, overrides: { gpu, tokenizers }, log: (m) => console.error("server:", m) });
await new Promise((r) => app.server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${app.server.address().port}`;
const call = async (p, body, method = body === undefined ? "GET" : "POST", headers = {}) => {
  const res = await fetch(base + p, { method, headers: { Connection: "close", ...(body === undefined ? {} : { "Content-Type": "application/json" }), ...headers }, body: body === undefined ? undefined : JSON.stringify(body) });
  return { code: res.status, ...(await res.json()) };
};
const ok = async (p, body, method) => { const r = await call(p, body, method); assert.equal(r.status, "success", `${p}: ${r.response}`); return r; };
const finished = async (id, limit = 900_000) => {
  const from = Date.now();
  for (;;) {
    const r = await ok(`/api/runs/${id}`);
    if (!["queued", "running", "stopping"].includes(r.run.status)) return r;
    assert.ok(Date.now() - from < limit, `run ${id} is taking too long (${r.run.progress?.stage})`);
    await new Promise((x) => setTimeout(x, 500));
  }
};
let passed = 0;
const pass = (what) => { passed++; console.log(`PASS  ${what}`); };

try {
  assert.equal((await call("/api/corpora", { name: "Nowhere", kind: "folder", path: path.join(work, "no-such") })).code, 400);
  const made = await ok("/api/corpora", { name: "Test notes", kind: "folder", path: docs, method: "scratch", fetch: { script: "evil.py" } });
  const id = made.corpus.id;
  assert.equal(made.corpus.fetch, undefined, "a program to run cannot be set from the web page");
  pass("a new corpus, with no program accepted from the web");

  await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
  const st = (await ok(`/api/corpora/${id}/status`, {})).state;
  assert.ok(st.usable >= 70 && st.heldBack > 0 && st.waiting === st.usable - st.heldBack, JSON.stringify(st));
  pass(`read ${st.usable} documents, ${st.heldBack} held back`);

  const train = { size: "tiny", vocab: 600, sampleChars: 200000, ctx: 64, batch: 4, lr: 0.003, warmup: 5, maxSteps: 30, saveEvery: 10, evalEvery: 10, logEvery: 5, evalWindows: 8, heldDocs: 6 };
  const preview = await ok(`/api/corpora/${id}/preview`, { method: "scratch", settings: train });
  assert.deepEqual(preview.plan.steps.map((s) => s.label).slice(0, 3), ["Writing the training and held-back text", "Building the tokeniser", "Turning the text into tokens"]);
  assert.equal((await call(`/api/corpora/${id}/preview`, { method: "scratch", settings: { batch: 0 } })).code, 400);
  pass("the plan is shown before anything runs, and a wrong setting is refused");

  // a model of any size: the shape is worked out, a cluster gets one script, and a PC too small for it says so
  const big = { ...train, vocab: 32000, size: "custom", params: "1T" };
  const trillion = (await ok(`/api/corpora/${id}/preview`, { method: "scratch", cluster: true, settings: big })).plan;
  const words = trillion.steps.map((s) => s.label);
  assert.ok(words.at(-1).startsWith("Writing the script") && !words.includes("Pretraining"), words.join(", "));
  assert.match(trillion.title, /cluster \(1T\)/i);
  assert.ok(Math.abs(trillion.info.parameters / 1e12 - 1) < 0.03, String(trillion.info.parameters));
  const onePc = (await ok(`/api/corpora/${id}/preview`, { method: "scratch", settings: { ...big, params: "70B" } })).plan;
  assert.match(onePc.steps.find((s) => s.label === "Pretraining").command, /--size custom --shape moe,\d+,\d+,/);
  assert.equal((await call(`/api/corpora/${id}/preview`, { method: "scratch", settings: { ...big, params: "lots" } })).code, 400);
  const prepared = await finished((await ok(`/api/corpora/${id}/train`, { method: "scratch", cluster: true, settings: { ...train, size: "custom", params: "3M" } })).run.id);
  assert.equal(prepared.run.status, "done", `${prepared.run.error}\n${prepared.run.log.slice(-15).join("\n")}`);
  const script = fs.readFileSync(path.join(prepared.run.folder, "launch.sh"), "utf8");
  assert.ok(script.includes('torchrun --nnodes="$NODES"') && script.includes("--packed packed") && script.includes("--out model") && script.includes("--shape dense,") && !script.includes("\r"), script);
  assert.ok(fs.existsSync(path.join(prepared.run.folder, "packed", "meta.json")) && fs.existsSync(path.join(prepared.run.folder, "tok")));
  pass("any size: a 1T model is made ready for a cluster, with its script; a wrong size is refused");

  const first = await finished((await ok(`/api/corpora/${id}/train`, { method: "scratch", settings: train })).run.id);
  assert.equal(first.run.status, "done", `${first.run.error}\n${first.run.log.slice(-15).join("\n")}`);
  const points = (await ok(`/api/runs/${first.run.id}/metrics`)).points;
  assert.ok(points.some((p) => p.kind === "loss") && points.some((p) => p.kind === "held"), "loss figures for the dashboard");
  assert.ok(first.verdict.ok && first.verdict.scores.held.after > 0 && first.verdict.scores.ordinary.after > 0, JSON.stringify(first.verdict));
  pass(`first model trained and scored (held-back ${first.verdict.scores.held.after.toFixed(3)} bits per character)`);

  assert.equal((await ok(`/api/corpora/${id}`)).corpus.state.inUse, null);
  const used = await ok(`/api/runs/${first.run.id}/use`, {});
  assert.ok(used.inUse.trained > 0 && fs.existsSync(used.inUse.checkpoint));
  assert.equal((await call(`/api/runs/${first.run.id}/use`, {})).code, 400);
  const after = (await ok(`/api/corpora/${id}/status`, {})).state;
  assert.equal(after.trained, used.inUse.trained);
  assert.equal(after.waiting, 0);
  pass(`put into use; ${after.trained} documents marked trained, none waiting`);

  addDocs(80, 40);
  await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
  const more = (await ok(`/api/corpora/${id}/status`, {})).state;
  assert.ok(more.waiting >= 30, JSON.stringify(more));
  pass(`${more.waiting} new documents are waiting`);

  // the second run is stopped part way and continued
  const second = (await ok(`/api/corpora/${id}/train`, { method: "scratch", settings: { ...train, maxSteps: 150, saveEvery: 20, evalEvery: 50 } })).run.id;
  const run = app.api.runs.load(second);
  while (!(run.steps.find((s) => s.name === "train").status === "running" && (run.progress.step || 0) >= 20)) await new Promise((r) => setTimeout(r, 100));
  await ok(`/api/runs/${second}/stop`, {});
  const stopped = await finished(second);
  assert.equal(stopped.run.status, "stopped", stopped.run.error || "");
  const at = stopped.run.progress.step;
  assert.ok(at >= 20 && at < 150, `stopped at ${at}`);
  await ok(`/api/runs/${second}/continue`, {});
  const done = await finished(second);
  assert.equal(done.run.status, "done", `${done.run.error}\n${done.run.log.slice(-15).join("\n")}`);
  assert.ok(done.run.steps.find((s) => s.name === "train").argv.length && fs.readFileSync(path.join(done.run.folder, done.run.steps.find((s) => s.name === "train").log), "utf8").includes("--resume"));
  pass(`stopped at update ${at}, continued from the save and finished`);

  const v = done.verdict;
  assert.ok(v.scores.held.before > 0 && v.scores.held.after > 0, "the model in use was scored on the same text");
  if (v.ok) {
    await ok(`/api/runs/${second}/use`, {});
    pass(`the second model scores no worse (${v.scores.held.before.toFixed(3)} -> ${v.scores.held.after.toFixed(3)}) and was put into use`);
    const back = await ok(`/api/corpora/${id}/revert`, { id: first.run.id });
    assert.equal(back.current.id, first.run.id);
    pass("going back to the earlier model works");
  } else {
    assert.equal((await call(`/api/runs/${second}/use`, {})).code, 400);
    pass(`the second model scores worse and cannot be put into use: ${v.reasons[0]}`);
  }

  addDocs(120, 3);
  await ok(`/api/corpora/${id}`, { watchHours: 6 }, "PUT");
  assert.deepEqual(await app.api.watch(), [id], "the watcher reads the new files");
  for (const r of app.api.runs.active()) await finished(r.id);
  assert.deepEqual(await app.api.watch(), [], "and waits its hours before looking again");
  assert.deepEqual(await app.api.watch(Date.now() + 7 * 3_600_000), [id]);
  for (const r of app.api.runs.active()) await finished(r.id);
  pass("the watcher looks on its own, at its own interval");

  assert.equal((await call("/api/vast/rent", { ticket: "made-up", typedPrice: "0" })).code, 400);
  assert.equal((await call("/api/vast/search", {})).code, 400, "no key, no search");
  assert.equal((await call("/api/corpora", {}, "POST", { Origin: "http://somewhere.example" })).code, 403);
  pass("renting without a price shown, and requests from other web sites, are refused");

  // ---------------------------------------------------------------- versions, states and what goes into training
  const law = path.join(work, "law");
  const text = () => Array.from({ length: 4 }, () => passages[rand(passages.length)]).join("\n\n");
  const rec = (name, title, body, more) => ({ path: `raw/x/${name}`, id: name, title, text: body, language: "en", doc_type: "unit", jurisdiction: "XA", ...more });
  const site = [], reg = [];
  for (let u = 1; u <= 10; u++) {
    const first = text();
    site.push(rec(`u${u}-2015`, `Unit ${u}`, first, { converter: "site-1", book: "Charter", unit_number: String(u), edition_year: 2015 }));
    site.push(rec(`u${u}-2017`, `Unit ${u}`, u % 2 ? text() : first, { converter: "site-1", book: "Charter", unit_number: String(u), edition_year: 2017, ...(u === 9 ? { status: "omitted" } : {}) }));
  }
  const copied = text();
  for (let i = 1; i <= 14; i++) reg.push(rec(`r${i}`, `Order ${i}`, i > 12 ? copied : text(), { converter: "reg-1", jurisdiction: "XB", ...(i === 1 ? { status: "repealed" } : i === 2 ? { status: "spent" } : {}) }));
  for (const [dir, records] of [["site", site], ["reg", reg]]) {
    fs.mkdirSync(path.join(law, "text", "x", dir), { recursive: true });
    fs.writeFileSync(path.join(law, "text", "x", dir, "doc-00000.jsonl"), records.map((r) => `${JSON.stringify(r)}\n`).join(""));
  }
  const lawId = (await ok("/api/corpora", { name: "Law", kind: "records", path: law, method: "scratch", baseModel, watchHours: 0 })).corpus.id;
  const defFile = path.join(app.api.corpora.dirOf(lawId), "corpus.json");
  const def = () => JSON.parse(fs.readFileSync(defFile, "utf8"));
  // the rules are written into the corpus definition by its owner; the page only changes parts of them
  fs.writeFileSync(defFile, JSON.stringify({ ...def(), heldOneIn: 5, versions: { sources: [
    { name: "site", match: { converter: "site-1" }, work: [["book"], "unit_number"], series: ["book"], order: [{ field: "edition_year", kind: "year" }], ended: { status: "omitted" }, silentMeans: "current" },
    { name: "reg", match: { converter: "reg-1" }, ended: { status: "repealed*" }, silentMeans: "unknown" },
  ] } }));
  const V = `/api/corpora/${lawId}/versions`;
  let page = await ok(V);
  assert.ok(page.applies && !page.built && page.local && !page.saved, JSON.stringify(page));
  const reading = await finished((await ok(`${V}/read`, {})).run.id);
  assert.equal(reading.run.status, "done", `${reading.run.error}\n${reading.run.log.slice(-15).join("\n")}`);
  assert.deepEqual(reading.run.steps.map((s) => [s.name, s.status]), [["scan", "done"], ["versions", "done"], ["tokens", "done"]]);
  page = await ok(V);
  assert.ok(page.built && page.data.total.records === 34 && page.data.notInCatalogue === 0, JSON.stringify(page.data.total));
  assert.ok(page.tokenizer.found.name === "Tiny" && page.data.tokens.tokenizer === "Tiny" && page.data.total.tokens > 0, JSON.stringify(page.tokenizer));
  assert.equal(page.data.total.states.ended.records, 2, "the omitted unit and the repealed order");
  assert.equal((await call(`/api/corpora/${lawId}/versions?brief=1`)).total.records, 34);
  pass("versions: the corpus is read by the page's button, with states and a token estimate");

  const choice = { states: ["current", "unknown"], duplicates: "drop", unchangedRepeats: "drop", history: "tagged" };
  const counted = await ok(`${V}/count`, { select: choice });
  assert.ok(counted.total.in.records < 34 && counted.total.why.duplicate, JSON.stringify(counted.total));
  assert.equal((await call(`${V}/count`, { select: { states: ["gone"] } })).code, 400);
  assert.equal(def().versions.select, undefined, "counting saves nothing");
  const before = def();
  page = await ok(`${V}/select`, { select: choice }, "PUT");
  assert.ok(page.saved && page.data.total.in.records === counted.total.in.records);
  const after_ = def();
  assert.deepEqual(after_.versions.select, choice);
  assert.deepEqual({ ...after_, versions: { ...after_.versions, select: undefined } }, { ...before, versions: { ...before.versions, select: undefined } }, "only the choice changed");
  assert.equal((await call(`${V}/select`, { select: { nonsense: 1 } }, "PUT")).code, 400);
  await ok(`/api/corpora/${lawId}`, { notes: "kept" }, "PUT");
  assert.deepEqual(def().versions.select, choice, "saving other settings keeps the versions block");
  pass("versions: a choice is counted without saving, saved into the definition alone, and a wrong one is refused");

  // THE PAGE'S NUMBERS ARE THE NUMBERS TRAINED
  const inside = await ok(`${V}/list`, { set: "in" }), aside = await ok(`${V}/list`, { set: "held" });
  assert.ok(inside.total > 0 && aside.total > 0 && inside.total <= 50, `${inside.total} ${aside.total}`);
  assert.equal(inside.total, page.data.total.in.records - page.data.total.heldForTesting.records);
  assert.equal(aside.total, page.data.total.heldForTesting.records);
  const wanted = inside.rows.map((r) => r.key).sort();
  const scratch = await finished((await ok(`/api/corpora/${lawId}/train`, { method: "scratch", settings: { ...train, sampleChars: 60000, maxSteps: 10, saveEvery: 5, evalEvery: 10, heldDocs: 50 } })).run.id);
  const manifest = JSON.parse(fs.readFileSync(path.join(scratch.run.folder, "data", "manifest.json"), "utf8"));
  assert.deepEqual([...manifest.keys].sort(), wanted, "the documents trained are the documents the page counts in");
  assert.equal(manifest.parts.held.docs, aside.total);
  assert.deepEqual(manifest.select, { ...choice, covered: "keep", off: {} });
  assert.ok(manifest.versions.built, "the run records when the version list was made");
  const corpusCount = (await ok(`/api/corpora/${lawId}/status`, {})).state;
  assert.equal(corpusCount.usable - corpusCount.heldBack, inside.total, "the corpus page counts the same");
  pass(`versions: a training takes exactly the ${inside.total} documents the page counts, and records the choice`);

  const unit = [...inside.rows, ...aside.rows].find((r) => r.source === "site" && r.title === "Unit 1");
  const K = encodeURIComponent(unit.key);
  const work_ = await ok(`${V}/work?key=${K}`);
  assert.deepEqual(work_.versions.map((x) => x.state), ["older version", "current"]);
  const at15 = await ok(`${V}/asat?key=${K}&date=2016-01-01`);
  assert.equal(at15.version.key, work_.versions[0].key);
  const changes = await ok(`${V}/diff?a=${encodeURIComponent(work_.versions[0].key)}&b=${K}`);
  assert.ok(changes.passages > 0 && changes.changes.length);
  assert.ok((await ok(`/api/corpora/${lawId}/show?key=${K}`)).text.length > 100);
  assert.equal((await call(`${V}/work?key=nothing`)).code, 400);
  pass("versions: the versions of a work, the one in force on a date, what changed, and the text");

  const worded = def();
  fs.writeFileSync(defFile, JSON.stringify({ ...worded, versions: { ...worded.versions, names: { site: "The law site" }, jurisdictions: { [unit.jurisdiction]: { name: "Made-up land" } } } }));
  await ok(`/api/corpora/${lawId}`, { notes: "kept" }, "PUT"); // the program reads the definition again
  const named = await ok(V);
  assert.deepEqual([named.data.names.site, named.data.jurisdictions[unit.jurisdiction].name, named.data.bySource[0].codes], ["The law site", "Made-up land", [unit.jurisdiction]]);
  assert.ok((await ok(`${V}/list`, { jurisdiction: `${unit.jurisdiction},ZZ` })).total > 0, "a country row can stand for several codes");
  pass("versions: names for sources and countries come with the figures and change no state");

  const unknown = (x) => x.data.total.states.unknown.records;
  const was = unknown(page);
  page = await ok(`${V}/rules`, { index: 1, silentMeans: "current" });
  assert.ok(was > 0 && unknown(page) === 0 && page.data.total.bySilence.records > 0, `${was} ${unknown(page)}`);
  page = await ok(`${V}/rules`, { index: 1, silentMeans: "unknown" });
  assert.equal(unknown(page), was);
  page = await ok(`${V}/rules`, { source: "reg", field: "status", word: "spent", state: "ended" });
  assert.equal(page.data.total.states.ended.records, 3);
  assert.ok(page.data.words.find((w) => w.value === "spent").changed);
  page = await ok(`${V}/rules`, { source: "reg", field: "status", word: "spent", state: null });
  assert.equal(page.data.total.states.ended.records, 2);
  assert.equal(def().versions.sources[1].words, undefined);
  const kept = JSON.stringify(def().versions);
  assert.equal((await call(`${V}/rules`, { source: "reg", field: "status", word: "spent", state: "nonsense" })).code, 400);
  assert.equal(JSON.stringify(def().versions), kept, "a change the engine refuses is taken back");
  assert.equal((await call(`${V}/rules`, { index: 9, silentMeans: "current" })).code, 400);
  pass("versions: how a publisher's silence and words are read can be changed and changed back");

  page = await ok(`${V}/facts`, { add: { source: "site", work: work_.work, key: unit.key, valid_to: "2020-12-31", replaced_by: "the New Charter", note: "replaced", from: "New Charter, section 1" } });
  assert.ok(page.data.overrides.length === 1 && page.data.total.stated.records === 1, JSON.stringify(page.data.overrides));
  const ended = await ok(`${V}/asat?key=${K}&date=2021-01-01`);
  assert.ok(ended.inForce === false && ended.how.includes("the New Charter"), ended.how);
  assert.equal((await call(`${V}/facts`, { add: { source: "site", work: work_.work, valid_to: "2020-12-31", note: "", from: "x" } })).code, 400);
  assert.equal((await call(`${V}/facts`, { remove: 0, note: "another" })).code, 400);
  page = await ok(`${V}/facts`, { remove: 0, note: "replaced" });
  assert.ok(page.data.overrides.length === 0 && page.data.total.stated.records === 0 && def().versions.overrides === undefined);
  page = await ok(`${V}/derive`, {});
  assert.equal(page.data.total.records, 34);
  const tokensRun = await finished((await ok(`${V}/tokens`, {})).run.id);
  assert.equal(tokensRun.run.status, "done", tokensRun.run.error || "");
  pass("versions: a stated fact is added and removed, the states are worked out again, tokens are counted");

  // only this PC writes; a corpus without rules only explains; an unknown one is not there
  const fromElsewhere = async (what, method) => {
    let code = 0, body = "";
    const req = { method, socket: { remoteAddress: "192.168.1.9" }, headers: {}, resume() {} };
    const res = { writeHead: (c) => { code = c; return res; }, setHeader() {}, end: (b) => { body = String(b || ""); } };
    for (const route of app.routes) if (await route(req, res, new URL(`http://x${V}/${what}`))) break;
    return { code, body };
  };
  for (const [what, method] of [["select", "PUT"], ["rules", "POST"], ["facts", "POST"], ["derive", "POST"], ["read", "POST"], ["tokens", "POST"]]) {
    assert.equal((await fromElsewhere(what, method)).code, 403, what);
  }
  assert.equal(JSON.stringify(def().versions), kept);
  const none = await ok(`/api/corpora/${id}/versions`);
  assert.ok(!none.applies && none.catalogue.usable > 0 && none.catalogue.exactCopies === 0, JSON.stringify(none));
  assert.equal((await call(`/api/corpora/${id}/versions/read`, {})).code, 400);
  assert.equal((await call("/api/corpora/no-such/versions")).code, 404);
  pass("versions: writing works only on this PC, and a corpus without rules is left as it was");

  console.log(`\n${passed} checks passed. Test folder: ${work}`);
} finally {
  app.server.closeAllConnections?.();
  app.server.close();
}
process.exit(0);
