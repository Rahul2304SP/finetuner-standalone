// The pickers and libraries, through the web routes: browsing this PC, adding a model by its path, the tokeniser
// library, attaching documents and pictures to a corpus, and "save a copy to". Processor only, its own temporary data
// folder; the one tokeniser it adds to the library is removed again.
//   node tests/test_library.mjs       (needs the training Python named in the settings, with tokenizers)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";

process.env.CUDA_VISIBLE_DEVICES = "-1";
const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-lib-"));
process.env.FINETUNER_DATA = path.join(work, "data");
// the search for models must not read the real download caches of the PC the test runs on
for (const k of ["HF_HUB_CACHE", "LMSTUDIO_MODELS", "OLLAMA_MODELS"]) process.env[k] = path.join(work, "no-cache");

const { createApp } = await import("../server.mjs");
const { loadSettings } = await import("../app/settings.mjs");

const gpu = {
  state: async () => ({ configured: "direct", mode: "direct", card: null, jobs: [] }),
  memory: async () => ({ totalMiB: 32768, freeMiB: 32000 }),
  submit: (spec) => ({ id: "test", promise: spec.run({ signal: new AbortController().signal, track() {} }) }),
  cancel() {},
};
const settings = loadSettings();
settings.vast.keyFile = path.join(work, "vast_key");

const app = await createApp({ settings, overrides: { gpu }, log: (m) => console.error("server:", m) });
await new Promise((r) => app.server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${app.server.address().port}`;
const call = async (p, body, method = body === undefined ? "GET" : "POST") => {
  const raw = Buffer.isBuffer(body);
  const res = await fetch(base + p, { method, headers: { Connection: "close", ...(body === undefined || raw ? {} : { "Content-Type": "application/json" }) }, body: body === undefined ? undefined : raw ? body : JSON.stringify(body) });
  return { code: res.status, ...(await res.json()) };
};
const ok = async (p, body, method) => { const r = await call(p, body, method); assert.equal(r.status, "success", `${p}: ${r.response}`); return r; };
const finished = async (id) => {
  for (let i = 0; i < 600; i++) {
    const { run } = await ok(`/api/runs/${id}`);
    if (!["queued", "running", "stopping"].includes(run.status)) return run;
    await new Promise((x) => setTimeout(x, 300));
  }
  throw new Error(`run ${id} did not finish`);
};
const q = encodeURIComponent;
let passed = 0, tokenizerId = "";
const pass = (what) => { passed++; console.log(`PASS  ${what}`); };

try {
  // ---------------------------------------------------------------- browsing
  const things = path.join(work, "things");
  fs.mkdirSync(path.join(things, "_dedupe"), { recursive: true });
  fs.mkdirSync(path.join(things, "inside"));
  fs.writeFileSync(path.join(things, "a.gguf"), "x");
  fs.writeFileSync(path.join(things, "b.txt"), "x");
  const places = await ok("/api/app/browse?want=model&path=");
  assert.ok(places.entries.length);
  const listed = await ok(`/api/app/browse?want=model&path=${q(things)}`);
  assert.deepEqual(listed.entries.map((e) => e.name), ["inside", "a.gguf"]);
  assert.equal((await call(`/api/app/browse?want=docs&path=${q(path.join(things, "_dedupe"))}`)).code, 400);
  const made = await ok("/api/app/mkdir", { path: things, name: "results" });
  assert.ok(fs.statSync(made.path).isDirectory());
  assert.equal((await call("/api/app/mkdir", { path: things, name: "..\\..\\x" })).code, 400);
  pass("browsing lists folders and the wanted files, never _dedupe; new folders stay where they are put");

  // ---------------------------------------------------------------- a model chosen by its path
  const model = path.join(work, "my-model");
  fs.mkdirSync(model);
  fs.writeFileSync(path.join(model, "config.json"), JSON.stringify({ model_type: "qwen2", num_hidden_layers: 2, hidden_size: 8 }));
  const header = Buffer.from(JSON.stringify({ w: { dtype: "F32", shape: [2, 2], data_offsets: [0, 16] } }));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  fs.writeFileSync(path.join(model, "model.safetensors"), Buffer.concat([length, header, Buffer.alloc(16)]));
  const tokenizerJson = JSON.stringify({ version: "1.0", truncation: null, padding: null, added_tokens: [], normalizer: null, pre_tokenizer: { type: "Whitespace" }, post_processor: null, decoder: null, model: { type: "WordLevel", vocab: { "[UNK]": 0, hello: 1, world: 2 }, unk_token: "[UNK]" } });
  fs.writeFileSync(path.join(model, "tokenizer.json"), tokenizerJson);
  const seen = await ok("/api/models/inspect", { path: model });
  assert.equal(seen.model.ok, true, seen.model.why);
  await ok("/api/models/add", { path: model });
  assert.equal((await ok("/api/models")).mine[0].path, model);
  assert.equal((await ok("/api/models/inspect", { path: path.join(things, "b.txt") })).model.ok, false);
  assert.equal((await call("/api/models/add", { path: things })).code, 400);
  await ok("/api/models/remove", { path: model });
  assert.ok(fs.existsSync(path.join(model, "model.safetensors")), "taking a model off the list never touches its files");
  pass("a model is read from where it is, added, and taken off the list without touching it");

  // ---------------------------------------------------------------- the tokeniser library
  tokenizerId = (await ok("/api/tokenizers/add", { path: model, name: "zz test tokeniser" })).id;
  const lib = await ok("/api/tokenizers");
  assert.equal(lib.have.find((t) => t.id === tokenizerId).vocab, 3);
  const cut = await ok("/api/tokenizers/encode", { ids: [tokenizerId], text: "hello world again" });
  assert.equal(cut.results[0].count, 3, JSON.stringify(cut.results));
  assert.deepEqual(cut.results[0].ids, [1, 2, 0]);
  assert.equal((await call("/api/tokenizers/encode", { ids: ["..\\.."], text: "x" })).code, 400);
  pass("a tokeniser is copied from a model, counted and shows how it cuts text");

  // ---------------------------------------------------------------- documents attached to a corpus
  const empty = await ok("/api/corpora", { name: "Attached notes", kind: "folder" });
  const id = empty.corpus.id;
  const text = "A note about the year end.\n\n" + "The books are closed and the balances are carried forward to the new year. ".repeat(6);
  await ok(`/api/corpora/${id}/attach?name=${q("note.txt")}&folder=`, Buffer.from(text), "POST");
  await ok(`/api/corpora/${id}/attach?name=${q("note.txt")}&folder=2025`, Buffer.from(`${text} Second.`), "POST");
  assert.equal((await call(`/api/corpora/${id}/attach?name=run.exe&folder=`, Buffer.from("x"), "POST")).code, 400);
  assert.deepEqual((await ok(`/api/corpora/${id}/files`)).files.map((f) => f.rel).sort(), ["2025/note.txt", "note.txt"]);
  const run = await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
  assert.equal(run.status, "done", `${run.error}\n${run.log.slice(-10).join("\n")}`);
  const state = (await ok(`/api/corpora/${id}/status`, {})).state;
  assert.equal(state.usable, 2, JSON.stringify(state));
  const gone = await ok(`/api/corpora/${id}/detach`, { file: "note.txt" });
  assert.ok(fs.existsSync(gone.movedTo), "a file taken out is moved aside, not deleted");
  assert.equal((await call(`/api/corpora/${id}/detach`, { file: "..\\corpus.json" })).code, 400);
  pass("attached documents are read into the corpus; taking one out moves it aside");

  // ---------------------------------------------------------------- where to save
  const target = path.join(work, "saved here");
  const plan = await ok(`/api/corpora/${id}/preview`, { method: "scratch", settings: { size: "tiny" }, saveTo: target });
  assert.equal(plan.plan.params.saveTo, target);
  assert.ok(plan.plan.steps.some((s) => /save|copy/i.test(s.label)), plan.plan.steps.map((s) => s.label).join(", "));
  assert.equal((await call(`/api/corpora/${id}/preview`, { method: "scratch", settings: { size: "tiny" }, saveTo: "relative\\place" })).code, 400);
  const { saveCopy } = await import("../app/library.mjs");
  const first = await saveCopy([model], target, "My result"), second = await saveCopy([model], target, "My result");
  assert.notEqual(first, second, "a copy never overwrites an earlier one");
  assert.ok(fs.existsSync(path.join(first, "my-model", "config.json")));
  pass("the finished model can be copied to a chosen folder, without overwriting");

  // ---------------------------------------------------------------- pictures
  const media = (await ok("/api/corpora", { name: "Attached pictures", kind: "media" })).corpus.id;
  await ok(`/api/corpora/${media}/attach?name=one.png&folder=flowers`, Buffer.from("not really a picture"), "POST");
  await ok(`/api/corpora/${media}/attach?name=one.txt&folder=flowers`, Buffer.from("a red flower"), "POST");
  const counted = (await ok(`/api/corpora/${media}/status`, {})).state;
  assert.equal(counted.images, 1, JSON.stringify(counted));
  const batch = await ok(`/api/corpora/${media}/batch`, {});
  assert.ok((await ok(`/api/finetune/batches/${batch.batch}`)).files.length >= 1);
  assert.equal((await ok(`/api/corpora/${media}/batch`, {})).batch, batch.batch, "unchanged files give the same batch");
  assert.equal((await call(`/api/corpora/${media}/preview`, { method: "finetune" })).code, 400);
  pass("a picture corpus is handed to the Finetuner as a batch, and is not trained as text");

  console.log(`\n${passed} passed`);
} catch (e) {
  console.error(e);
  process.exitCode = 1;
} finally {
  if (tokenizerId) app.library.tokenizers.remove(tokenizerId);
  app.server.close();
  app.server.closeAllConnections?.();
  setTimeout(() => process.exit(process.exitCode || 0), 500);
}
