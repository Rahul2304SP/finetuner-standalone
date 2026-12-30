// "What is in it" and the model's advice, on the processor only: a small folder corpus is read and measured, a pretend
// model server is asked, and the refusals are checked. Nothing touches the graphics card or your data folder.
//   node tests/test_insights.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import http from "node:http";
import zlib from "node:zlib";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";

process.env.CUDA_VISIBLE_DEVICES = "-1";
try { os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* fine */ }
const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-insights-"));
process.env.FINETUNER_DATA = path.join(work, "data");

const { createApp } = await import("../server.mjs");
const { loadSettings, APP_ROOT } = await import("../app/settings.mjs");
const { suggested } = await import("../app/insights.mjs");

// a pretend model server: it keeps what it was asked and answers with advice and two settings, one of them nonsense
let asked = null;
const fake = http.createServer((req, res) => {
  let body = "";
  req.on("data", (d) => { body += d; });
  req.on("end", () => {
    res.setHeader("Content-Type", "application/json");
    if (req.url === "/v1/models") return res.end(JSON.stringify({ data: [{ id: "pretend-model" }] }));
    asked = JSON.parse(body);
    res.end(JSON.stringify({ choices: [{ message: { content: "<think>hm</think>## Good for\n- notes\n\n```json\n{\"settings\": {\"maxDocs\": 500, \"lr\": -1, \"madeUp\": 3}}\n```" } }] }));
  });
});
await new Promise((r) => fake.listen(0, "127.0.0.1", r));
const fakeUrl = `http://127.0.0.1:${fake.address().port}/v1`;

const passages = fs.readFileSync(path.join(APP_ROOT, "corpus", "ordinary.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).text);
const docs = path.join(work, "docs");
for (const sub of ["law", "notes"]) fs.mkdirSync(path.join(docs, sub), { recursive: true });
for (let i = 0; i < 40; i++) fs.writeFileSync(path.join(docs, i % 4 ? "law" : "notes", `doc${i}.txt`), `Note ${i} of 2024.\n\n${passages[i % passages.length]}\n${passages[(i * 7) % passages.length]} (${i})\n`);
fs.writeFileSync(path.join(docs, "notes", "same.txt"), fs.readFileSync(path.join(docs, "notes", "doc0.txt")));

const settings = loadSettings();
settings.gpu = { ...settings.gpu, mode: "direct", studioUrl: "http://127.0.0.1:9" }; // no studio
const gpu = { state: async () => ({ card: null, jobs: [] }), submit() { throw new Error("no card in this test"); }, cancel() {} };
const app = await createApp({ settings, overrides: { gpu }, log: (m) => console.error("server:", m) });
await new Promise((r) => app.server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${app.server.address().port}`;
const call = async (p, body, method = body === undefined ? "GET" : "POST") => {
  const res = await fetch(base + p, { method, headers: { Connection: "close", ...(body === undefined ? {} : { "Content-Type": "application/json" }) }, body: body === undefined ? undefined : JSON.stringify(body) });
  return { code: res.status, ...(await res.json()) };
};
const ok = async (p, body, method) => { const r = await call(p, body, method); assert.equal(r.status, "success", `${p}: ${r.response}`); return r; };
const finished = async (id) => {
  const from = Date.now();
  for (;;) {
    const r = await ok(`/api/runs/${id}`);
    if (!["queued", "running", "stopping"].includes(r.run.status)) return r.run;
    assert.ok(Date.now() - from < 300_000, "the run is taking too long");
    await new Promise((x) => setTimeout(x, 300));
  }
};
let passed = 0;
const pass = (what) => { passed++; console.log(`PASS  ${what}`); };

try {
  const id = (await ok("/api/corpora", { name: "Test notes", kind: "folder", path: docs, watchHours: 0 })).corpus.id;
  const before = await ok(`/api/insights/${id}`);
  assert.equal(before.insights, null);
  assert.match(before.blocked, /not been read/);
  assert.equal((await call(`/api/insights/${id}/make`, {})).code, 400);
  pass("nothing is measured before the documents are read, and it says why");

  await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
  const run = await finished((await ok(`/api/insights/${id}/make`, {})).run.id);
  assert.equal(run.status, "done", run.error);
  const ins = (await ok(`/api/insights/${id}`)).insights;
  assert.equal(ins.schema, 1);
  assert.equal(ins.totals.full_papers, 40);
  assert.equal(ins.totals.records_indexed, 41);
  assert.deepEqual(ins.by_field.map((f) => f.field).sort(), ["law", "notes"]);
  assert.ok(ins.set_aside.some((s) => s.why === "duplicate" && s.papers === 1), JSON.stringify(ins.set_aside));
  assert.ok(ins.text_check.by_source.every((s) => s.sampled > 0), JSON.stringify(ins.text_check.by_source));
  assert.ok(ins.training_time.sets[0].chars === ins.totals.full_paper_chars && ins.good.length + ins.flaws.length > 0);
  pass(`measured ${ins.totals.full_papers} documents: ${ins.good.length} good, ${ins.flaws.length} flawed`);

  assert.deepEqual(suggested('```json\n{"maxDocs": 500, "lr": "x", "madeUp": 1}\n```').map((s) => s.key), ["maxDocs"]);
  assert.deepEqual(suggested("no block here"), []);
  pass("only real settings with allowed values are taken from an answer");

  await ok("/api/insights/models", { url: `${fakeUrl}/` });
  const found = await ok("/api/insights/models");
  assert.equal(found.servers[0].url, fakeUrl);
  assert.equal((await call(`/api/insights/${id}/advice`, { server: "http://example.com/v1", model: "pretend-model" })).code, 400);
  const said = (await ok(`/api/insights/${id}/advice`, { server: fakeUrl, model: "pretend-model", question: "How much first?" })).advice;
  assert.deepEqual(said.settings, [{ key: "maxDocs", label: "Documents in this run", was: 1000, value: 500 }]);
  assert.ok(!said.text.includes("hm") && !said.text.includes("```"));
  assert.ok(!JSON.stringify(asked.messages).includes(passages[0].slice(0, 60)), "a document's text must not be sent");
  assert.equal((await ok(`/api/insights/${id}`)).advice.question, "How much first?");
  pass("a model is asked about the figures only, at an address the program found or was given");

  // a small research paper set, indexed by corpus/tools/prepare.py as the real one is: 30 machine learning papers, 12 others
  const set = path.join(work, "papers"), live = path.join(set, "live", "arxiv", "text", "2026-01");
  fs.mkdirSync(live, { recursive: true });
  let seed = 11;
  const rand = (n) => (seed = (seed * 48271) % 2147483647) % n;
  // papers made of words in random order: put together from whole passages they would count as copies of each other
  const words = passages.join(" ").split(/\s+/);
  const prose = () => Array.from({ length: 100 }, () => Array.from({ length: 14 }, () => words[rand(words.length)]).join(" ") + ".").join("\n");
  const records = Array.from({ length: 42 }, (_, i) => ({ id: `2601.${String(i).padStart(5, "0")}`, version: 1, created: i % 2 ? "2025-03-01" : "2021-07-01", categories: i < 30 ? "cs.LG stat.ML" : "math.OC",
    licence: "cc-by", title: `Paper number ${i} on a matter`, text: `Paper number ${i} on a matter\nA. Author a@uni.edu\nAbstract\n${prose()}\n` }));
  const file = path.join(live, "a.jsonl.gz");
  fs.writeFileSync(file, zlib.gzipSync(records.map((r) => JSON.stringify(r)).join("\n") + "\n"));
  const old = new Date(Date.now() - 3600_000);
  fs.utimesSync(file, old, old); // a file written in the last minutes is left for the next pass
  const python = settings.python.train || "python", tool = path.join(APP_ROOT, "corpus", "tools", "prepare.py");
  for (const step of [["index", "--workers", "1"], ["merge"]]) execFileSync(python, ["-I", "-X", "utf8", tool, "--root", set, ...step], { stdio: "pipe" });

  const all = (await ok("/api/corpora", { name: "All papers", kind: "papers", path: set, watchHours: 0 })).corpus.id;
  const measured = await finished((await ok(`/api/insights/${all}/make`, {})).run.id);
  assert.equal(measured.status, "done", measured.error);
  const paper = (await ok(`/api/insights/${all}`)).insights;
  assert.equal(paper.totals.full_papers, 42);
  assert.equal(paper.topics[0].papers, 30);
  pass(`a paper set is measured by prepare.py: ${paper.totals.full_papers} papers, ${paper.topics[0].papers} on machine learning`);

  const narrow = (await ok("/api/corpora", { name: "Narrow", kind: "papers", path: set, watchHours: 0, cats: ["cs.LG", "x'); drop", 4] })).corpus;
  assert.equal(narrow.fetch, undefined);
  assert.deepEqual(narrow.cats, ["cs.LG"]);
  const counts = (await ok(`/api/corpora/${narrow.id}/status`, {})).state;
  assert.equal(counts.usable, 30);
  const out = path.join(work, "cut");
  execFileSync(python, ["-I", path.join(APP_ROOT, "corpus", "catalogue.py"), "cut", "--def", path.join(settings.dataDir, "corpora", narrow.id, "resolved.json"), "--data", path.join(settings.dataDir, "corpora", narrow.id), "--out", out], { stdio: "pipe" });
  const cut = fs.readFileSync(path.join(out, "train.jsonl"), "utf8");
  assert.ok(cut.includes("Abstract") && !cut.includes("a@uni.edu"), "the author block is left out of a training cut");
  pass("a narrowed paper set counts and cuts only its own papers, without the author block, and does not download");
  console.log(`\n${passed} passed`);
} finally {
  app.server.close();
  fake.close();
}
