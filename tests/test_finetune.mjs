// Fine-tuning through the whole program, on the processor, with a tiny dense base model: first training from the base,
// "Use this one", then a second training that carries on from the adapter in use, with its scores compared, and putting
// an existing adapter into use in another corpus.
//   node tests/test_finetune.mjs        (needs the training Python named in the settings, with torch, transformers, peft)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";

process.env.CUDA_VISIBLE_DEVICES = "-1";
process.env.OMP_NUM_THREADS = "4";
try { os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* fine */ }
const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-ft-"));
process.env.FINETUNER_DATA = path.join(work, "data");

const { createApp } = await import("../server.mjs");
const { loadSettings, APP_ROOT, expandExe } = await import("../app/settings.mjs");
const settings = loadSettings();
const gpu = {
  state: async () => ({ configured: "direct", mode: "direct", card: null, jobs: [] }),
  submit: (spec) => ({ id: "test", promise: spec.run({ signal: new AbortController().signal, track() {} }) }),
  cancel() {},
};

const baseModel = path.join(work, "tiny-base");
execFileSync(expandExe(settings.python.train), ["-c", [
  "import sys, torch, transformers",
  "sys.path.insert(0, sys.argv[1]); import test_trainers_cpu as t",
  "torch.manual_seed(1)",
  "cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=256, tie_word_embeddings=False)",
  "transformers.LlamaForCausalLM(cfg).save_pretrained(sys.argv[2]); t.tiny_tokenizer(sys.argv[2])",
].join("\n"), path.join(APP_ROOT, "tests"), baseModel], { stdio: ["ignore", "ignore", "inherit"] });

const passages = fs.readFileSync(path.join(APP_ROOT, "corpus", "ordinary.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).text);
let seed = 11;
const rand = (n) => (seed = (seed * 48271) % 2147483647) % n;
const docs = path.join(work, "docs");
fs.mkdirSync(docs);
const addDocs = (from, count) => {
  for (let i = from; i < from + count; i++) fs.writeFileSync(path.join(docs, `doc${i}.txt`), `Note number ${i}.\n\n${Array.from({ length: 2 }, () => passages[rand(passages.length)]).join("\n\n")}\n`);
};
addDocs(0, 40);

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
    if (!["queued", "running", "stopping"].includes(r.run.status)) return r;
    assert.ok(Date.now() - from < 900_000, `run ${id} is taking too long`);
    await new Promise((x) => setTimeout(x, 500));
  }
};
let passed = 0;
const pass = (what) => { passed++; console.log(`PASS  ${what}`); };

try {
  const id = (await ok("/api/corpora", { name: "Fine notes", kind: "folder", path: docs, baseModel })).corpus.id;
  await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
  const train = { maxDocs: 0, rank: 4, lr: 0.05, maxLen: 64, batch: 2, gradAccum: 1, saveSteps: 10, heldDocs: 5, evalExamples: 8, evalMaxLen: 64, evalBatch: 2 };
  const preview = await ok(`/api/corpora/${id}/preview`, { settings: train });
  assert.equal(preview.plan.info.family, "dense");
  assert.equal(preview.plan.info.from, null);

  const first = await finished((await ok(`/api/corpora/${id}/train`, { settings: train })).run.id);
  assert.equal(first.run.status, "done", `${first.run.error}\n${first.run.log.slice(-15).join("\n")}`);
  const s1 = first.verdict.scores;
  assert.ok(s1.held.before > 0 && s1.held.after > 0 && s1.ordinary.before > 0, JSON.stringify(s1));
  assert.ok((await ok(`/api/runs/${first.run.id}/metrics`)).points.some((p) => p.kind === "loss"));
  pass(`first fine-tune from the base model (held-back ${s1.held.before.toFixed(3)} -> ${s1.held.after.toFixed(3)})`);
  assert.ok(first.verdict.ok, `expected an improvement on a random tiny model: ${first.verdict.reasons}`);
  const used = (await ok(`/api/runs/${first.run.id}/use`, {})).inUse;
  assert.ok(fs.existsSync(path.join(used.adapter, "adapter_config.json")) && used.trained > 0);
  pass(`put into use: ${used.trained} documents learned`);

  addDocs(40, 30);
  await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
  const next = await ok(`/api/corpora/${id}/preview`, { settings: train });
  assert.equal(next.plan.info.from, used.adapter, "the next training starts from the adapter in use");
  const second = await finished((await ok(`/api/corpora/${id}/train`, { settings: train })).run.id);
  assert.equal(second.run.status, "done", `${second.run.error}\n${second.run.log.slice(-15).join("\n")}`);
  const s2 = second.verdict.scores;
  // the same held-back and ordinary text: the second run must start exactly where the first ended
  assert.ok(Math.abs(s2.ordinary.before - s1.ordinary.after) < 1e-3, `ordinary ${s2.ordinary.before} against ${s1.ordinary.after}`);
  const trainedNow = fs.readFileSync(path.join(second.run.folder, "data", "manifest.json"), "utf8");
  assert.ok(JSON.parse(trainedNow).new_docs > 0 && JSON.parse(trainedNow).replay_docs > 0, "new documents, with some old ones mixed in");
  pass(`second fine-tune carried on from it (held-back ${s2.held.before.toFixed(3)} -> ${s2.held.after.toFixed(3)})`);
  if (second.verdict.ok) {
    const again = (await ok(`/api/runs/${second.run.id}/use`, {})).inUse;
    assert.ok(again.trained > used.trained);
    pass(`offered and put into use: ${again.trained} documents learned`);
  } else {
    assert.equal((await call(`/api/runs/${second.run.id}/use`, {})).code, 400);
    pass(`scores worse, so it cannot be put into use: ${second.verdict.reasons[0]}`);
  }

  const other = (await ok("/api/corpora", { name: "Another", kind: "folder", path: docs, baseModel })).corpus.id;
  await finished((await ok(`/api/corpora/${other}/scan`, {})).run.id);
  const adopted = await ok(`/api/corpora/${other}/adopt`, { adapter: used.adapter, base: baseModel, trainedList: path.join(first.run.folder, "data", "manifest.json") });
  assert.ok(adopted.inUse.trained > 0, JSON.stringify(adopted.inUse));
  pass(`an adapter made elsewhere can be put into use (${adopted.inUse.trained} documents marked)`);
  console.log(`\n${passed} checks passed. Test folder: ${work}`);
} finally {
  app.server.closeAllConnections?.();
  app.server.close();
}
process.exit(0);
