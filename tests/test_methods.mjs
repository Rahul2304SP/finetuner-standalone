// The four ways of teaching a model you have, end to end through the web API with a tiny chat model, on the processor:
// questions and answers are taken from a corpus or written by a model server and checked by the owner before anything is
// trained on them; full training makes a whole model; an add-on goes on top of it. Nothing touches the graphics card,
// Vast, your data folder, or anything outside this PC.
//   node tests/test_methods.mjs        (needs the training Python named in the settings, with torch, transformers, peft)
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import http from "node:http";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";

process.env.CUDA_VISIBLE_DEVICES = "-1"; // the card is never used here
process.env.OMP_NUM_THREADS = "4";
process.env.HF_HUB_OFFLINE = process.env.TRANSFORMERS_OFFLINE = "1";
try { os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* fine */ }

const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-methods-"));
process.env.FINETUNER_DATA = path.join(work, "data");
const { createApp } = await import("../server.mjs");
const { loadSettings, APP_ROOT } = await import("../app/settings.mjs");

let memory = null;
const gpu = {
  state: async () => ({ configured: "direct", mode: "direct", card: null, jobs: [] }),
  memory: async () => memory,
  submit: (spec) => ({ id: "test", promise: spec.run({ signal: new AbortController().signal, track() {} }) }),
  cancel() {},
};
const settings = loadSettings();
settings.vast.keyFile = path.join(work, "vast_key");
settings.vast.fallbackKeyFile = path.join(work, "no_other_key");
settings.gpu.studioUrl = "http://127.0.0.1:1"; // no studio in the test
settings.llamaCpp.convertDir = "";

// a tiny chat model with a tokeniser of its own
const chat = path.join(work, "tiny-chat");
execFileSync(settings.python.train || "python", ["-c", `
import sys, torch, transformers
sys.path.insert(0, r"${path.join(APP_ROOT, "tests")}")
from test_trainers_cpu import tiny_tokenizer
torch.manual_seed(1)
cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=256, tie_word_embeddings=False)
transformers.LlamaForCausalLM(cfg).save_pretrained(r"${chat}")
tiny_tokenizer(r"${chat}")
`], { stdio: ["ignore", "ignore", "inherit"] });

const passages = fs.readFileSync(path.join(APP_ROOT, "corpus", "ordinary.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).text);
const docs = path.join(work, "docs"), chats = path.join(work, "chats");
fs.mkdirSync(docs);
fs.mkdirSync(chats);
for (let i = 0; i < 30; i++) fs.writeFileSync(path.join(docs, `doc${i}.txt`), `Note number ${i}.\n\n${[0, 1, 2].map((k) => passages[(i * 7 + k) % passages.length]).join("\n\n")}\n`);
fs.writeFileSync(path.join(chats, "asked.jsonl"), Array.from({ length: 24 }, (_, i) => JSON.stringify({ messages: [{ role: "user", content: `What is rule number ${i}?` }, { role: "assistant", content: `Rule number ${i} says the quick brown fox jumps.` }] })).join("\n") + "\n");

// a stand-in for a model server: it answers every passage with the same two questions, each numbered
let asked = 0;
const writer = http.createServer((req, res) => {
  res.setHeader("Content-Type", "application/json");
  if (req.method === "GET") return res.end(JSON.stringify({ data: [{ id: "pretend" }] }));
  let body = "";
  req.on("data", (d) => (body += d));
  req.on("end", () => {
    asked++;
    res.end(JSON.stringify({ choices: [{ message: { content: JSON.stringify([{ question: `What happens in passage ${asked}?`, answer: "The fox jumps over the dog." }, { question: `Who walks in passage ${asked}?`, answer: "A slow green turtle." }]) } }] }));
  });
});
await new Promise((r) => writer.listen(0, "127.0.0.1", r));
const writerUrl = `http://127.0.0.1:${writer.address().port}/v1`;

const app = await createApp({ settings, overrides: { gpu }, log: (m) => console.error("server:", m) });
await new Promise((r) => app.server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${app.server.address().port}`;
const call = async (p, body, method = body === undefined ? "GET" : "POST") => {
  const res = await fetch(base + p, { method, headers: { Connection: "close", ...(body === undefined ? {} : { "Content-Type": "application/json" }) }, body: body === undefined ? undefined : JSON.stringify(body) });
  return { code: res.status, ...(await res.json()) };
};
const ok = async (p, body, method) => { const r = await call(p, body, method); assert.equal(r.status, "success", `${p}: ${r.response}`); return r; };
const finished = async (id) => {
  for (let n = 0; n < 1800; n++) {
    const r = await ok(`/api/runs/${id}`);
    if (!["queued", "running", "stopping"].includes(r.run.status)) {
      assert.equal(r.run.status, "done", `${r.run.error}\n${(r.run.log || []).slice(-15).join("\n")}`);
      return r;
    }
    await new Promise((x) => setTimeout(x, 500));
  }
  throw new Error(`run ${id} is taking too long`);
};
let passed = 0;
const pass = (what) => { passed++; console.log(`PASS  ${what}`); };
const small = { maxLen: 64, rank: 4, epochs: 1, batch: 2, gradAccum: 1, lr: 0.01, fullLr: 0.001, evalMaxLen: 64, evalExamples: 8, evalBatch: 2, maxDocs: "0" };

try {
  const corpus = async (name, folder) => {
    const id = (await ok("/api/corpora", { name, kind: "folder", path: folder, method: "finetune", baseModel: chat, watchHours: 0 })).corpus.id;
    await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
    return id;
  };
  const id = await corpus("Notes", docs);
  const plan = async (body) => (await ok(`/api/corpora/${id}/preview`, body)).plan;
  const command = (p) => p.steps.map((s) => s.command || "").join("\n");

  const lora = await plan({ method: "lora", settings: small });
  assert.ok(lora.info.technique === "lora" && !command(lora).includes("--full") && command(lora).includes("train_llm.py"), command(lora));
  const fft = await plan({ method: "fft", settings: small });
  assert.ok(command(fft).includes("--full") && command(fft).includes("--lr 0.001 ") && fft.steps.some((s) => /Adding your approved/.test(s.label)) && /Full fine-tune/.test(fft.title), command(fft));
  const dapt = await plan({ method: "finetune", settings: { ...small, technique: "dapt" } });
  assert.ok(command(dapt).includes("--full") && !dapt.steps.some((s) => /approved/.test(s.label)), dapt.steps.map((s) => s.label).join(", "));
  const refused = await call(`/api/corpora/${id}/preview`, { method: "sft", settings: small });
  assert.ok(refused.code === 400 && /approved/.test(refused.response), refused.response);
  pass("the four ways are planned: LoRA as before, full training of every weight, and no answers training without approved pairs");

  // a model too large for this card is refused in full training, before anything runs, with the size that would fit
  const big = path.join(work, "big-model");
  fs.cpSync(chat, big, { recursive: true });
  const header = JSON.stringify({ w: { dtype: "BF16", shape: [7_000_000, 1000], data_offsets: [0, 0] } });
  const file = Buffer.alloc(8 + header.length);
  file.writeBigUInt64LE(BigInt(header.length));
  file.write(header, 8);
  fs.writeFileSync(path.join(big, "model.safetensors"), file);
  memory = { totalMiB: 32607 };
  const tooBig = await call(`/api/corpora/${id}/train`, { method: "fft", baseModel: big, settings: small });
  assert.ok(tooBig.code === 400 && /7\.0 billion/.test(tooBig.response) && /largest this card can train in full is about 3\.7 billion/.test(tooBig.response), tooBig.response);
  memory = null;
  await ok(`/api/corpora/${id}`, { baseModel: chat }, "PUT");
  pass("a model that will not fit is refused in plain words, with the largest that would");

  // questions written by a model on this PC wait for the owner; a server elsewhere is never asked
  assert.match((await call(`/api/corpora/${id}/qa`, { action: "make", server: "http://example.com/v1", model: "m" })).response, /only a model server on this PC/);
  await finished((await ok(`/api/corpora/${id}/qa`, { action: "make", server: writerUrl, model: "pretend", passages: 6, per: 2 })).run.id);
  let qa = await ok(`/api/corpora/${id}/qa`);
  assert.ok(qa.counts.pending >= 8 && qa.counts.approved === 0 && asked >= 4, JSON.stringify(qa.counts));
  assert.equal((await call(`/api/corpora/${id}/preview`, { method: "sft", settings: small })).code, 400);
  await ok(`/api/corpora/${id}/qa`, { pair: qa.pairs[0].id, status: "rejected" });
  await ok(`/api/corpora/${id}/qa`, { pair: qa.pairs[1].id, question: "What does the fox do?", status: "approved" });
  for (const p of qa.pairs.slice(2, 10)) await ok(`/api/corpora/${id}/qa`, { pair: p.id, status: "approved" });
  qa = await ok(`/api/corpora/${id}/qa`);
  assert.ok(qa.counts.rejected === 1 && qa.counts.approved === 9, JSON.stringify(qa.counts));
  const sft = await plan({ method: "sft", settings: small });
  assert.ok(sft.steps[0].label.startsWith("Laying out your approved") && !sft.steps.some((s) => /document/i.test(s.label)) && sft.estimate.pairs === 9, sft.steps.map((s) => s.label).join(", "));
  pass("written pairs wait for the owner, and only the approved ones count");

  // Qwen 4 has no chat template file: its chat format is code in the model folder, and answers training must accept it
  const four = path.join(work, "qwen4-model");
  fs.cpSync(chat, four, { recursive: true });
  for (const f of ["chat_template.jinja", "chat_template.json", "tokenizer_config.json"]) fs.rmSync(path.join(four, f), { force: true });
  fs.writeFileSync(path.join(four, "config.json"), JSON.stringify({ model_type: "qwen4_moe", num_experts: 8 }));
  assert.match((await call(`/api/corpora/${id}/preview`, { method: "sft", baseModel: four, settings: small })).response, /no chat template/);
  fs.writeFileSync(path.join(four, "encoding_qwen4.py"), "");
  const onFour = (await ok(`/api/corpora/${id}/preview`, { method: "sft", baseModel: four, settings: small })).plan;
  assert.ok(command(onFour).includes("train_moe.py"), command(onFour));
  await ok(`/api/corpora/${id}`, { baseModel: chat }, "PUT");
  pass("questions and answers accepts Qwen 4, whose chat format is in its own folder");

  const answers = await finished((await ok(`/api/corpora/${id}/train`, { method: "sft", settings: small })).run.id);
  const laid = fs.readFileSync(path.join(answers.run.folder, "data", "train.jsonl"), "utf8") + fs.readFileSync(path.join(answers.run.folder, "data", "held.jsonl"), "utf8");
  assert.ok(laid.includes("What does the fox do?") && !laid.includes(qa.pairs[0].question) && laid.trim().split("\n").length === 9, laid);
  assert.ok(answers.verdict.ok, JSON.stringify(answers.verdict));
  await ok(`/api/runs/${answers.run.id}/use`, {});
  assert.equal((await ok(`/api/corpora/${id}/status`, {})).state.trained, 0, "no document counts as learned from answers training");
  pass("answers training runs on the approved pairs alone, and is scored and put into use");

  // full training: the add-on in use is folded in, a whole model comes out, and the documents count as learned
  const full = await finished((await ok(`/api/corpora/${id}/train`, { method: "fft", settings: small })).run.id);
  assert.ok(full.verdict.ok && fs.existsSync(path.join(full.run.folder, "model", "full", "config.json")), JSON.stringify(full.verdict));
  const rows = (run, name) => fs.readFileSync(path.join(run.folder, "data", name + ".jsonl"), "utf8").trim().split("\n");
  const mixed = new Set(rows(full.run, "train"));
  assert.ok(rows(answers.run, "train").every(row => mixed.has(row)));
  assert.ok(rows(answers.run, "held").every(row => !mixed.has(row)), "held answers stay out of later training");
  const used = (await ok(`/api/runs/${full.run.id}/use`, {})).inUse;
  assert.ok(used.full && !used.adapter && used.base === chat && used.trained > 0, JSON.stringify(used));
  const onTop = await plan({ method: "lora", settings: { ...small, which: "all" } });
  assert.ok(command(onTop).includes(`--base ${used.full}`) && !command(onTop).includes("--init-adapter"), command(onTop));
  const add = await finished((await ok(`/api/corpora/${id}/train`, { method: "lora", settings: { ...small, which: "all" } })).run.id);
  assert.ok(add.verdict.ok, JSON.stringify(add.verdict));
  const both = (await ok(`/api/runs/${add.run.id}/use`, {})).inUse;
  assert.ok(both.full === used.full && both.adapter, JSON.stringify(both));
  pass("full training makes a whole model that stands in for the base, and an add-on goes on top of it");

  // pairs the corpus already holds are the owner's own: they come in approved, and nothing is written by a model
  const distilled = await corpus("Response distillation", docs);
  const distil = await finished((await ok(`/api/corpora/${distilled}/qa`, {action:"make", server:writerUrl, model:"pretend", prompts:"Explain the first rule."})).run.id);
  const sample = await ok(`/api/corpora/${distilled}/qa`);
  assert.ok(distil.run.type === "distil" && sample.counts.pending === 1 && sample.pairs[0].teacher === "pretend");
  pass("teacher responses are pending until approved");
  const had = await corpus("Asked", chats);
  const before = asked;
  await finished((await ok(`/api/corpora/${had}/qa`, { action: "make", server: writerUrl, model: "pretend", passages: 40 })).run.id);
  const own = await ok(`/api/corpora/${had}/qa`);
  assert.ok(own.counts.approved >= 20 && own.counts.pending === 0 && asked === before, JSON.stringify(own.counts));
  pass("questions and answers already in a corpus are taken as they are");

  console.log(`\n${passed} checks passed. Test folder: ${work}`);
} finally {
  app.server.closeAllConnections?.();
  app.server.close();
  writer.close();
}
process.exit(0);
