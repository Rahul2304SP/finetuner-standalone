// The ways in for models that cannot be taught as they are: which copies are offered for unpacking, which original is
// offered beside them, and the plan a search model gets. Reads tiny made-up files only; no graphics card, no network.
//   node tests/test_unpack.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";

const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-unpack-"));
process.env.FINETUNER_DATA = path.join(work, "data");

const { inspectModel, searchKind } = await import("../app/models.mjs");
const { createOriginals } = await import("../app/originals.mjs");
const { createPlans } = await import("../app/plans.mjs");
const { loadSettings } = await import("../app/settings.mjs");
const settings = loadSettings();

// a GGUF that is only a header: enough to say what kind it is
function gguf(file, kv) {
  const u32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
  const u64 = (n) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
  const str = (s) => Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)]);
  const parts = [Buffer.from("GGUF"), u32(3), u64(0), u64(Object.keys(kv).length)];
  for (const [k, v] of Object.entries(kv)) parts.push(str(k), ...(typeof v === "number" ? [u32(4), u32(v)] : [u32(8), str(v)]));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, Buffer.concat(parts));
  return file;
}
const folder = (name, config, extra = {}) => {
  const dir = path.join(work, name);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "config.json"), JSON.stringify(config));
  for (const [f, text] of Object.entries({ "tokenizer.json": "{}", ...extra })) fs.writeFileSync(path.join(dir, f), text);
  return dir;
};

let passed = 0;
async function test(name, fn) {
  try { await fn(); passed++; console.log(`  ok  ${name}`); } catch (e) { console.log(`FAIL  ${name}\n      ${e.stack}`); process.exitCode = 1; }
}

await test("a packed newer-Qwen copy is offered for unpacking, and says it needs a model's shape", async () => {
  const m = await inspectModel(gguf(path.join(work, "g", "Thing-9B-Q4_K_M.gguf"), { "general.architecture": "qwen35", "general.size_label": "9B" }));
  assert.equal(m.ok, false);
  assert.deepEqual([m.unpack.kind, m.unpack.needsShape, m.unpack.gb], ["gguf", true, 18]);
});

await test("a kind that cannot be unpacked says so and offers no button", async () => {
  const m = await inspectModel(gguf(path.join(work, "g2", "Other-Q4.gguf"), { "general.architecture": "muse-glimmer" }));
  assert.equal(m.unpack, undefined);
  assert.match(m.why, /not built yet/);
});

await test("search models and re-rankers are told apart from writing models", () => {
  assert.equal(searchKind("Qwen3-Embedding-0.6B"), "embed");
  assert.equal(searchKind("bge-base-en-v1.5", "BertModel"), "embed");
  assert.equal(searchKind("Qwen3-Reranker-0.6B-taught-accounting-20261228", "Qwen3ForCausalLM"), "rerank");
  assert.equal(searchKind("Qwen3.5-9B", "Qwen3_5ForConditionalGeneration"), "");
});

await test("the release a download names is offered as its original; Ollama copies have theirs", () => {
  const originals = createOriginals({ settings: { ...settings, sources: "", manifest: "" } });
  const file = gguf(path.join(work, "Muse-Thing-GGUF", "Muse-Thing-Q4.gguf"), { "general.architecture": "muse-glimmer" });
  fs.writeFileSync(path.join(path.dirname(file), "README.md"), "---\nlicense: apache-2.0\nbase_model:\n  - someone/Muse-Thing\n---\n# Muse\n");
  assert.deepEqual([originals.originalOf(file).repo, originals.originalOf(file).same], ["someone/Muse-Thing", true]);
  assert.equal(originals.originalOf("blob", [], { source: "Ollama", name: "qwen2.5:7b" }).repo, "Qwen/Qwen2.5-7B-Instruct");
  assert.equal(originals.originalOf(path.join(work, "alone", "x.gguf")), null);
});

await test("a search model gets its own trainer and is added to your models afterwards", () => {
  const base = folder("Tiny-Embedding", { model_type: "qwen3", architectures: ["Qwen3ForCausalLM"] });
  const corpora = { need: () => ({ id: "c", name: "C", baseModel: base, method: "finetune" }), toolArgs: () => ["python", "cut"] };
  const plans = createPlans({ settings, corpora, inuse: { current: () => null } });
  const plan = plans.make("c", { method: "finetune", settings: {} });
  assert.equal(plan.type, "search");
  const steps = plan.steps(path.join(work, "20261228120000-search-abcd"));
  assert.deepEqual(steps.map((s) => s.name), ["cut", "train", "add"]);
  const argv = steps[1].argv.join(" ");
  assert.match(argv, /train_search\.py --kind embed/);
  assert.match(argv, /--batch 16/);
  assert.match(steps[2].args.path, /Tiny-Embedding-taught-c-20261228120000$/);
});

fs.rmSync(work, { recursive: true, force: true });
console.log(`${passed} passed`);
