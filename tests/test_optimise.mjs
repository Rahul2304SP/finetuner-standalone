// "Optimise for this PC" and the smaller-batch retry, with pretend cards and a pretend model folder. No card is used.
//   node tests/test_optimise.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { optimise, thisPc, largestBatch, smallerBatch, ranOutOfMemory } from "../app/optimise.mjs";

const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-opt-"));
// a model folder of a given size: only the header of the weights file is read, so the file itself stays tiny
function model(name, params, config) {
  const dir = path.join(work, name);
  fs.mkdirSync(dir);
  const head = Buffer.from(JSON.stringify({ w: { dtype: "BF16", shape: [params], data_offsets: [0, params * 2] } }));
  const size = Buffer.alloc(8);
  size.writeBigUInt64LE(BigInt(head.length));
  fs.writeFileSync(path.join(dir, "model.safetensors"), Buffer.concat([size, head]));
  fs.writeFileSync(path.join(dir, "config.json"), JSON.stringify(config));
  fs.writeFileSync(path.join(dir, "tokenizer.json"), "{}");
  return dir;
}
const pc = (totalGB, freeGB = totalGB, mode = "studio") => ({ card: { name: "Pretend", totalGB, freeGB }, cores: 8, threads: 16, ramGB: 64, mode });
const small = model("small", 2e9, { model_type: "qwen3", hidden_size: 2048, num_hidden_layers: 24, vocab_size: 150000 });
const nine = model("nine", 9.7e9, { model_type: "qwen3_5", hidden_size: 4096, num_hidden_layers: 32, vocab_size: 248320 });
const moe = model("moe", 35e9, { model_type: "qwen4_moe", num_experts: 256, hidden_size: 2048, num_hidden_layers: 40 });
let passed = 0;
const test = async (name, fn) => { await fn(); passed++; console.log(`PASS  ${name}`); };

await test("the batch only takes sizes that keep each update the same", () => {
  assert.equal(largestBatch(4, 1, 10), 4);
  assert.equal(largestBatch(4, 1, 3), 2);
  assert.equal(largestBatch(4, 5, 3), 1);
  assert.equal(largestBatch(32, 2, 20), 8);
});
await test("a small model on a big card gets the whole update at once", async () => {
  const r = await optimise({ base: small, pc: pc(32) });
  assert.deepEqual([r.settings.batch, r.settings.gradAccum, r.settings.bits], ["4", "1", "16"]);
});
await test("a smaller card gets a smaller batch or 4-bit, never a different update size", async () => {
  const a = await optimise({ base: nine, pc: pc(32) }), b = await optimise({ base: nine, pc: pc(16) });
  assert.equal(a.settings.bits, "16");
  assert.equal(b.settings.bits, "4");
  for (const r of [a, b]) assert.equal(Number(r.settings.batch) * Number(r.settings.gradAccum), 4);
  assert.ok(Number(a.settings.batch) >= 1 && Number(a.settings.batch) <= 4);
});
await test("a mixture-of-experts model keeps one window at a time and as many layers on the card as fit", async () => {
  const r = await optimise({ base: moe, pc: pc(32) });
  assert.deepEqual([r.settings.experts, r.settings.batch, r.settings.gradAccum, r.settings.resident, r.settings.evalBatch], ["compact", "1", "4", "-1", "2"]);
});
await test("a model built from nothing uses the card and the processor", async () => {
  const r = await optimise({ method: "scratch", current: { size: "s1b" }, pc: pc(12) });
  assert.equal(Number(r.settings.batch) * Number(r.settings.accum), 32);
  assert.ok(Number(r.settings.batch) < 32);
  assert.equal(r.settings.workers, "14");
});
await test("no card, nothing is changed", async () => {
  const r = await optimise({ base: small, pc: { card: null, cores: 4, ramGB: 8, mode: "direct" } });
  assert.deepEqual(r.settings, {});
});
await test("cores and threads are told apart", async () => {
  const real = await thisPc(null, "direct");
  assert.ok(real.threads === os.cpus().length && (real.cores === null || (real.cores >= 1 && real.cores <= real.threads)), JSON.stringify(real));
});
await test("out of memory is recognised and the batch is halved", () => {
  assert.ok(ranOutOfMemory("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"));
  assert.ok(!ranOutOfMemory("KeyError: text"));
  assert.deepEqual(smallerBatch(["py", "--batch", "4", "--grad-accum", "1"]), ["py", "--batch", "2", "--grad-accum", "2"]);
  assert.deepEqual(smallerBatch(["py", "--batch", "32", "--accum", "1"]), ["py", "--batch", "16", "--accum", "2"]);
  assert.equal(smallerBatch(["py", "--batch", "1", "--grad-accum", "4"]), null);
});
console.log(`${passed} passed`);
fs.rmSync(work, { recursive: true, force: true });
