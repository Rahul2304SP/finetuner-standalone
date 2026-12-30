// The Help button's choices, with a pretend studio and pretend model servers. Nothing is loaded and nothing is called.
//   node tests/test_help.mjs
import assert from "node:assert/strict";
import { createHelp, pickSmall } from "../app/help.mjs";
import { APP_ROOT } from "../app/settings.mjs";

let passed = 0;
const test = async (name, fn) => { await fn(); passed++; console.log(`PASS  ${name}`); };

// what is "there": the studio (and whether its card is lent), Ollama and its models
let world, calls;
const reply = (body, status = 200) => ({ ok: status < 300, status, json: async () => body });
const fetchFn = async (url, opts = {}) => {
  const p = url.replace(/^https?:\/\/127\.0\.0\.1:/, "");
  calls.push({ p, headers: opts.headers || {}, body: opts.body ? JSON.parse(opts.body) : null });
  if (p.startsWith("3000/")) {
    if (!world.studio) throw new Error("refused");
    if (p === "3000/api/gpu") return reply({ gpu: { active: world.job ? { label: world.job } : null } });
    if (p === "3000/api/chats") return reply({ activeChatId: "c1", chats: calls.filter((c) => c.p === "3000/api/chats" && c.body).length ? [{ id: "c1" }] : [] });
    if (p === "3000/api/settings") return reply({ status: world.readOnlyFails ? "error" : "success" });
    if (p === "3000/api/chat") return reply({ status: "success", response: "<think>x</think>Press New corpus." });
  }
  if (p.startsWith("11434/") && world.ollama) {
    if (p === "11434/api/tags") return reply({ models: world.ollama });
    if (p === "11434/v1/models") return reply({ data: [{ id: world.ollama[0].name }] });
    if (p === "11434/api/chat") return reply({ message: { content: "From the processor." } });
  }
  throw new Error("refused");
};
const make = () => {
  calls = [];
  return createHelp({ settings: { root: APP_ROOT, gpu: { studioUrl: "http://127.0.0.1:3000" } }, gpu: { state: async () => ({ card: null }) } },
    { corpora: { list: () => [], get: () => null, cached: () => null }, runs: { active: () => [], list: () => [] }, inuse: { current: () => null } }, { fetchFn });
};
const answer = async (help, question) => {
  const { id } = await help.ask({ question, page: "#/corpora" });
  const res = {};
  for (let i = 0; i < 100; i++) {
    await help.route({ method: "GET", resume() {} }, { writeHead() {}, end: (s) => Object.assign(res, JSON.parse(s)), setHeader() {} }, new URL(`http://x/api/help/ask/${id}`));
    if (res.done) return res;
    await new Promise((r) => setTimeout(r, 10));
  }
  throw new Error("no answer");
};
const small = [{ name: "qwen2.5vl:7b", size: 6 }, { name: "qwen2.5:7b", size: 5 }, { name: "nomic-embed-text", size: 1 }];

await test("the processor model is a small text model, not a picture or embedding one", () => assert.equal(pickSmall(small).name, "qwen2.5:7b"));

await test("with the studio free, its agent answers in a read-only chat that is set before the question is sent", async () => {
  world = { studio: true, ollama: small };
  const help = make();
  assert.equal((await help.who()).mode, "agent");
  const got = await answer(help, "How do I add documents?");
  assert.equal(got.answer, "Press New corpus.");
  const order = calls.map((c) => c.p);
  assert.ok(order.indexOf("3000/api/settings") >= 0 && order.indexOf("3000/api/settings") < order.indexOf("3000/api/chat"));
  assert.deepEqual(calls.find((c) => c.p === "3000/api/settings").body, { permissionMode: "conservative" });
  const sent = calls.find((c) => c.p === "3000/api/chat");
  assert.equal(sent.headers["X-Agent-Session"], "finetuner-help");
  assert.ok(sent.body.message.includes("THE GUIDE") && sent.body.message.includes("How do I add documents?"));
  await answer(help, "And then?");
  assert.ok(!calls.filter((c) => c.p === "3000/api/chat").at(-1).body.message.includes("THE GUIDE"), "the guide is sent once per chat");
});

await test("if the chat cannot be made read-only, nothing is asked", async () => {
  world = { studio: true, readOnlyFails: true };
  const got = await answer(make(), "Hello?");
  assert.match(got.error, /read-only/);
  assert.ok(!calls.some((c) => c.p === "3000/api/chat"));
});

await test("while the card is lent, only the processor answers", async () => {
  world = { studio: true, job: "lab: pages.py", ollama: small };
  const help = make();
  assert.equal((await help.who()).mode, "processor");
  assert.equal((await answer(help, "Hello?")).answer, "From the processor.");
  assert.equal(calls.find((c) => c.p === "11434/api/chat").body.options.num_gpu, 0);
  assert.ok(!calls.some((c) => c.p === "3000/api/chat" || c.p.endsWith("chat/completions")));
});

await test("with nothing to ask it says why", async () => {
  world = { studio: true, job: "lab: pages.py" };
  const help = make();
  assert.equal((await help.who()).mode, "nothing");
  await assert.rejects(help.ask({ question: "Hello?" }), /lent to another job/);
  world = {};
  assert.match((await make().who()).note, /No model is answering/);
});

console.log(`\n${passed} passed`);
