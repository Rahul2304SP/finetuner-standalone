// The Help button: a question about the program or about what is on the page, answered by whatever can answer now.
//
//   studio agent : the studio is here and its card is free. The question goes to a chat of its own (session finetuner-help),
//                  which loads the studio's model if it is not loaded. That chat is read-only: it answers, it changes nothing.
//   local model  : no studio, but a model server on this PC is answering and nothing else is using the card.
//   processor    : the card is busy and Ollama is here: a small model answers on the processor, slower and less able.
//   nothing      : the page shows the guide instead.
//
//   GET  /api/help              who would answer now, and why not if nobody
//   POST /api/help/ask          {question, page} -> {id}            (this PC only: it drives the studio's agent)
//   GET  /api/help/ask/<id>     {done, answer, by, error}
//
// The question is sent with the program's guide (README.md) and a short account of what the program holds now. No
// document from a corpus is sent.
import fs from "node:fs";
import path from "node:path";
import { sendJson, readJson, isLoopbackAddress } from "./http.mjs";

const SESSION = "finetuner-help";
const OLLAMA = "http://127.0.0.1:11434";
const SERVERS = [{ url: "http://127.0.0.1:1234/v1", label: "LM Studio" }, { url: `${OLLAMA}/v1`, label: "Ollama" }];
const RULES = "You are the help inside a program called Finetuner, which trains models on a person's own documents. Answer the question in plain, short sentences for someone who is not a programmer. Use the guide and the facts below. If they do not say, say you do not know. Name buttons exactly as the guide does. Do not use em dashes.";

// the smallest text model for answering on the processor: not a picture or embedding model
export const pickSmall = (models) => [...models].filter((m) => !/embed|vl\b|vl:|vision|rerank/i.test(m.name)).sort((a, b) => a.size - b.size)[0] || null;

export function createHelp(ctx, api, { fetchFn = fetch } = {}) {
  const { settings, gpu } = ctx;
  const { corpora, runs, inuse } = api;
  const studio = settings.gpu.studioUrl;
  const jobs = new Map();
  let n = 0, primed = null, line = Promise.resolve();

  const getJson = async (url, opts = {}, ms = 2500) => {
    const r = await fetchFn(url, { signal: AbortSignal.timeout(ms), ...opts });
    return { ok: r.ok, status: r.status, body: await r.json().catch(() => ({})) };
  };

  async function who() {
    let card = null, studioUp = false;
    try {
      const r = await getJson(`${studio}/api/gpu`);
      studioUp = r.ok;
      card = r.body.gpu?.active ? `The graphics card is lent to another job (${r.body.gpu.active.label}).` : null;
    } catch { /* no studio here */ }
    if (runs.active().some((r) => r.lane === "train" && r.status === "running")) card ||= "A training is running on the graphics card.";
    if (!card && studioUp) return { mode: "agent", by: "The studio's agent", note: "If its model is not loaded yet, the first answer takes a minute or two." };
    if (!card) {
      for (const s of SERVERS) {
        try {
          const id = (await getJson(`${s.url}/models`)).body.data?.[0]?.id;
          if (id) return { mode: "local", by: `${s.label}: ${id}`, url: s.url, model: id };
        } catch { /* not running */ }
      }
    } else {
      try {
        const small = pickSmall((await getJson(`${OLLAMA}/api/tags`)).body.models || []);
        if (small) return { mode: "processor", by: `${small.name} on the processor`, model: small.name, note: `${card} A small model answers on the processor instead: slower, and less able than the agent.` };
      } catch { /* no Ollama */ }
    }
    return { mode: "nothing", by: null, note: card ? `${card} Ask again when it is free.` : "No model is answering. Start the studio, LM Studio or Ollama." };
  }

  // what the program holds now, in a few lines
  async function facts(page) {
    const lines = [`The person is on the page ${String(page || "#/home").slice(0, 120)}.`];
    const card = (await gpu.state().catch(() => null))?.card;
    if (card) lines.push(`Graphics card: ${card.name}, ${Math.round(card.totalMiB / 1024)} GB, ${Math.round(card.freeMiB / 1024)} GB free now.`);
    for (const c of corpora.list()) {
      const s = corpora.cached(c.id, "status");
      lines.push(`Corpus "${c.name}" (${c.kind}): ${s?.built ? `${s.usable} usable, ${s.waiting ?? 0} still to learn, ${s.trained ?? 0} learned` : "not counted yet"}; base model ${c.baseModel ? path.basename(c.baseModel) : "not chosen"}; ${inuse.current(c.id) ? "has a trained model in use" : "nothing trained yet"}.`);
    }
    const going = runs.active();
    lines.push(going.length ? `Running now: ${going.map((r) => `${r.title} (${r.status})`).join("; ")}.` : "Nothing is running.");
    const failed = runs.list().find((r) => r.status === "failed");
    if (failed) lines.push(`The last run that failed: ${failed.title}: ${String(failed.error).slice(0, 300)}`);
    const open = /^#\/(?:insights|corpora)\/([a-z0-9-]+)/.exec(String(page || ""));
    if (open && corpora.get(open[1])) {
      const c = corpora.get(open[1]);
      let ins = null;
      try { ins = JSON.parse(fs.readFileSync(c.kind === "papers" ? path.join(c.path, "prepared", "insights.json") : path.join(corpora.dirOf(c.id), "insights.json"), "utf8")); } catch { /* not measured */ }
      if (ins) lines.push(`Measured about "${c.name}": good: ${(ins.good || []).join(" ")} Flawed: ${(ins.flaws || []).join(" ")}`);
    }
    return lines.join("\n");
  }
  const guide = () => { try { return fs.readFileSync(path.join(settings.root, "README.md"), "utf8").slice(0, 20_000); } catch { return ""; } };

  async function askAgent(question, page) {
    const headers = { "Content-Type": "application/json", "X-Agent-Session": SESSION };
    const chats = async () => (await getJson(`${studio}/api/chats`, { headers }, 15_000)).body;
    let list = await chats();
    if (!list.chats?.length) {
      await getJson(`${studio}/api/chats`, { method: "POST", headers, body: JSON.stringify({ title: "Finetuner help", messages: [] }) }, 15_000);
      list = await chats();
    }
    // read-only before anything is asked, every time: a help question must not be able to change or run anything
    const set = await getJson(`${studio}/api/settings`, { method: "POST", headers, body: JSON.stringify({ permissionMode: "conservative" }) }, 30_000);
    if (!set.ok || set.body.status === "error") throw new Error(`the studio did not set the chat to read-only: ${set.body.response || set.status}`);
    const first = primed !== list.activeChatId;
    const message = `${first ? `${RULES}\n\nTHE GUIDE\n${guide()}\n\n` : ""}FACTS NOW\n${await facts(page)}\n\nQUESTION\n${question}`;
    const r = await getJson(`${studio}/api/chat`, { method: "POST", headers, body: JSON.stringify({ message, attachments: [], audioAttachments: [], mediaAttachments: [], documentAttachments: [] }) }, 15 * 60_000);
    if (!r.ok || r.body.status === "error") throw new Error(r.body.response || `the studio answered ${r.status}`);
    primed = list.activeChatId;
    return String(r.body.response || "");
  }

  async function askModel(found, question, page) {
    const messages = [{ role: "system", content: `${RULES}\n\nTHE GUIDE\n${guide()}` }, { role: "user", content: `FACTS NOW\n${await facts(page)}\n\nQUESTION\n${question}` }];
    const onCpu = found.mode === "processor";
    const r = onCpu
      // num_gpu 0: nothing of this model goes on the card, which is in use
      ? await getJson(`${OLLAMA}/api/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: found.model, messages, stream: false, keep_alive: "3m", options: { num_gpu: 0, num_ctx: 8192, num_predict: 500, temperature: 0.2 } }) }, 15 * 60_000)
      : await getJson(`${found.url}/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: found.model, messages, temperature: 0.2, max_tokens: 1200 }) }, 10 * 60_000);
    const text = onCpu ? r.body.message?.content : r.body.choices?.[0]?.message?.content;
    if (!r.ok || !text) throw new Error(r.body.error?.message || r.body.error || `the model answered ${r.status}`);
    return String(text);
  }

  async function ask({ question, page }) {
    const q = String(question || "").trim().slice(0, 4000);
    if (!q) throw new Error("type a question");
    if ([...jobs.values()].some((j) => !j.done)) throw new Error("the last question is still being answered");
    const found = await who();
    if (found.mode === "nothing") throw new Error(found.note);
    const id = `h${Date.now().toString(36)}${++n}`;
    const job = { done: false, by: found.by };
    jobs.set(id, job);
    for (const old of [...jobs.keys()].slice(0, -20)) jobs.delete(old);
    line = line.then(async () => {
      try {
        const answer = found.mode === "agent" ? await askAgent(q, page) : await askModel(found, q, page);
        job.answer = answer.replace(/<think>[\s\S]*?<\/think>/g, "").trim() || "(no answer came back)";
      } catch (e) { job.error = e.name === "TimeoutError" ? "no answer came within the time limit" : e.message; }
      job.done = true;
    });
    return { id, by: found.by };
  }

  async function handle(req, url) {
    const p = url.pathname;
    if (p === "/api/help" && req.method === "GET") { const w = await who(); return { mode: w.mode, by: w.by, note: w.note || null, studio: w.mode === "agent" ? studio : null }; }
    if (p === "/api/help/ask" && req.method === "POST") {
      if (!isLoopbackAddress(req.socket.remoteAddress)) return { code: 403, error: "help can be asked only on the PC the program runs on" };
      return await ask(await readJson(req, 20_000));
    }
    const m = /^\/api\/help\/ask\/([a-z0-9]+)$/.exec(p);
    if (m && req.method === "GET") return jobs.get(m[1]) || { code: 404, error: "that question is gone: ask it again" };
    return null;
  }

  async function route(req, res, url) {
    if (url.pathname !== "/api/help" && !url.pathname.startsWith("/api/help/")) return false;
    let out;
    try { out = (await handle(req, url)) || { code: 404, error: "nothing here" }; } catch (e) { out = { code: 400, error: e.message }; }
    if (out.code) { req.resume?.(); sendJson(res, out.code, { status: "error", response: out.error }); }
    else sendJson(res, 200, { ...out, status: "success" });
    return true;
  }

  return { route, who, ask };
}
