// "What is in this corpus" and, when a model on this PC (or one you name) is answering, its advice.
//
//   GET  /api/insights/<id>          the figures (corpus/insights.py made them), the saved advice and why it cannot be made
//   POST /api/insights/<id>/make     work the figures out again (a run, like reading new documents)
//   POST /api/insights/<id>/advice   {server, model, question}: ask a model about the figures; the answer is kept
//   GET  /api/insights/models        which model servers are answering right now
//   POST /api/insights/models        {url}: another address to ask (this PC only)
//
// The model is given the figures, never the documents. It changes nothing: settings it suggests are only shown, and are
// saved by the button on the page. It is not asked while the graphics card is lent to a job or a training is running,
// because asking a server that loads on demand would put a second model on the card.
import fs from "node:fs";
import path from "node:path";
import { sendJson, readJson, isLoopbackAddress } from "./http.mjs";
import { readJsonFile, writeJsonFile, expandPath } from "./settings.mjs";
import { FINETUNE_SETTINGS, valuesFor } from "./plans.mjs";

const HOUR = 3_600_000;
const REBUILD_FRESH = 12 * HOUR; // as corpus/catalogue.py: a catalogue.db.tmp younger than this means a merge is writing
const KNOWN = [
  { url: "http://127.0.0.1:8090/v1", label: "The studio's chat model" },
  { url: "http://127.0.0.1:1234/v1", label: "LM Studio" },
  { url: "http://127.0.0.1:11434/v1", label: "Ollama" },
];
const tidy = (u) => String(u || "").trim().replace(/\/+$/, "");
const onThisPc = (u) => { try { return ["127.0.0.1", "localhost", "[::1]"].includes(new URL(u).hostname); } catch { return false; } };

// the figures cut down to what a model needs: long tables are shortened, nothing from inside a document is in them
export function brief(ins) {
  const top = (a, n) => (Array.isArray(a) ? a.slice(0, n) : a);
  return {
    corpus: ins.corpus, totals: ins.totals, by_year: ins.by_year, by_source: top(ins.by_source, 12), by_field: top(ins.by_field, 12),
    by_licence: top(ins.by_licence, 8), by_language: top(ins.by_language, 8), set_aside: top(ins.set_aside, 8), arxiv_categories: top(ins.arxiv_categories, 20),
    topics: (ins.topics || []).map(({ name, papers, chars, median_chars, by_form }) => ({ name, papers, chars, median_chars, by_form })),
    text_check: top(ins.text_check?.by_source, 8), good: ins.good, flaws: ins.flaws, training_time: ins.training_time,
  };
}

// the last ```json block of an answer -> settings the Finetuner accepts; anything else in it is ignored
export function suggested(answer, current = {}) {
  const blocks = [...String(answer).matchAll(/```(?:json)?\s*([\s\S]*?)```/g)];
  let raw = null;
  for (const b of blocks.reverse()) { try { raw = JSON.parse(b[1]); break; } catch { /* not JSON */ } }
  const wanted = raw?.settings ?? raw;
  const out = [];
  if (!wanted || typeof wanted !== "object" || Array.isArray(wanted)) return out;
  for (const s of FINETUNE_SETTINGS) {
    if (!(s.key in wanted)) continue;
    let value;
    try { value = valuesFor("finetune", { [s.key]: wanted[s.key] })[s.key]; } catch { continue; }
    const was = current[s.key] ?? s.default;
    if (String(value) !== String(was)) out.push({ key: s.key, label: s.label, was, value });
  }
  return out;
}
const withoutJson = (t) => String(t).replace(/```json[\s\S]*?```/g, "").trim();

export function createInsights(ctx, api, { fetchFn = fetch } = {}) {
  const { settings, gpu } = ctx;
  const { corpora, runs } = api;
  const script = path.join(settings.root, "corpus", "insights.py");
  const addressFile = path.join(settings.dataDir, "advisor.json");

  const paperDir = (c) => path.join(expandPath(c.path, settings.root), "prepared");
  const figuresFile = (c) => (c.kind === "papers" ? path.join(paperDir(c), "insights.json") : path.join(corpora.dirOf(c.id), "insights.json"));
  const figures = (c) => { try { return readJsonFile(figuresFile(c)); } catch { return null; } };
  const running = (id) => runs.active().find((r) => r.type === "insights" && r.info?.corpus === id) || null;

  function blocked(c) {
    if (c.kind === "media") return "Pictures, video and sound have no text to measure.";
    if (c.kind === "papers") {
      if (!fs.existsSync(expandPath(c.path, settings.root))) return `Its folder is not on this PC: ${c.path}. Point the corpus at it in its settings.`;
      if (!fs.existsSync(path.join(paperDir(c), "catalogue.db"))) return "The paper list has not been made yet. Press Update the paper list on the corpus page.";
      const tmp = path.join(paperDir(c), "catalogue.db.tmp");
      if (fs.existsSync(tmp) && Date.now() - fs.statSync(tmp).mtimeMs < REBUILD_FRESH) return "The paper list is being rebuilt at the moment. Try again when that is done.";
      return null;
    }
    return fs.existsSync(path.join(corpora.dirOf(c.id), "catalogue.db")) ? null : "Its documents have not been read yet. Press Read new documents on the corpus page.";
  }

  function view(c) {
    const run = running(c.id);
    const why = blocked(c);
    let failed = null;
    if (!run) {
      const last = runs.list().find((r) => r.type === "insights" && r.info?.corpus === c.id);
      if (last?.status === "failed") failed = last.error;
    }
    return { corpus: { id: c.id, name: c.name, kind: c.kind, path: c.path, cats: c.cats || [] }, insights: figures(c), blocked: why, failed,
      running: run ? { id: run.id, stage: run.progress?.stage || run.status, progress: run.progress?.percent ?? null } : null,
      advice: readJsonFile(path.join(corpora.dirOf(c.id), "advice.json")) };
  }

  function make(c) {
    if (running(c.id)) throw new Error("it is being worked out already");
    const why = blocked(c);
    if (why) throw new Error(why);
    return runs.create({ type: "insights", lane: "light", corpus: null, info: { corpus: c.id }, title: `Measure the corpus: ${c.name}`,
      steps: () => [{ name: "insights", label: "Counting and reading a sample", needsResult: true,
        argv: [settings.python.train || "python", "-I", script, "--def", corpora.resolved(c.id).file, "--data", corpora.dirOf(c.id)] }] });
  }

  // ---------------------------------------------------------------- the model
  const address = () => tidy(readJsonFile(addressFile)?.url ?? settings.advisor?.url);
  async function servers() {
    const own = address();
    const list = [...(own && !KNOWN.some((k) => k.url === own) ? [{ url: own, label: "The address you gave" }] : []), ...KNOWN];
    const found = await Promise.all(list.map(async (s) => {
      try {
        const r = await fetchFn(`${s.url}/models`, { signal: AbortSignal.timeout(2500) });
        const j = await r.json();
        const models = (j.data || []).map((m) => m.id).filter(Boolean);
        return models.length ? { ...s, models } : null;
      } catch { return null; }
    }));
    return { address: own, servers: found.filter(Boolean), busy: await cardBusy() };
  }
  async function cardBusy() {
    if (runs.active().some((r) => r.lane === "train" && r.status === "running")) return "A training is running on the graphics card.";
    try {
      const r = await fetchFn(`${settings.gpu.studioUrl}/api/gpu`, { signal: AbortSignal.timeout(2500) });
      const job = (await r.json()).gpu?.active;
      if (job) return `The graphics card is lent to another job (${job.label}).`;
    } catch { /* no studio here */ }
    return null;
  }

  async function advise(c, { server, model, question = "" }) {
    const ins = figures(c);
    if (!ins) throw new Error("work the figures out first");
    const now = await servers();
    const at = now.servers.find((s) => s.url === tidy(server));
    if (!at || !at.models.includes(model)) throw new Error("that model is not answering any more; look again");
    if (now.busy && onThisPc(at.url)) throw new Error(`${now.busy} Ask when it is free, or give the address of a model on another machine.`);
    const card = (await gpu.state().catch(() => null))?.card;
    const current = c.training?.finetune || {};
    const list = FINETUNE_SETTINGS.filter((s) => s.type !== "text").map((s) => `${s.key} (${s.label}; now ${current[s.key] ?? s.default}${s.type === "select" ? `; one of ${s.options.map(([o]) => o).join(", ")}` : `; ${s.min ?? ""} to ${s.max ?? "any"}`})`);
    const messages = [
      { role: "system", content: "You help a person decide how to fine-tune a language model on their own material. You are given measured figures about one corpus. Use only those figures; when something is not in them, say you do not know. Write plain, short sentences for someone who is not a programmer. Do not use em dashes." },
      { role: "user", content: [
        `Figures about the corpus "${c.name}" (chars are characters; a token is about 4):`, JSON.stringify(brief(ins)),
        `Graphics card of this PC: ${card ? `${card.name}, ${Math.round(card.totalMiB / 1024)} GB` : "unknown"}. Base model: ${c.baseModel ? path.basename(c.baseModel) : "not chosen"}.`,
        question ? `The person asks: ${String(question).slice(0, 2000)}` : "Say in three short sections: what this corpus is good for and not good for; what to leave out; how to train on it (how much first, and how long that takes).",
        `If you would change a training setting, end with a block \`\`\`json {"settings": {"key": value}} \`\`\` using only these keys: ${list.join("; ")}.`,
      ].join("\n\n") },
    ];
    let r;
    try {
      r = await fetchFn(`${at.url}/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, signal: AbortSignal.timeout(10 * 60_000),
        body: JSON.stringify({ model, messages, temperature: 0.3, max_tokens: 2000, chat_template_kwargs: { enable_thinking: false } }) });
    } catch (e) { throw new Error(`the model did not answer (${e.message})`); }
    const j = await r.json().catch(() => ({}));
    const answer = String(j.choices?.[0]?.message?.content || "").replace(/<think>[\s\S]*?<\/think>/g, "").trim();
    if (!r.ok || !answer) throw new Error(`the model did not answer: ${j.error?.message || `code ${r.status}`}`);
    const advice = { at: new Date().toISOString(), model, server: at.label, question: String(question).slice(0, 2000), text: withoutJson(answer), settings: suggested(answer, current), figuresMade: ins.made };
    writeJsonFile(path.join(corpora.dirOf(c.id), "advice.json"), advice);
    return advice;
  }

  async function handle(req, url) {
    const p = url.pathname;
    if (p === "/api/insights/models") {
      if (req.method === "GET") return await servers();
      if (req.method !== "POST") return null;
      if (!isLoopbackAddress(req.socket.remoteAddress)) return { code: 403, error: "the address can only be changed on the PC the program runs on" };
      const next = tidy((await readJson(req, 2000)).url);
      if (next && !/^https?:\/\/[^\s]+$/.test(next)) throw new Error("give an address that starts with http:// or https://, for example http://192.168.1.20:8080/v1");
      writeJsonFile(addressFile, { url: next });
      return await servers();
    }
    const m = /^\/api\/insights\/([A-Za-z0-9_-]+)(?:\/(make|advice))?$/.exec(p);
    if (!m) return null;
    const c = corpora.get(m[1]);
    if (!c) return { code: 404, error: "no such corpus" };
    if (req.method === "GET" && !m[2]) return view(c);
    if (req.method !== "POST") return null;
    const body = await readJson(req, 20_000);
    if (m[2] === "make") { const run = make(c); return { run: { id: run.id } }; }
    if (m[2] === "advice") return { advice: await advise(c, body) };
    return null;
  }

  async function route(req, res, url) {
    if (!url.pathname.startsWith("/api/insights/")) return false;
    let out;
    try { out = (await handle(req, url)) || { code: 404, error: "nothing here" }; } catch (e) { out = { code: 400, error: e.message }; }
    if (out.error && out.code) { req.resume?.(); sendJson(res, out.code, { status: "error", response: out.error }); }
    else sendJson(res, 200, { ...out, status: "success" });
    return true;
  }

  return { route, view, make, advise, servers };
}
