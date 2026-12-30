// Question and answer pairs of a corpus, for the "Questions and answers" way of training. They live in
// data/corpora/<id>/qa.jsonl. A pair a model wrote waits for the owner ("pending") and is trained on only once approved.
// Pairs the corpus already holds (chat records in its own files) are the owner's data and come in approved.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { readJsonFile, writeJsonFile, expandPath } from "./settings.mjs";

export const FEWEST = 8; // approved pairs before training starts: some to learn from and some to score on
const STATUSES = ["pending", "approved", "rejected"];

const lines = (file) => {
  try { return fs.readFileSync(file, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)); }
  catch (e) { if (e.code === "ENOENT") return []; throw e; }
};
const write = (file, rows) => {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(`${file}.tmp`, rows.map((r) => `${JSON.stringify(r)}\n`).join(""), "utf8");
  fs.renameSync(`${file}.tmp`, file);
};
const hash = (s) => crypto.createHash("sha256").update(s).digest("hex").slice(0, 16);
const rowOf = (p) => ({ messages: p.messages || [{ role: "user", content: p.question }, { role: "assistant", content: p.answer }] });

// model servers that may already be running on this PC: the chat studio's own, LM Studio, Ollama
export const SERVERS = [["http://127.0.0.1:8090/v1", "The studio's chat model"], ["http://127.0.0.1:1234/v1", "LM Studio"], ["http://127.0.0.1:11434/v1", "Ollama"]];
const isLocal = (url) => { try { const u = new URL(url); return u.protocol === "http:" && ["127.0.0.1", "localhost", "[::1]"].includes(u.hostname); } catch { return false; } };

export function createQA({ settings, corpora, runs, fetchFn = fetch }) {
  const fileOf = (id) => path.join(corpora.dirOf(corpora.need(id).id), "qa.jsonl");
  const read = (id) => lines(fileOf(id));

  const counts = (rows) => ({ total: rows.length, ...Object.fromEntries(STATUSES.map((s) => [s, rows.filter((r) => r.status === s).length])) });

  function list(id, { status = "", from = 0, take = 50 } = {}) {
    const rows = read(id);
    const shown = status ? rows.filter((r) => r.status === status) : rows;
    return { counts: counts(rows), fewest: FEWEST, pairs: shown.slice(from, from + take), more: Math.max(0, shown.length - from - take) };
  }

  // adds what is not there yet (the same question counts as there)
  function add(id, pairs) {
    const rows = read(id);
    const have = new Set(rows.map((r) => r.id));
    let added = 0;
    for (const p of pairs) {
      const key = hash(p.messages ? JSON.stringify(p.messages) : p.question.trim().toLowerCase());
      if (have.has(key)) continue;
      have.add(key);
      rows.push({ id: key, status: "pending", ...p, at: new Date().toISOString() });
      added++;
    }
    write(fileOf(id), rows);
    return added;
  }

  // body: { pair: id, status?, question?, answer? } or { every: "pending", status }
  function change(id, body) {
    const rows = read(id);
    if (body.status !== undefined && !STATUSES.includes(body.status)) throw new Error("a pair is pending, approved or rejected");
    if (body.every !== undefined) {
      if (!STATUSES.includes(body.every) || !body.status) throw new Error("say which pairs to change, and to what");
      for (const r of rows) if (r.status === body.every) r.status = body.status;
    } else {
      const r = rows.find((x) => x.id === body.pair);
      if (!r) throw new Error("no such pair");
      for (const k of ["question", "answer"]) if (body[k] !== undefined && !r.messages) {
        const v = String(body[k]).trim();
        if (!v) throw new Error("a question and an answer cannot be empty");
        r[k] = v;
      }
      if (body.status !== undefined) r.status = body.status;
    }
    write(fileOf(id), rows);
    return counts(rows);
  }

  function typed(id, body) {
    const question = String(body.question || "").trim(), answer = String(body.answer || "").trim();
    if (!question || !answer) throw new Error("write both a question and an answer");
    if (!add(id, [{ question, answer, by: "you", status: "approved" }])) throw new Error("that question is already there");
    return counts(read(id));
  }

  // who on this PC can be asked to write questions now
  async function writers() {
    const out = [];
    for (const [url, label] of SERVERS) {
      try {
        const r = await fetchFn(`${url}/models`, { signal: AbortSignal.timeout(1500) });
        for (const m of (await r.json()).data || []) if (m?.id && !/embed|rerank/i.test(m.id)) out.push({ server: url, model: m.id, label: `${label}: ${path.basename(m.id)}` });
      } catch { /* not running */ }
    }
    return out;
  }
  // the card may be lent to another job, and then no model server is to be woken
  async function busy() {
    if (runs.active().some((r) => r.lane === "train" && r.status === "running")) return "a training is running on the graphics card";
    try {
      const held = (await (await fetchFn(`${settings.gpu.studioUrl}/api/gpu`, { signal: AbortSignal.timeout(2500) })).json()).gpu?.active;
      return held ? `the graphics card is lent to another job (${held.label})` : "";
    } catch { return ""; } // no studio here
  }

  // ---- making pairs: look in the corpus for pairs it already has; if there are none, a chat model writes some from its documents
  // input: { server, model } (a model server on this PC) or { writer } (a model folder), and { passages, per }
  async function make(id, input = {}) {
    const c = corpora.need(id);
    if (c.kind === "media") throw new Error("questions are written from text: this corpus holds pictures, video or sound");
    const server = String(input.server || "").trim(), model = String(input.model || "").trim();
    const writer = server ? "" : expandPath(String(input.writer || c.baseModel || "").trim(), settings.root);
    if (server) {
      if (!isLocal(server)) throw new Error("only a model server on this PC can be asked: the passages are your documents");
      const why = await busy();
      if (why) throw new Error(`not now: ${why}`);
    } else if (!writer || !fs.existsSync(path.join(writer, "config.json"))) throw new Error("choose the chat model that is to write the questions (its folder, with config.json in it)");
    const prompts = String(input.prompts || "").split(/\r?\n/).map(s => s.trim()).filter(Boolean);
    if (prompts.length > 500) throw Error("Distil up to 500 questions at a time.");
    const passages = Math.min(500, Math.max(1, Math.round(Number(input.passages) || 40))), per = Math.min(6, Math.max(1, Math.round(Number(input.per) || 3)));
    return runs.create({
      type: prompts.length ? "distil" : "pairs", lane: server ? "light" : "train", corpus: c.id, title: prompts.length ? "Distil teacher responses · " + c.name : `Write questions and answers: ${c.name}`, params: { passages, per }, info: { writer: writer || model || server },
      steps: (dir) => {
        const data = path.join(dir, "data"), found = path.join(data, "passages.jsonl"), made = path.join(data, "pairs.jsonl");
        const chats = path.join(data, "has-pairs"), whole = path.join(data, "all");
        if (prompts.length) {
          write(found, prompts.map(question => ({ question })));
          return [
            { name: "teacher", label: "Collecting teacher responses for review", needsResult: true, ...(server ? {} : { gpu:true, needMiB:20000 }),
              argv:[settings.python.train || "python", path.join(settings.root,"trainers","dense","make_qa.py"), ...(server ? ["--server",server,"--model",model] : ["--writer",writer]), "--passages",found,"--out",made,"--distil"] },
            { name: "store", label: "Saving pending teacher responses", call: "qaStore", args: { corpusId:c.id, made, whole, teacher:model || path.basename(writer) || server } },
          ];
        }
        return [
          { name: "cut", label: "Reading some of your documents", needsResult: true,
            argv: corpora.toolArgs(c.id, "cut", ["--out", data, "--tagged", "--which", "all", "--replay", "0", "--max-docs", String(passages * 2), "--max-chars", "0", "--held-docs", "0", "--sample", "--seed", String(Date.now() % 100000)]) },
          { name: "look", label: "Looking for questions and answers already in them", call: "qaLook", args: { corpusId: c.id, data, passages } },
          // the owner's own pairs are all taken, not just the ones that happened to be in the sample
          { name: "all", label: "Reading all the questions and answers the corpus holds", needsResult: true, onlyIf: chats,
            argv: corpora.toolArgs(c.id, "cut", ["--out", whole, "--tagged", "--which", "all", "--replay", "0", "--max-docs", "0", "--max-chars", "0", "--held-docs", "0"]) },
          { name: "write", label: "Writing questions from your documents", needsResult: true, onlyIf: found, ...(server ? {} : { gpu: true, needMiB: 20000, maxMinutes: 720 }),
            argv: [settings.python.train || "python", path.join(settings.root, "trainers", "dense", "make_qa.py"), ...(server ? ["--server", server, "--model", model] : ["--writer", writer]), "--passages", found, "--out", made, "--per", String(per)] },
          { name: "store", label: "Putting them in front of you to check", call: "qaStore", args: { corpusId: c.id, made, whole } },
        ];
      },
    });
  }

  // a passage of a document, ending at the end of a line where it can
  const passageOf = (text, size = 3000) => {
    if (text.length <= size) return text;
    const from = crypto.randomInt(0, text.length - size);
    const start = text.indexOf("\n", from) + 1 || from, part = text.slice(start > from + 800 ? from : start, start + size);
    const end = part.lastIndexOf("\n");
    return end > size / 2 ? part.slice(0, end) : part;
  };

  const chatsIn = (rows) => rows.filter((r) => Array.isArray(r.messages) && r.messages.at(-1)?.role === "assistant");
  const ownPairs = (chats) => chats.map((r) => {
    const two = r.messages.length === 2;
    return { ...(two ? { question: r.messages[0].content, answer: r.messages[1].content } : { messages: r.messages }), by: "corpus", status: "approved", source: r.id, licensed: !!r.licensed };
  });

  // One assignment for an entire source. Keep the original decision when approval, licence or order changes.
  function split(id) {
    const dir = corpora.dirOf(id);
    const ledger = path.join(dir, "qa-split.json");
    const state = readJsonFile(ledger, { groups: {}, pairs: {} });
    const rows = read(id).filter(r => r.status === "approved");
    const key = r => hash(r.source ? "doc:" + r.source : "pair:" + r.id);
    const trained = new Set(lines(path.join(dir, "trained.jsonl")).map(x => x.key));
    if (!fs.existsSync(ledger)) {
      // Recover old held questions before the first upgrade. Prefer quarantine over reusing
      // examples that have already appeared on both sides of the split.
      const byText = new Map(rows.map(r => [JSON.stringify(rowOf(r)), key(r)]));
      const seen = (group, role) => {
        const old = state.groups[group];
        state.groups[group] = old && old !== role ? "quarantine" : role;
      };
      for (const run of runs.list().filter(x => x.corpus === id && x.type === "finetune")) {
        const folder = path.join(runs.dirOf(run.id), "data");
        const manifest = readJsonFile(path.join(folder, "manifest.json"));
        if (!manifest) continue;
        for (const k of manifest.keys || []) trained.add(k);
        if (run.params.technique !== "sft") continue;
        for (const role of ["held","train"]) for (const r of lines(path.join(folder, role + ".jsonl"))) {
          const group = byText.get(JSON.stringify(r));
          if (group) seen(group, role);
        }
      }
    }
    const groups = new Map();
    for (const r of rows) {
      const g = key(r);
      groups.set(g, (groups.get(g) || 0) + 1);
      if (r.source && trained.has(r.source)) state.groups[g] = ["held","quarantine"].includes(state.groups[g]) ? "quarantine" : "train";
    }
    let held = 0;
    for (const [g,n] of groups) if (state.groups[g] === "held") held += n;
    const target = rows.length >= FEWEST ? Math.max(2, Math.round(rows.length / 10)) : 0;
    for (const g of [...groups.keys()].sort()) {
      if (state.groups[g]) continue;
      if (held < target && held + groups.get(g) < rows.length) {
        state.groups[g] = "held";
        held += groups.get(g);
      } else if (groups.size > 1 || rows.length < FEWEST) state.groups[g] = "train";
    }
    const reserved = new Set();
    for (const r of rows) {
      const role = state.groups[key(r)];
      state.pairs[r.id] = role;
      if (r.source && (role === "held" || role === "quarantine")) reserved.add(r.source);
    }
    writeJsonFile(ledger, state);
    if (reserved.size) {
      const file = path.join(dir, "held.txt");
      const existing = new Set(fs.existsSync(file) ? fs.readFileSync(file, "utf8").split(/\r?\n/) : []);
      const extra = [...reserved].map(k => JSON.stringify({ key: k })).filter(k => !existing.has(k));
      if (extra.length) fs.appendFileSync(file, "\n" + extra.join("\n") + "\n");
    }
    return state.pairs;
  }

  const calls = {
    async qaReserve({ corpusId }) { split(corpusId); return { ok: true }; },
    async qaLook({ data, passages }) {
      const rows = lines(path.join(data, "train.jsonl"));
      if (chatsIn(rows).length) { // the corpus has pairs of its own: the next step reads them all, and no model writes any
        fs.writeFileSync(path.join(data, "has-pairs"), "");
        return { ok: true, fromCorpus: true };
      }
      const found = rows.filter((r) => typeof r.text === "string" && r.text.trim().length > 400).slice(0, passages);
      if (!found.length) throw new Error("no document in this corpus is long enough to ask about");
      write(path.join(data, "passages.jsonl"), found.map((r) => ({ id: r.id, licensed: !!r.licensed, text: passageOf(r.text) })));
      return { ok: true, passages: found.length };
    },
    async qaStore({ corpusId, made, whole, teacher }) {
      const own = ownPairs(chatsIn(lines(path.join(whole, "train.jsonl"))));
      return { ok: true, added: add(corpusId, [...own, ...lines(made).map((r) => ({ ...r, teacher, by: "model" }))]) };
    },
    // the training rows of a run. "only": the approved pairs are the whole of it, some held back to score on.
    // "mix": they go in beside the documents already cut (pairs the corpus holds are in those already).
    async qaRows({ corpusId, data, mode, licenceNeeded }) {
      const roles = split(corpusId);
      const folder = corpora.dirOf(corpusId);
      const reserved = new Set(readJsonFile(path.join(folder,"benchmark.json"),[]).flatMap(x=>x.prompt.toLowerCase().split(/\r?\n/).map(s=>s.trim())));
      const approved = read(corpusId).filter((r) => r.status === "approved" && (licenceNeeded || !r.licensed) &&
        !reserved.has(String(r.question || r.messages?.at(-2)?.content || "").toLowerCase().trim()));
      const train = approved.filter(r => roles[r.id] === "train");
      if (mode === "mix") {
        const more = train.filter((r) => r.by !== "corpus");
        if (more.length) fs.appendFileSync(path.join(data, "train.jsonl"), more.map((r) => `${JSON.stringify(rowOf(r))}\n`).join(""), "utf8");
        const file = path.join(data, "manifest.json");
        const manifest = readJsonFile(file);
        manifest.pairs = more.length;
        manifest.parts.train.docs += more.length;
        writeJsonFile(file, manifest);
        return { ok: true, pairs: more.length };
      }
      if (approved.length < FEWEST) throw new Error(`only ${approved.length} approved pairs can be used here: ${FEWEST} are needed`);
      const held = approved.filter(r => roles[r.id] === "held");
      if (!held.length || !train.length) throw new Error("Need distinct training and held-back sources. Approve pairs from more untrained documents.");
      write(path.join(data, "train.jsonl"), train.map(rowOf));
      write(path.join(data, "held.jsonl"), held.map(rowOf));
      // no document counts as learned from this: a later run on the documents still takes all of them
      fs.writeFileSync(path.join(data, "manifest.json"), JSON.stringify({ corpus: corpusId, keys: [], pairIds: train.map(r => r.id), heldIds: held.map(r => r.id), pairs: train.length, held: held.length }));
      return { ok: true, pairs: train.length, held: held.length };
    },
  };

  return { list, change, typed, add, make, writers, counts: (id) => counts(read(id)), calls };
}
