// "In use": which trained model each corpus carries on from. The pointer only moves when
//   1. the run finished,
//   2. the new model scores no worse than the one it started from, on held-back documents AND on ordinary text
//      (within the corpus's tolerance, 0 unless the owner changed it), and
//   3. the owner presses "Use this one".
// data/corpora/<id>/inuse.json keeps every earlier choice, so going back is one press. trained.jsonl (the documents
// the model in use has learned) is rebuilt from that history, so the next run only takes what is new.
import { validateEntry } from "./validation.mjs";
import fs from "node:fs";
import path from "node:path";
import { readJsonFile, writeJsonFile, expandPath } from "./settings.mjs";

// -> { held: {before, after}, ordinary: {before, after}, unit }
export function scoresOf(run, dir) {
  if (run.type === "scratch") {
    const remote = run.steps.find((s) => s.remote)?.results || {};
    const get = (who, what) => (remote[`score-${who}-${what}`] || run.steps.find((s) => s.score?.who === who && s.score?.what === what)?.result)?.bits_per_char ?? null;
    return { unit: "bits per character", held: { before: get("old", "held"), after: get("new", "held") }, ordinary: { before: get("old", "ordinary"), after: get("new", "ordinary") } };
  }
  const before = readJsonFile(path.join(dir, "model", "eval-before.json"), {}), after = readJsonFile(path.join(dir, "model", "eval-after.json"), {});
  return { unit: "loss per token", held: { before: before.held?.loss ?? null, after: after.held?.loss ?? null }, ordinary: { before: before.ordinary?.loss ?? null, after: after.ordinary?.loss ?? null } };
}

export function judge(scores, tolerance = 0, { firstModel = false } = {}) {
  const reasons = [];
  for (const [key, name] of [["held", "held-back documents"], ["ordinary", "ordinary text"]]) {
    const { before, after } = scores[key];
    if (!Number.isFinite(after) || after < 0) reasons.push(`there is no score for ${name}`);
    else if (!Number.isFinite(before) || before < 0) { if (!firstModel || before != null) reasons.push(`the model in use has no score for ${name}`); }
    else if (after > before * (1 + tolerance) + 1e-9) reasons.push(`it is worse on ${name} (${after.toFixed(4)} against ${before.toFixed(4)}; lower is better)`);
  }
  return { ok: !reasons.length, reasons };
}

export function createInUse({ settings, corpora, runs }) {
  const fileOf = (corpusId) => path.join(corpora.dirOf(corpusId), "inuse.json");
  const read = (corpusId) => readJsonFile(fileOf(corpusId), { current: null, history: [] });
  const current = (corpusId) => read(corpusId).current;

  // the documents learned by the model in use = those of its own run, plus those of the runs it was built on
  function writeTrained(corpusId, state) {
    const keys = new Set();
    let entry = state.current;
    const seen = new Set();
    while (entry && !seen.has(entry.id)) {
      seen.add(entry.id);
      if (entry.manifest) for (const k of readJsonFile(entry.manifest, {}).keys || []) keys.add(k);
      if (entry.trainedKeys) for (const k of readJsonFile(entry.trainedKeys, [])) keys.add(k);
      entry = entry.parent ? state.history.find((h) => h.id === entry.parent) : null;
    }
    fs.writeFileSync(path.join(corpora.dirOf(corpusId), "trained.jsonl"), [...keys].map((k) => JSON.stringify({ key: k }) + "\n").join(""), "utf8");
    corpora.forget(corpusId);
    return keys.size;
  }

  function move(corpusId, entry, state) {
    validateEntry(entry);
    state.current = entry;
    if (entry && !state.history.some((h) => h.id === entry.id)) state.history.push(entry);
    writeJsonFile(fileOf(corpusId), state);
    return writeTrained(corpusId, state);
  }

  // what the dashboard shows under a finished run
  function verdict(run) {
    if (!["finetune", "scratch"].includes(run.type) || run.status !== "done") return null;
    const state = read(run.corpus), scores = scoresOf(run, runs.dirOf(run.id));
    const inUse = state.current;
    const firstModel = run.type === "scratch" && !inUse;
    const v = judge(scores, Number(run.params.tolerance) || 0, { firstModel });
    if (inUse?.runId === run.id) return { scores, ok: false, inUse: true, reasons: [] };
    const startedFrom = run.type === "scratch" ? (inUse?.checkpoint || null) : (inUse?.adapter || inUse?.full || null);
    const builtOn = run.info.from || run.info.fullFrom || null;
    if ((startedFrom || null) !== builtOn && inUse) v.reasons.push("another model was put into use after this run started, so its scores were not compared with that one");
    try {
      const dir = runs.dirOf(run.id);
      const checkpoint = run.steps.find(s => s.name === (run.info.remote ? "check" : "train"))?.result?.checkpoint;
      const manifest = path.join(dir, "data", "manifest.json");
      validateEntry(run.type === "scratch" ? { checkpoint, manifest } :
        ["fft","dapt"].includes(run.params.technique) ? { full: path.join(dir,"model","full"), manifest } :
        { adapter: path.join(dir,"model","adapter"), full: run.info.fullFrom, manifest });
    } catch (e) { v.reasons.push(e.message); }
    return { scores, inUse: false, ok: !v.reasons.length, reasons: v.reasons };
  }

  function use(runId) {
    const run = runs.load(runId);
    if (!run) throw new Error("no such run");
    const v = verdict(run);
    if (!v) throw new Error("only a finished training run can be put into use");
    if (v.inUse) throw new Error("this one is already in use");
    if (!v.ok) throw new Error(`not put into use: ${v.reasons.join("; ")}`);
    const state = read(run.corpus);
    const dir = runs.dirOf(run.id);
    const checkpoint = run.steps.find((s) => s.name === (run.info.remote ? "check" : "train"))?.result?.checkpoint;
    if (run.type === "scratch" && !checkpoint) throw new Error("the finished model could not be found");
    // full training gives a whole model that stands in for the base; an add-on sits beside the base, or beside that model
    const full = run.type === "finetune" && (run.params.technique === "fft" || run.params.technique === "dapt");
    const whole = full ? path.join(dir, "model", "full") : run.info.fullFrom || null;
    if (full && !fs.existsSync(path.join(whole, "config.json"))) throw new Error("the finished model could not be found");
    const packed = path.join(dir, "model", full ? "model.gguf" : "adapter.gguf");
    const entry = run.type === "scratch"
      ? { id: run.id, runId: run.id, method: "scratch", checkpoint, tokenizer: run.info.tokenizer || (fs.existsSync(path.join(dir, "tok", "tokenizer.model")) ? path.join(dir, "tok") : checkpoint), manifest: path.join(dir, "data", "manifest.json"), parent: null, scores: v.scores, at: new Date().toISOString() }
      : { id: run.id, runId: run.id, method: "finetune", technique: run.params.technique || "lora", base: run.info.base, full: whole, adapter: full ? null : path.join(dir, "model", "adapter"), gguf: fs.existsSync(packed) ? packed : null,
        manifest: path.join(dir, "data", "manifest.json"), parent: run.info.from || run.info.fullFrom ? state.current?.id || null : null, scores: v.scores, at: new Date().toISOString() };
    const trained = move(run.corpus, entry, state);
    return { ...entry, trained };
  }

  // an adapter trained before this program existed (or elsewhere), put into use by the owner
  function adopt(corpusId, { adapter, base, trainedList = "" }) {
    corpora.need(corpusId);
    const a = expandPath(adapter, settings.root), b = expandPath(base, settings.root);
    if (!fs.existsSync(path.join(a, "adapter_config.json"))) throw new Error("that folder is not an adapter: it has no adapter_config.json");
    if (!b || !fs.existsSync(path.join(b, "config.json"))) throw new Error("give the base model folder the adapter was trained on");
    let trainedKeys = null;
    if (trainedList) {
      const raw = readJsonFile(expandPath(trainedList, settings.root));
      const keys = Array.isArray(raw) ? raw.map((x) => (typeof x === "string" ? x : x?.id)) : raw?.keys || (raw?.papers || []).map((x) => x.id);
      if (!keys?.length) throw new Error("that list names no documents (expected a manifest with papers[].id, or a list of ids)");
      trainedKeys = path.join(corpora.dirOf(corpusId), `adopted-${Date.now()}.json`);
      writeJsonFile(trainedKeys, keys.filter(Boolean));
    }
    const state = read(corpusId);
    const entry = { id: `adopted-${Date.now().toString(36)}`, runId: null, method: "finetune", base: b, adapter: a, parent: null, trainedKeys, scores: null, at: new Date().toISOString() };
    const trained = move(corpusId, entry, state);
    return { ...entry, trained };
  }

  // back to an earlier choice (or to none)
  function revert(corpusId, id) {
    const state = read(corpusId);
    const entry = id ? state.history.find((h) => h.id === id) : null;
    if (id && !entry) throw new Error("that choice is not in the history");
    const trained = move(corpusId, entry, state);
    return { current: entry, trained };
  }

  return { read, current, verdict, use, adopt, revert };
}
