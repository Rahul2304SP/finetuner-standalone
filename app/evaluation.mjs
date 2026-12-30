// Evaluation prompts never enter the training folder or a rental bundle.
import path from "node:path";
import { readJsonFile, writeJsonFile } from "./settings.mjs";
import { scoresOf } from "./inuse.mjs";

export function evaluation({ runs, corpora, settings }) {
  const file = id => path.join(corpora.dirOf(id), "benchmark.json");
  function cases(id) { return readJsonFile(file(id), []); }
  function compare(id, body) {
    const source = runs.load(id);
    if (source.status !== "done" || source.type !== "finetune" || source.info.family !== "dense")
      throw Error("Choose a completed dense fine-tune.");
    const saved = cases(source.corpus);
    let selected = saved;
    const prompt = String(body.prompt || "").trim();
    if (prompt) {
      const terms = x => String(x || "").split(",").map(s => s.trim()).filter(Boolean);
      const item = { prompt, required: terms(body.required), forbidden: terms(body.forbidden) };
      selected = [item];
      if (body.save === true && !saved.some(s => s.prompt === prompt)) writeJsonFile(file(source.corpus), [...saved, item]);
    }
    if (!selected.length) throw Error("Add a test question first.");
    const before = { base: source.info.weights || source.info.base, bits: Number(source.params.bits) || 16, adapter: source.info.from };
    const full = ["fft","dapt"].includes(source.params.technique);
    if (full) before.bits = 16;
    const model = path.join(runs.dirOf(id), "model");
    const after = full ? { base: path.join(model,"full"), bits: 16 } : { ...before, adapter: path.join(model,"adapter") };
    return runs.create({ type: "compare", lane: "train", corpus: source.corpus, title: "Answer comparison · " + source.title,
      info: { source: id }, steps: dir => {
        const plan = path.join(dir, "benchmark.json");
        writeJsonFile(plan, { cases: selected, before, after });
        return [{ name:"compare", label:"Answering the same questions before and after training", gpu:true,
          needsResult:true, argv:[settings.python.train || "python", path.join(settings.root,"trainers","dense","compare.py"), plan] }];
      } });
  }
  function report(run) {
    const dir = runs.dirOf(run.id);
    if (run.type === "compare") return readJsonFile(path.join(dir, "report.json"));
    if (!["finetune","scratch"].includes(run.type) || run.status !== "done") return null;
    const scores = scoresOf(run, dir);
    const worsened = Object.keys(scores).filter(k => k !== "unit" && scores[k].before != null && scores[k].after > scores[k].before);
    const lineage = [];
    let cursor = run;
    const seen = new Set();
    while (cursor && !seen.has(cursor.id)) {
      seen.add(cursor.id);
      const snap = cursor.steps.find(s => s.name === "snapshot")?.result;
      lineage.push({ id: cursor.id, technique: cursor.info.technique || cursor.type, base: cursor.info.base, ...snap });
      const parent = cursor.type === "finetune" && (cursor.info.from || cursor.info.fullFrom);
      cursor = parent && runs.list().find(r => parent.startsWith(runs.dirOf(r.id) + path.sep));
    }
    const advice = [];
    if (worsened.includes("ordinary")) advice.push("Possible forgetting. Lower the learning rate or increase replay of earlier documents.");
    if (worsened.includes("held")) advice.push("Held-back loss increased. Try fewer epochs and review near duplicates.");
    if (!advice.length) advice.push("Check domain answers before putting the model into use.");
    return { scores, lineage, advice, trials: readJsonFile(path.join(dir,"model","trials.json")), selection: readJsonFile(path.join(dir,"model","selection.json")) };
  }
  return { compare, report, cases };
}
