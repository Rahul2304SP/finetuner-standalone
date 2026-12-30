// Turns "train this corpus" into the list of steps a run will do. Every setting the trainers take is listed here with
// its default and a sentence about it; the web page builds its form from this list, so adding a setting here adds it
// to the form. Nothing is trained by this file: it only writes the plan.
//
//   fine-tune a model you have  : cut the documents -> train a LoRA (from the adapter in use, if any) -> score -> make a llama.cpp file
//   (or train every weight, or an add-on on approved question and answer pairs: see TECHNIQUES in web/methods.js)
//   train a model from scratch  : cut the documents -> build a tokenizer -> pack -> pretrain -> score
import fs from "node:fs";
import path from "node:path";
import { expandPath, readJsonFile } from "./settings.mjs";
import { searchKind } from "./models.mjs";
import { FEWEST } from "./qa.mjs";
import { modelOf, shapeText, sayParams, cardsNeeded } from "../web/size.js";
import { TECHNIQUES, isFull, fullNeedGB, fullMaxB } from "../web/methods.js";

const num = (key, label, value, help, extra = {}) => ({ key, label, type: "number", default: value, help, ...extra });
const int = (key, label, value, help, extra = {}) => num(key, label, value, help, { integer: true, ...extra });
const pick = (key, label, value, options, help, extra = {}) => ({ key, label, type: "select", default: value, options, help, ...extra });

const DATA_SETTINGS = [
  int("minQuality", "Minimum document quality", 0, "0 keeps all usable documents. Higher thresholds need a quality audit.", { group: "Dataset", min: 0, max: 100 }),
  pick("balance", "Balance the training sample", "none", [["none", "Natural mix"], ["source", "By source"], ["subject", "By subject or folder"]], "Take turns across groups up to your document limit.", { group: "Dataset" }),
  pick("dedup", "Similar documents", "keep", [["keep", "Keep"], ["drop", "Omit matches from the latest audit"]], "Review matches under Dataset quality first.", { group: "Dataset" }),
];
export const FINETUNE_SETTINGS = [
  ...DATA_SETTINGS,
  int("trials", "Automatic tuning · updates per trial", 0, "0 disables tuning. Runs three short learning rate, batch and rank trials on a training-only sample. Selects the lowest development loss.", { group: "Training intelligence", min: 0, max: 100 }),
  int("patience", "Early stop after this many checks without improvement", 0, "0 disables early stopping. Set a validation interval below or use the default of 10 updates. A best checkpoint is saved separately.", { group: "Training intelligence", min: 0, max: 100 }),
  pick("curriculum", "Curriculum", "shuffle", [["shuffle","Shuffle"],["easy","Short and simple to long and varied"]], "Order token windows by length and then vocabulary diversity each epoch.", { group: "Training intelligence" }),
  pick("quant", "Quantise after training", "off", [["off","Off"],["Q4_K_M","Q4_K_M"],["Q5_K_M","Q5_K_M"],["Q8_0","Q8_0"]], "Uses local llama.cpp tools. For dense adapters, make a separate merged model on CPU before quantisation.", { group: "Export" }),
  pick("technique", "Way of training", "lora", TECHNIQUES.map(([key, name]) => [key, name]), "LoRA adds to the model. Full fine-tuning and continued pretraining change every weight and need far more card memory. Questions and answers trains on pairs you have approved.", { group: "What to train on" }),
  int("maxDocs", "Documents in this run", 1000, "How many new documents to train on. 0 means every new one.", { group: "What to train on", min: 0 }),
  int("maxChars", "Most characters from one document", 0, "Longer documents are cut at a paragraph. 0 keeps the whole document.", { group: "What to train on", min: 0 }),
  num("replay", "Share of old documents mixed in", 0.2, "0.2 adds one already-trained document for every five new ones, so earlier learning is not forgotten.", { group: "What to train on", min: 0, max: 2 }),
  pick("which", "Which documents", "new", [["new", "Only documents the model in use has not been trained on"], ["all", "All documents, trained or not"]], "", { group: "What to train on" }),
  int("heldDocs", "Held-back documents used for the score", 200, "These are never trained on.", { group: "What to train on", min: 1 }),
  num("epochs", "Passes over the documents", 1, "1 is usual for a large top-up, 2 for a small one.", { group: "Training", min: 0.01 }),
  num("lr", "Learning rate", 0.0002, "For the LoRA and question-and-answer ways.", { group: "Training", min: 0 }),
  num("fullLr", "Learning rate for full training", 0.00001, "Full fine-tuning and continued pretraining change every weight, so they take much smaller steps.", { group: "Training", min: 0 }),
  int("rank", "LoRA rank", 16, "Size of the adapter. When carrying on from an adapter, its own rank is kept.", { group: "Training", min: 1 }),
  int("maxLen", "Window length (tokens)", 2048, "Documents are cut into windows of this length. Lower it if the card runs out of memory.", { group: "Training", min: 16 }),
  int("batch", "Batch size", 1, "Windows looked at together.", { group: "Training", min: 1 }),
  int("gradAccum", "Batches per update (accumulation)", 4, "", { group: "Training", min: 1 }),
  int("seed", "Random seed", 13, "", { group: "Training" }),
  pick("bits", "Weights while training", "16", [["16", "16-bit (needs more card memory)"], ["4", "4-bit (fits bigger models)"]], "Dense models only. A GGUF file is always 16-bit.", { group: "Training" }),
  num("alpha", "LoRA alpha", 0, "How strongly the adapter counts. 0 means twice the rank.", { group: "The adapter", min: 0 }),
  num("dropout", "LoRA dropout", 0.05, "Share of the adapter switched off at random while training, against memorising.", { group: "The adapter", min: 0, max: 0.5 }),
  pick("targets", "Layers that get an adapter", "all", [["all", "All of them"], ["attention", "Attention only"], ["mlp", "Feed-forward only"]], "Dense models only.", { group: "The adapter" }),
  pick("schedule", "Learning rate shape", "cosine", [["cosine", "Cosine: falls smoothly"], ["linear", "Linear: falls evenly"], ["constant", "Constant after the warm-up"]], "", { group: "Learning rate and optimiser" }),
  num("warmup", "Warm-up share", 0.05, "Share of the updates spent raising the learning rate from zero.", { group: "Learning rate and optimiser", min: 0, max: 0.5 }),
  num("weightDecay", "Weight decay", 0, "", { group: "Learning rate and optimiser", min: 0, max: 0.3 }),
  pick("optimizer", "Optimiser", "adamw", [["adamw", "AdamW"], ["adamw8bit", "AdamW 8-bit (less card memory)"]], "Dense 16-bit models only.", { group: "Learning rate and optimiser" }),
  int("evalSteps", "Score held-back text every N updates", 0, "Draws a second line on the loss chart while training. 0 scores only before and after.", { group: "The score", min: 0 }),
  int("saveSteps", "Save every N updates", 20, "A stopped or crashed run carries on from the last save.", { group: "Saving and the card", min: 0 }),
  int("legMinutes", "Minutes per leg when the studio lends the card", 190, "The studio lends for 4 hours at most; the run saves and carries on in the next leg.", { group: "Saving and the card", min: 5, max: 195 }),
  pick("experts", "Speed for big mixture-of-experts models", "compact", [["compact", "Fast: the frozen expert layers are held on the card in 4-bit"], ["full", "Exact: full 16-bit, about 3 times slower"]], "Only models with expert layers (Qwen 4 and Qwen 3.5/3.6 MoE). Compared with Qwen 4 on an RTX 5090, one full run of each on 200 papers: the scores matched within the measuring error, in about 1.5 hours against about 6. It takes about 2 minutes longer to load.", { group: "Saving and the card" }),
  pick("kernels", "Faster maths for Qwen 4 and Qwen 3.5", "auto", [["auto", "Use the add-on when it passes its test on the card"], ["off", "Off: the model library's own code"]], "Mixture-of-experts Qwen models only. In a short trial on an RTX 5090 a Qwen 4 training step went from 16.6 to 12.1 seconds with the same loss figures. The first run on a computer takes a few minutes longer.", { group: "Saving and the card" }),
  int("resident", "Expert layers kept on the card (mixture-of-experts)", -1, "-1 means as many as fit.", { group: "Saving and the card", min: -1 }),
  num("reserveGB", "Card memory left free (GB, mixture-of-experts)", 0, "0 uses the trainer's own figure.", { group: "Saving and the card", min: 0 }),
  int("evalExamples", "Windows used for each score", 32, "", { group: "The score", min: 4 }),
  int("evalMaxLen", "Window length for the score", 1024, "", { group: "The score", min: 16 }),
  int("evalBatch", "Batch size for the score", 4, "", { group: "The score", min: 1 }),
  num("tolerance", "How much worse a score may be and still be offered", 0, "0 means the new model must be no worse on both scores. 0.01 allows 1 percent.", { group: "The score", min: 0, max: 0.2 }),
];

export const SCRATCH_SETTINGS = [
  ...DATA_SETTINGS,
  pick("size", "Model size", "s50", [["tiny", "tiny (about 4 million parameters: a test)"], ["s50", "s50 (about 50 million)"], ["s125", "s125 (about 125 million)"], ["s350", "s350 (about 350 million)"], ["s1b", "s1b (about 1.4 billion)"], ["custom", "Any size you type"]], "", { group: "Model" }),
  { key: "params", label: "Number of parameters", type: "text", default: "7B", help: "Used with Any size: like 500M, 7B, 70B or 1T. The layers and widths are worked out from it.", group: "Model" },
  pick("kind", "Kind of model", "auto", [["auto", "Automatic: experts from 20 billion up"], ["dense", "Dense: every part works on every word"], ["moe", "Mixture of experts: each word visits a few of many small networks"]], "Any size only.", { group: "Model" }),
  pick("precision", "Numbers kept while training", "auto", [["auto", "Automatic: 16-bit from 10 billion up"], ["full", "32-bit: most exact"], ["half", "16-bit: half the memory"]], "", { group: "Model" }),
  int("hidden", "Width of the model", 0, "Any size only. 0 works it out.", { group: "Model", min: 0 }),
  int("layers", "Layers", 0, "Any size only. 0 works it out.", { group: "Model", min: 0 }),
  int("heads", "Attention heads", 0, "Any size only. 0 works it out.", { group: "Model", min: 0 }),
  int("experts", "Experts in each layer", 0, "Any size, mixture of experts only. 0 works it out.", { group: "Model", min: 0 }),
  { key: "tokenizer", label: "Tokeniser", type: "text", default: "new", help: "'new' builds one from the corpus. Or pick one from the tokeniser library, or give a folder that holds a tokeniser.", group: "Model" },
  int("vocab", "Vocabulary size of a new tokeniser", 32000, "", { group: "Model", min: 512, max: 1_000_000 }),
  int("sampleChars", "Characters the new tokeniser learns from", 300_000_000, "", { group: "Model", min: 10000 }),
  int("ctx", "Window length (tokens)", 1024, "", { group: "Model", min: 16 }),
  int("maxDocs", "Documents", 0, "0 means every usable document.", { group: "What to train on", min: 0 }),
  int("maxChars", "Most characters from one document", 0, "0 keeps the whole document.", { group: "What to train on", min: 0 }),
  int("heldDocs", "Held-back documents used for the score", 500, "Never trained on.", { group: "What to train on", min: 1 }),
  int("batch", "Batch size", 32, "Lower it if the card runs out of memory.", { group: "Training", min: 1 }),
  int("accum", "Batches per update (accumulation)", 1, "", { group: "Training", min: 1 }),
  num("lr", "Learning rate", 0.0006, "", { group: "Training", min: 0 }),
  pick("schedule", "Learning rate shape", "cosine", [["cosine", "Cosine: falls smoothly"], ["linear", "Linear: falls evenly"], ["constant", "Constant after the warm-up"]], "", { group: "Training" }),
  num("lrFloor", "Lowest learning rate (share of the top)", 0.1, "", { group: "Training", min: 0, max: 1 }),
  num("weightDecay", "Weight decay", 0.1, "", { group: "Training", min: 0, max: 0.3 }),
  int("warmup", "Warm-up updates", 1000, "Must be fewer than the number of updates.", { group: "Training", min: 0 }),
  int("maxSteps", "Stop after this many updates", 0, "0 means use the token limit, or one pass over the documents.", { group: "Training", min: 0 }),
  int("maxTokens", "Stop after this many tokens", 0, "0 means one pass over the documents.", { group: "Training", min: 0 }),
  int("seed", "Random seed", 13, "", { group: "Training" }),
  int("saveEvery", "Save every N updates", 500, "", { group: "Saving and the card", min: 1 }),
  int("evalEvery", "Score the held-back text every N updates", 250, "Drawn on the dashboard.", { group: "Saving and the card", min: 1 }),
  int("logEvery", "Write the loss every N updates", 10, "", { group: "Saving and the card", min: 1 }),
  int("workers", "Processor threads for preparing the text", 0, "0 uses up to 8.", { group: "Saving and the card", min: 0, max: 128 }),
  int("evalWindows", "Windows used for each score", 200, "", { group: "The score", min: 1 }),
  int("legMinutes", "Minutes per leg when the studio lends the card", 190, "", { group: "Saving and the card", min: 5, max: 195 }),
  num("tolerance", "How much worse a score may be and still be offered", 0, "", { group: "The score", min: 0, max: 0.2 }),
];

// the few settings the beginner view shows; everything else keeps its default there
const BASIC = new Set(["maxDocs", "epochs", "size", "params"]);
export const schema = () => ({ finetune: FINETUNE_SETTINGS.map((s) => ({ ...s, basic: BASIC.has(s.key) })), scratch: SCRATCH_SETTINGS.map((s) => ({ ...s, basic: BASIC.has(s.key) })) });

export function valuesFor(method, ...layers) {
  const list = method === "scratch" ? SCRATCH_SETTINGS : FINETUNE_SETTINGS;
  const out = {};
  for (const s of list) {
    let v = s.default;
    for (const layer of layers) if (layer && layer[s.key] !== undefined && layer[s.key] !== "") v = layer[s.key];
    if (s.type === "number") {
      v = Number(v);
      if (!Number.isFinite(v) || (s.integer && !Number.isInteger(v)) || (s.min != null && v < s.min) || (s.max != null && v > s.max)) {
        throw new Error(`"${s.label}" must be ${s.integer ? "a whole number" : "a number"}${s.min != null ? ` of at least ${s.min}` : ""}${s.max != null ? ` and at most ${s.max}` : ""}`);
      }
    } else if (s.type === "select") {
      v = String(v);
      if (!s.options.some(([o]) => o === v)) throw new Error(`"${s.label}" must be one of: ${s.options.map(([o]) => o).join(", ")}`);
    } else v = String(v).trim();
    out[s.key] = v;
  }
  return out;
}

// how many parameters a model folder holds, in billions, from the headers of its weight files (never the weights)
export function paramsOf(folder) {
  let total = 0;
  for (const name of fs.readdirSync(folder)) {
    if (!name.toLowerCase().endsWith(".safetensors")) continue;
    const fd = fs.openSync(path.join(folder, name), "r");
    try {
      const size = Buffer.alloc(8);
      fs.readSync(fd, size, 0, 8, 0);
      const length = Number(size.readBigUInt64LE());
      if (!(length > 1 && length < 100e6)) throw new Error(`${name} is not a weight file this program can read`);
      const header = Buffer.alloc(length);
      fs.readSync(fd, header, 0, length, 8);
      for (const [key, t] of Object.entries(JSON.parse(header.toString("utf8")))) if (key !== "__metadata__") total += t.shape.reduce((n, d) => n * d, 1);
    } finally { fs.closeSync(fd); }
  }
  return total / 1e9;
}

// "moe" (experts are rotated through the card) or "dense"
export function familyOf(base) {
  if (/\.gguf$/i.test(base)) return { family: "dense", modelType: "gguf" };
  const cfg = readJsonFile(path.join(base, "config.json"));
  if (!cfg) throw new Error(`no config.json in ${base}: a base model is a folder with config.json and safetensors weights`);
  const text = cfg.text_config || cfg;
  const moe = /moe/i.test(String(cfg.model_type || "")) || /moe/i.test(String(text.model_type || "")) || Number(text.num_experts || text.num_local_experts || text.n_routed_experts) > 0;
  const type = String(cfg.model_type || text.model_type || "?");
  // the trainer that rotates experts through the card is written for Qwen 4 and Qwen 3.5 / 3.6; other mixture-of-experts models load whole
  return { family: moe && /qwen4|qwen3_5_moe/i.test(type) ? "moe" : "dense", modelType: type, moe };
}

// rough, and said as rough: how many updates a fine-tune will take
export function estimateFinetune(status, p, secondsPerUpdate) {
  if (!status || (!status.waiting && p.which === "new")) return null; // not counted yet, or nothing left to count
  const pool = p.which === "new" ? status.waiting : status.usable - status.heldBack;
  const docs = p.maxDocs ? Math.min(p.maxDocs, pool) : pool;
  if (!docs) return null;
  const each = (p.which === "new" ? status.waitingChars / Math.max(1, status.waiting) : status.usableChars / Math.max(1, status.usable));
  const chars = (p.maxChars ? Math.min(each, p.maxChars) : each) * docs * (1 + p.replay);
  const windows = Math.max(docs, Math.ceil(chars / 4 / p.maxLen));
  const updates = Math.ceil((windows * p.epochs) / (p.batch * p.gradAccum));
  return { documents: docs, characters: Math.round(chars), updates, hours: secondsPerUpdate ? Math.round((updates * secondsPerUpdate) / 360) / 10 : null };
}

export function createPlans({ settings, corpora, inuse, qa }) {
  const P = (...x) => path.join(settings.root, ...x);
  const need = (ok, what) => { if (!ok) throw new Error(what); };
  const py = () => settings.python.train || "python";

  function cutStep(corpus, run, p, extra) {
    return { name: "cut", label: "Writing the training and held-back text", needsResult: true,
      argv: corpora.toolArgs(corpus.id, "cut", ["--out", path.join(run, "data"), "--max-docs", String(p.maxDocs), "--max-chars", String(p.maxChars), "--held-docs", String(p.heldDocs), "--seed", String(p.seed), "--quality", String(p.minQuality), "--balance", p.balance, ...(p.dedup === "drop" ? ["--dedup"] : []), ...extra]) };
  }

  function finetune(corpus, p) {
    const base = expandPath(corpus.baseModel, settings.root);
    need(base && fs.existsSync(base), `choose a base model: ${corpus.baseModel ? `${corpus.baseModel} is not on this PC` : "none is set for this corpus"}`);
    const technique = p.technique || "lora", full = isFull(technique), answers = technique === "sft";
    // what is in use: an add-on, a fully trained copy of the base, or both (an add-on on top of a trained copy)
    const current = inuse.current(corpus.id);
    let from = null, fullFrom = null;
    if (current?.method === "finetune" && (current.adapter || current.full)) {
      need(path.resolve(current.base) === path.resolve(base), `the model in use was trained on ${path.basename(current.base)}, not on ${path.basename(base)}. Choose that base model, or start a new corpus.`);
      if (current.full) {
        need(fs.existsSync(path.join(current.full, "config.json")), `the trained model in use is not where it was: ${current.full}`);
        fullFrom = current.full;
      }
      if (current.adapter) {
        need(fs.existsSync(path.join(current.adapter, "adapter_config.json")), `the adapter in use is not where it was: ${current.adapter}`);
        from = current.adapter;
      }
    }
    const weights = fullFrom || base; // what this run starts from
    const gguf = /\.gguf$/i.test(weights);
    need(!(gguf && p.bits === "4"), "a GGUF file cannot be trained in 4-bit: choose 16-bit, or use the model's original folder");
    need(!(gguf && full), "full training needs the model's original folder, not a GGUF file");
    const { family, modelType } = familyOf(weights);
    const moe = family === "moe";
    need(!(moe && full), "full training is not set up for the big expert models (Qwen 4, Qwen 3.5 and 3.6 MoE): choose the LoRA add-on or questions and answers");
    if (answers) {
      need(!gguf, "questions and answers needs the model's original folder, not a GGUF file");
      // Qwen 4 keeps its chat format as code in the model folder, which its trainer loads; it has no template file
      const template = (moe && /qwen4/i.test(modelType) && fs.existsSync(path.join(weights, "encoding_qwen4.py")))
        || fs.existsSync(path.join(weights, "chat_template.jinja")) || fs.existsSync(path.join(weights, "chat_template.json")) || !!readJsonFile(path.join(weights, "tokenizer_config.json"))?.chat_template;
      need(template, "this model has no chat template, so it cannot be taught to answer: choose a chat model");
      const ready = qa.counts(corpus.id);
      need(ready.approved >= FEWEST, `questions and answers trains only on pairs you have approved: ${ready.approved} approved, ${ready.pending} waiting for you, ${FEWEST} needed`);
    }
    const paramsB = full ? paramsOf(weights) : null;
    const python = moe ? settings.python.qwen4 || py() : py();
    const conv = moe ? settings.llamaCppQwen4 : settings.llamaCpp;
    const steps = (run) => {
      const data = path.join(run, "data"), out = path.join(run, "model");
      const script = moe ? P("trainers", "qwen4", "train_moe.py") : P("trainers", "dense", "train_llm.py");
      const argv = [python, script, "--base", weights, "--train", path.join(data, "train.jsonl"), "--out", out,
        "--epochs", p.epochs, "--lr", full ? p.fullLr : p.lr, "--rank", p.rank, "--max-len", p.maxLen, "--batch", p.batch, "--grad-accum", p.gradAccum, "--seed", p.seed, "--save-steps", p.saveSteps,
        "--eval", `held=${path.join(data, "held.jsonl")}`, "--eval", `ordinary=${P("corpus", "ordinary.jsonl")}`, "--eval-examples", p.evalExamples, "--eval-max-len", p.evalMaxLen, "--eval-batch", p.evalBatch,
        "--alpha", p.alpha, "--dropout", p.dropout, "--warmup", p.warmup, "--schedule", p.schedule, "--weight-decay", p.weightDecay, "--eval-steps", p.evalSteps].map(String);
      if (from) argv.push("--init-adapter", from);
      if (p.trials) argv.push("--trials", String(p.trials));
      if (p.patience) argv.push("--patience", String(p.patience));
      if (p.curriculum === "easy") argv.push("--curriculum");
      if (moe) { argv.push("--experts", p.experts, "--kernels", p.kernels); if (p.resident >= 0) argv.push("--resident", String(p.resident)); if (p.reserveGB > 0) argv.push("--reserve-gb", String(p.reserveGB)); }
      else argv.push("--bits", full ? "16" : p.bits, "--targets", p.targets, "--optimizer", p.optimizer, ...(full ? ["--full"] : []));
      // the pairs you approved: the whole of it for "questions and answers", beside the documents for full fine-tuning
      const rows = (mode) => ({ name: "pairs", label: mode === "only" ? "Laying out your approved questions and answers" : "Adding your approved questions and answers", call: "qaRows", args: { corpusId: corpus.id, data, mode, licenceNeeded: true } });
      const list = [
        ...(answers ? [rows("only")] : [cutStep(corpus, run, p, ["--which", p.which, "--replay", String(p.replay)]), ...(technique === "fft" ? [rows("mix")] : [])]),
        { name: "train", label: full ? "Training every weight" : from || fullFrom ? "Training on top of the model in use" : "Training", gpu: true, needsResult: true, argv,
          needMiB: full ? Math.min(30000, Math.ceil((fullNeedGB(paramsB, p.optimizer) * 1e9) / 1048576)) : moe ? 30000 : 24000, legMinutes: p.legMinutes,
          stopFile: path.join(out, "STOP"), resumeIf: { dir: path.join(out, "checkpoints"), pattern: "^checkpoint-\\d+$", flag: "--resume" } },
      ];
      const made = full ? path.join(out, "full") : path.join(out, "adapter"), packed = path.join(out, full ? "model.gguf" : "adapter.gguf");
      if (conv.convertDir) list.push(full
        ? { name: "gguf", label: "Making the llama.cpp model file", allowFail: true, argv: [python, path.join(conv.convertDir, "convert_hf_to_gguf.py"), made, "--outfile", packed, "--outtype", "auto"] }
        : { name: "gguf", label: "Making the llama.cpp adapter file", allowFail: true, argv: [python, path.join(conv.convertDir, "convert_lora_to_gguf.py"), "--base", gguf ? path.join(out, "base-config") : weights, "--outfile", packed, made] });
      const deliver = [made, packed];
      if (p.quant !== "off") {
        need(!moe && !gguf, "Automatic quantisation needs a dense model folder.");
        need(conv.convertDir && conv.quantize, "Set the llama.cpp conversion folder and quantiser on This PC first.");
        const merged = path.join(out, "merged-for-export");
        const ggufInput = full ? packed : path.join(out, "merged.gguf");
        const result = path.join(out, "model-" + p.quant + ".gguf");
        if (!full) list.push(
          { name: "merge", label: "Merging the adapter into a separate CPU copy", argv: [python, P("trainers","dense","merge.py"),weights,made,merged] },
          { name: "convert", label: "Converting merged weights", argv: [python, path.join(conv.convertDir,"convert_hf_to_gguf.py"), merged,"--outfile",ggufInput,"--outtype","f16"] });
        else list.find(s => s.name === "gguf").allowFail = false;
        list.push({ name: "quantise", label: "Quantising to " + p.quant, argv: [conv.quantize,ggufInput,result,p.quant] });
        deliver.push(result);
      }
      if (p.saveTo) list.push({ name: "save", label: "Saving a copy where you chose", call: "save", allowFail: true, args: { from: deliver, to: p.saveTo, name: p.saveName } });
      return list;
    };
    return { family, modelType, base, weights, from, fullFrom, technique, paramsB, experts: moe ? p.experts : null, steps };
  }

  // an embedding model or a re-ranker does not write, so it has its own trainer; its result is a model folder of its own
  function search(corpus, p, base, kind) {
    const steps = (run) => {
      const data = path.join(run, "data"), out = path.join(run, "model");
      const stamp = path.basename(run).replace(/[^a-z0-9-]/gi, "");
      const merged = path.join(settings.dataDir, "taught", `${path.basename(base).replace(/-taught-.*$/, "")}-taught-${corpus.id}-${stamp}`);
      const argv = [py(), P("trainers", "dense", "train_search.py"), "--kind", kind, "--base", base, "--train", path.join(data, "train.jsonl"), "--out", out, "--merged", merged,
        "--epochs", p.epochs, "--lr", p.lr, "--rank", p.rank, "--alpha", p.alpha, "--dropout", p.dropout, "--warmup", p.warmup, "--weight-decay", p.weightDecay, "--seed", p.seed, "--save-steps", p.saveSteps,
        "--max-len", Math.min(p.maxLen, 512), "--batch", Math.max(p.batch, 16), "--eval", `held=${path.join(data, "held.jsonl")}`, "--eval", `ordinary=${P("corpus", "ordinary.jsonl")}`].map(String);
      const list = [
        cutStep(corpus, run, p, ["--which", p.which, "--replay", String(p.replay)]),
        { name: "train", label: kind === "embed" ? "Teaching it to find the right passage" : "Teaching it to rank the right passage first", gpu: true, needsResult: true, argv, needMiB: 8000, legMinutes: p.legMinutes,
          stopFile: path.join(out, "STOP"), resumeIf: { dir: path.join(out, "checkpoints"), pattern: "^checkpoint-\\d+$", flag: "--resume" } },
        { name: "add", label: "Adding the taught model to your models", call: "addModel", args: { path: merged } },
      ];
      if (p.saveTo) list.push({ name: "save", label: "Saving a copy where you chose", call: "save", allowFail: true, args: { from: [merged], to: p.saveTo, name: p.saveName } });
      return list;
    };
    return { family: "search", base, from: null, steps };
  }

  // Training across several machines: everything is made ready here, and one script is run on each of them
  function launchScript(p, model, train) {
    const run = train.slice(2).map((a) => /^[\w.,:/-]+$/.test(a) ? a : `"${a}"`).join(" ");
    const big = cardsNeeded(model, { cardGB: 80, vocab: p.vocab, ctx: p.ctx, batch: p.batch, precision: p.precision }).cards;
    return [
      "#!/bin/sh",
      `# Trains a new ${sayParams(model.params)} parameter model across several machines (${Number.isFinite(big) ? `about ${big} cards of 80 GB in all` : "far more cards than are sold"}).`,
      "# Copy the Finetuner folder to every machine and put this run's folder on storage they all share. Then, on each:",
      "#   HEAD=<address of the first machine> NODES=<machines> NODE=<0 to NODES-1> GPUS=<cards in each> PROGRAM=<Finetuner folder> sh launch.sh",
      'cd "$(dirname "$0")" || exit 1',
      'RESUME=""; ls model/ckpt-*/state.json >/dev/null 2>&1 && RESUME="--resume"',
      `exec torchrun --nnodes="$NODES" --node-rank="$NODE" --nproc-per-node="\${GPUS:-8}" --master-addr="$HEAD" --master-port=29500 "$PROGRAM/trainers/scratch/train.py" ${run} $RESUME "$@"`,
      "",
    ].join("\n");
  }

  function scratch(corpus, p, cluster = false) {
    const model = modelOf(p);
    const current = inuse.current(corpus.id);
    const reuse = p.tokenizer && p.tokenizer !== "new" ? (p.tokenizer.startsWith("lib:") ? P("tokenizers", path.basename(p.tokenizer.slice(4))) : expandPath(p.tokenizer, settings.root)) : null;
    if (reuse) need(fs.existsSync(path.join(reuse, "tokenizer.model")) || fs.existsSync(path.join(reuse, "tokenizer.json")), `no tokenizer in ${reuse}`);
    const old = current?.method === "scratch" && current.checkpoint && fs.existsSync(current.checkpoint) ? current.checkpoint : null;
    const t = (name) => P("trainers", "scratch", name);
    const steps = (run) => {
      const data = path.join(run, "data"), tok = reuse || path.join(run, "tok"), packed = path.join(run, "packed"), out = path.join(run, "model");
      const held = path.join(data, "held.txt"), ordinary = path.join(run, "ordinary.txt");
      const size = p.size === "custom" ? ["--size", "custom", "--shape", shapeText(model.shape)] : ["--size", p.size];
      const train = [py(), t("train.py"), "--packed", packed, "--tok", tok, "--out", out, ...size, "--precision", p.precision, "--ctx", p.ctx, "--batch", p.batch, "--accum", p.accum, "--lr", p.lr, "--warmup", p.warmup,
        "--save-every", p.saveEvery, "--eval-every", p.evalEvery, "--log-every", p.logEvery, "--eval-windows", p.evalWindows, "--seed", p.seed,
        "--schedule", p.schedule, "--lr-floor", p.lrFloor, "--weight-decay", p.weightDecay].map(String);
      if (p.maxSteps) train.push("--max-steps", String(p.maxSteps)); else if (p.maxTokens) train.push("--max-tokens", String(p.maxTokens));
      const list = [cutStep(corpus, run, p, ["--which", "all", "--format", "trainlab"])];
      if (!reuse) list.push({ name: "tokenizer", label: "Building the tokeniser", needsResult: true, argv: [py(), t("tok.py"), "--data", data, "--out", tok, "--vocab", String(p.vocab), "--sample-chars", String(p.sampleChars), "--seed", String(p.seed), ...(p.workers ? ["--threads", String(p.workers)] : [])] });
      list.push({ name: "pack", label: "Turning the text into tokens", needsResult: true, argv: [py(), t("pack.py"), "--data", data, "--tok", tok, "--out", packed, ...(p.workers ? ["--workers", String(p.workers)] : [])] });
      if (cluster) { // the paths the script uses are those inside the run's folder
        const inside = new Map([[packed, "packed"], [out, "model"], [path.join(run, "tok"), "tok"]]);
        list.push({ name: "launch", label: "Writing the script that starts it on your cluster", write: [{ path: path.join(run, "launch.sh"), text: launchScript(p, model, train.map((a) => inside.get(a) || a)) }] });
        return list;
      }
      list.push({ name: "train", label: "Pretraining", gpu: true, needsResult: true, argv: train, needMiB: 30000, legMinutes: p.legMinutes, stopFile: path.join(out, "STOP"), resumeIf: { dir: out, pattern: "^ckpt-\\d+$", flag: "--resume" } });
      list.push({ name: "texts", label: "Preparing the ordinary text for the score", write: [{ path: ordinary, from: P("corpus", "ordinary.jsonl") }] });
      // the new model, and the one in use, read the same two texts
      const score = (who, ckpt, what, file) => ({ name: `score-${who}-${what}`, label: `Scoring the ${who === "new" ? "new model" : "model in use"} on ${what === "held" ? "held-back documents" : "ordinary text"}`, gpu: true, needMiB: 8000, needsResult: true,
        argv: [py(), t("evalppl.py"), "--ckpt", ckpt, "--text", file, "--windows", String(p.evalWindows)], score: { who, what } });
      list.push(score("new", "{train.checkpoint}", "held", held), score("new", "{train.checkpoint}", "ordinary", ordinary));
      if (old) list.push(score("old", old, "held", held), score("old", old, "ordinary", ordinary));
      if (p.saveTo) list.push({ name: "save", label: "Saving a copy where you chose", call: "save", allowFail: true, args: { from: ["{train.checkpoint}"], to: p.saveTo, name: p.saveName } });
      return list;
    };
    return { family: "scratch", from: old, reuse, params: model.params, steps };
  }

  function make(corpusId, input = {}) {
    const corpus = corpora.need(corpusId);
    // the ways of teaching a model you have can be asked for by name too: method "lora" is "finetune" with technique "lora"
    const named = TECHNIQUES.some(([key]) => key === input.method) ? input.method : "";
    const method = named ? "finetune" : input.method || corpus.method || "finetune";
    need(corpus.kind !== "media", "this corpus holds pictures, video or sound: train it with a picture, video or sound model");
    const params = valuesFor(method, corpus.training?.[method], named ? { ...input.settings, technique: named } : input.settings);
    const saveTo = String(input.saveTo ?? corpus.saveTo ?? "").trim().replace(/^"|"$/g, "");
    if (saveTo) { need(path.isAbsolute(saveTo) && !/(^|[\\/])_dedupe([\\/]|$)/i.test(saveTo), "choose a full folder path to save into"); params.saveTo = path.normalize(saveTo); params.saveName = `${corpus.id}-${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}`; }
    if (input.baseModel) corpus.baseModel = String(input.baseModel);
    const base = expandPath(corpus.baseModel, settings.root);
    const kind = method !== "scratch" && base && fs.existsSync(path.join(base, "config.json")) ? searchKind(path.basename(base), String(readJsonFile(path.join(base, "config.json"))?.architectures?.[0] || "")) : "";
    const cluster = method === "scratch" && input.cluster === true;
    need(!kind || !(params.trials || params.patience || params.curriculum === "easy" || params.quant !== "off"), "Tuning, early stopping, curriculum and GGUF export require a language model.");
    need(!kind || (params.technique || "lora") === "lora", "a search model is taught one way only: leave the way of training on LoRA");
    const built = kind ? search(corpus, params, base, kind) : method === "scratch" ? scratch(corpus, params, cluster) : finetune(corpus, params);
    const size = method === "scratch" ? (params.size === "custom" ? sayParams(built.params) : params.size) : "";
    return {
      type: kind ? "search" : cluster ? "cluster" : method, lane: "train", corpus: corpus.id, params,
      title: cluster ? `Ready for a cluster (${size}): ${corpus.name}` : method === "scratch" ? `From scratch (${size}): ${corpus.name}`
        : `${kind ? "Teach search model" : { fft: "Full fine-tune", dapt: "Continued pretraining of", sft: "Teach answers to" }[built.technique] || "Fine-tune"} ${path.basename(built.base)}: ${corpus.name}`,
      info: { method, base: built.base || null, family: built.family, experts: built.experts || null, from: built.from || null, fullFrom: built.fullFrom || null, weights: built.weights || null,
        technique: built.technique || null, paramsB: built.paramsB || null, tokenizer: built.reuse || null, parameters: built.params || null },
      steps: built.steps,
    };
  }

  // a model of one's own size that the card or cards here cannot hold is said so before any work is done
  function fitsHere(plan, card) {
    if (plan.type === "finetune" && isFull(plan.params.technique) && card?.totalMiB) {
      const gb = (card.totalMiB * 1048576) / 1e9, named = Math.round(card.totalMiB / 1024), size = plan.info.paramsB, most = fullMaxB(gb, plan.params.optimizer), eight = fullMaxB(gb, "adamw8bit");
      if (size > most) throw new Error(`${path.basename(plan.info.weights)} has ${size.toFixed(1)} billion parameters. Training every weight of it needs about ${Math.round(fullNeedGB(size, plan.params.optimizer))} GB of card memory and this card has ${named} GB. ` +
        `The largest this card can train in full is about ${most} billion parameters${eight > most ? ` (${eight} billion with the 8-bit optimiser)` : ""}. Choose the LoRA add-on, a smaller model, or a rented card.`);
    }
    if (plan.type !== "scratch" || plan.params.size !== "custom" || !card?.totalMiB) return;
    const p = plan.params, model = modelOf(p);
    const need = cardsNeeded(model, { cardGB: (card.totalMiB * 1048576) / 1e9, vocab: p.vocab, ctx: p.ctx, batch: p.batch, precision: p.precision }).cards;
    if (need > (card.cards || 1)) throw new Error(`a ${sayParams(model.params)} model needs ${Number.isFinite(need) ? `about ${need} cards of this size` : "far bigger cards than this"}. Rent a machine under Review, or prepare it for a cluster.`);
  }

  return { make, schema, fitsHere };
}
