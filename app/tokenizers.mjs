// The tokenizer library: tokenizers/<id>/ holds a tokenizer's files and info.json. It travels with the program.
// Entries come from the models on this PC (copied), from inside a GGUF file (unpacked), or are downloaded from Hugging
// Face. Only data files are ever taken: no .py file is copied or downloaded, so nothing from a model can run here.
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { readJsonFile, writeJsonFile } from "./settings.mjs";

export const TOKENIZER_FILES = ["tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "chat_template.jinja", "spiece.model", "tekken.json"];
const MAIN = ["tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt", "spiece.model", "tekken.json"];
const UA = "tokenizer-library/1.0";

// id, what it is, where it comes from, about how many MB. Public repositories that need no account.
export const CATALOGUE = [
  ["qwen3", "Qwen 3", "Qwen/Qwen3-8B", 17], ["qwen2-5", "Qwen 2.5", "Qwen/Qwen2.5-7B-Instruct", 10], ["qwen3-5", "Qwen 3.5", "Qwen/Qwen3.5-9B", 20],
  ["llama-3", "Llama 3 / 3.1", "unsloth/Meta-Llama-3.1-8B-Instruct", 17], ["llama-3-2", "Llama 3.2", "unsloth/Llama-3.2-3B-Instruct", 17], ["llama-2", "Llama 2", "unsloth/llama-2-7b", 3],
  ["gemma-2", "Gemma 2", "unsloth/gemma-2-2b-it", 22], ["gemma-3", "Gemma 3", "unsloth/gemma-3-4b-it", 38],
  ["mistral-7b", "Mistral 7B", "unsloth/mistral-7b-instruct-v0.3", 3], ["mistral-nemo", "Mistral Nemo (Tekken)", "unsloth/Mistral-Nemo-Instruct-2407", 10],
  ["deepseek-v3", "DeepSeek V3", "deepseek-ai/DeepSeek-V3", 8], ["deepseek-r1", "DeepSeek R1", "deepseek-ai/DeepSeek-R1", 8],
  ["phi-4", "Phi 4", "microsoft/phi-4", 11], ["phi-3", "Phi 3", "microsoft/Phi-3-mini-4k-instruct", 4],
  ["gpt-oss", "gpt-oss", "openai/gpt-oss-20b", 28], ["gpt-2", "GPT-2", "openai-community/gpt2", 3],
  ["glm-4-5", "GLM 4.5", "zai-org/GLM-4.5", 20], ["minimax-m2", "MiniMax M2", "MiniMaxAI/MiniMax-M2", 8],
  ["olmo-2", "OLMo 2", "allenai/OLMo-2-1124-7B", 7], ["granite-3", "Granite 3", "ibm-granite/granite-3.3-8b-instruct", 8],
  ["falcon-3", "Falcon 3", "tiiuae/Falcon3-7B-Instruct", 8], ["smollm2", "SmolLM 2", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 3], ["smollm3", "SmolLM 3", "HuggingFaceTB/SmolLM3-3B", 17],
  ["starcoder2", "StarCoder 2", "bigcode/starcoder2-3b", 2], ["pythia", "Pythia", "EleutherAI/pythia-1b", 2], ["bloom", "BLOOM (many languages)", "bigscience/bloom-560m", 15],
  ["xlm-roberta", "XLM-RoBERTa (many languages)", "FacebookAI/xlm-roberta-base", 14], ["bert", "BERT", "google-bert/bert-base-uncased", 1], ["t5", "T5", "google-t5/t5-base", 2],
  ["seed-oss", "Seed-OSS", "ByteDance-Seed/Seed-OSS-36B-Instruct", 11], ["hunyuan", "Hunyuan", "tencent/Hunyuan-7B-Instruct", 9], ["lfm2", "LFM 2", "LiquidAI/LFM2-1.2B", 5],
  ["stablelm", "StableLM 2", "stabilityai/stablelm-2-1_6b", 2], ["yi", "Yi 1.5", "01-ai/Yi-1.5-6B-Chat", 4],
].map(([id, name, repo, mb]) => ({ id, name, repo, mb }));

export const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 50) || "tokenizer";

function vocabOf(dir) {
  try {
    const j = readJsonFile(path.join(dir, "tokenizer.json"));
    if (j?.model?.vocab) {
      const n = Array.isArray(j.model.vocab) ? j.model.vocab.length : Object.keys(j.model.vocab).length;
      const extra = (j.added_tokens || []).filter((t) => t.id >= n).length;
      return n + extra;
    }
    const v = readJsonFile(path.join(dir, "vocab.json"));
    if (v) return Object.keys(v).length;
    if (fs.existsSync(path.join(dir, "vocab.txt"))) return fs.readFileSync(path.join(dir, "vocab.txt"), "utf8").split("\n").filter(Boolean).length;
  } catch { /* a count is only a label */ }
  return null;
}

export function createTokenizers({ settings, fetchFn = fetch }) {
  const root = path.join(settings.root, "tokenizers");
  const dirOf = (id) => { if (!/^[a-z0-9][a-z0-9-]{0,60}$/.test(String(id))) throw new Error("no such tokenizer"); return path.join(root, id); };
  const jobs = new Map(); // id -> { state, done, total, error }

  function list() {
    let names = [];
    try { names = fs.readdirSync(root); } catch { /* none yet */ }
    const have = names.map((id) => { const info = readJsonFile(path.join(root, id, "info.json")); return info ? { ...info, id, folder: path.join(root, id) } : null; }).filter(Boolean)
      .sort((a, b) => a.name.localeCompare(b.name));
    const ids = new Set(have.map((t) => t.id));
    return { have, available: CATALOGUE.filter((c) => !ids.has(c.id)).map((c) => ({ ...c, job: jobs.get(c.id) || null })), folder: root };
  }

  function finish(id, name, source, vocab) {
    const dir = dirOf(id);
    const mb = fs.readdirSync(dir).reduce((n, f) => n + fs.statSync(path.join(dir, f)).size, 0) / 1e6;
    writeJsonFile(path.join(dir, "info.json"), { name, source, vocab: vocab ?? vocabOf(dir), mb: Math.round(mb * 10) / 10, addedAt: new Date().toISOString() });
  }

  // copy the tokenizer out of a model folder on this PC
  function addFromFolder(from, name) {
    const src = path.resolve(from);
    const files = TOKENIZER_FILES.filter((f) => fs.existsSync(path.join(src, f)));
    if (!files.some((f) => MAIN.includes(f))) throw new Error("that folder holds no tokenizer");
    const label = String(name || path.basename(src)).slice(0, 80);
    const id = slug(label);
    fs.mkdirSync(dirOf(id), { recursive: true });
    for (const f of files) fs.copyFileSync(path.join(src, f), path.join(dirOf(id), f));
    finish(id, label, `from the model in ${src}`);
    return id;
  }

  const python = (args, input) => new Promise((resolve, reject) => {
    const child = execFile(settings.python.train || "python", ["-I", path.join(settings.root, "corpus", "tokens.py"), ...args], { windowsHide: true, timeout: 600_000, maxBuffer: 32 * 1024 * 1024, env: { ...process.env, PYTHONIOENCODING: "utf-8", HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" } }, (err, stdout, stderr) => {
      let r = null;
      try { r = JSON.parse(String(stdout).trim().split(/\r?\n/).pop()); } catch { /* below */ }
      if (r && r.ok !== false) return resolve(r);
      reject(new Error(r?.error || String(stderr || err?.message || "the tokenizer tool gave no answer").trim().split(/\r?\n/).slice(-2).join(" ")));
    });
    if (input !== undefined) child.stdin.end(input);
  });

  async function addFromGguf(file, name) {
    const label = String(name || path.basename(file).replace(/\.gguf$/i, "")).slice(0, 80);
    const id = slug(label);
    await python(["extract", "--gguf", path.resolve(file), "--out", dirOf(id)]);
    finish(id, label, `from inside ${path.resolve(file)}`);
    return id;
  }

  async function fetchFile(repo, file, to) {
    const res = await fetchFn(`https://huggingface.co/${repo}/resolve/main/${file}`, { headers: { "User-Agent": UA }, redirect: "follow", signal: AbortSignal.timeout(600_000) });
    if (res.status === 404) return false;
    if (!res.ok) throw new Error(res.status === 401 || res.status === 403 ? "that repository needs an account" : `Hugging Face answered ${res.status}`);
    const buf = Buffer.from(await res.arrayBuffer());
    if (buf.length > 200e6) throw new Error(`${file} is larger than a tokenizer should be`);
    fs.writeFileSync(to, buf);
    return true;
  }

  async function downloadOne(entry) {
    const dir = dirOf(entry.id), tmp = `${dir}.part`;
    fs.rmSync(tmp, { recursive: true, force: true });
    fs.mkdirSync(tmp, { recursive: true });
    const got = [];
    for (const f of TOKENIZER_FILES) if (await fetchFile(entry.repo, f, path.join(tmp, f))) got.push(f);
    if (!got.some((f) => MAIN.includes(f))) { fs.rmSync(tmp, { recursive: true, force: true }); throw new Error("no tokenizer file was found there"); }
    fs.rmSync(dir, { recursive: true, force: true });
    fs.renameSync(tmp, dir);
    finish(entry.id, entry.name, `huggingface.co/${entry.repo}`);
  }

  // one at a time, in the order asked; the page reads the state from list()
  let line = Promise.resolve();
  function download(ids) {
    const wanted = CATALOGUE.filter((c) => ids.includes(c.id) && jobs.get(c.id)?.state !== "waiting" && jobs.get(c.id)?.state !== "downloading");
    for (const entry of wanted) {
      jobs.set(entry.id, { state: "waiting" });
      line = line.then(async () => {
        jobs.set(entry.id, { state: "downloading" });
        try { await downloadOne(entry); jobs.delete(entry.id); } catch (e) { fs.rmSync(`${dirOf(entry.id)}.part`, { recursive: true, force: true }); jobs.set(entry.id, { state: "failed", error: e.message }); }
      });
    }
    return wanted.map((w) => w.id);
  }

  function remove(id) { fs.rmSync(dirOf(id), { recursive: true, force: true }); jobs.delete(id); }

  // show how a tokenizer cuts up a text
  async function encode(ids, text) {
    const folders = ids.slice(0, 4).map((id) => dirOf(id));
    return (await python(["encode", ...folders.flatMap((f) => ["--folder", f])], String(text || "").slice(0, 4000))).results;
  }

  return { root, list, dirOf, addFromFolder, addFromGguf, download, remove, encode, idle: () => line };
}
