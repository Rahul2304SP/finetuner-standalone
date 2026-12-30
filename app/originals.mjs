// The original behind a model. A GGUF or other packed copy often cannot be taught, but its original can: it may be on
// this PC, in the cloud backup, or on Hugging Face, where a rented machine downloads it itself. For a model that is not
// on this PC only its config.json is fetched (a few KB), enough to plan the run.
import fs from "node:fs";
import path from "node:path";
import { readJsonFile, expandPath } from "./settings.mjs";

export const REPO = /^[\w.-]+\/[\w.-]+$/;
// Ollama keeps only its packed copy; these are the published originals of the ones it names
const OLLAMA = {
  "qwen2.5:7b": "Qwen/Qwen2.5-7B-Instruct", "qwen2.5vl:7b": "Qwen/Qwen2.5-VL-7B-Instruct",
  "deepseek-r1:7b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "deepseek-r1:32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
};
const same = (a, b) => path.resolve(String(a)).toLowerCase() === path.resolve(String(b)).toLowerCase();

export function createOriginals({ settings, fetchFn = fetch }) {
  const dir = path.join(settings.dataDir, "originals");
  const manifest = () => (settings.manifest ? readJsonFile(settings.manifest)?.models || {} : {});
  const sources = () => (settings.sources ? readJsonFile(settings.sources)?.items || [] : []);
  const roots = () => [...Object.values(settings.modelRoots || {}), ...String(settings.moreModelFolders || "").split(";")].map((r) => expandPath(String(r).trim(), settings.root)).filter(Boolean);

  // the name a rented machine would download the model under, or "" when the folder does not say
  function repoOf(modelPath) {
    if (!modelPath) return "";
    try { const t = fs.readFileSync(path.join(modelPath, "repo.txt"), "utf8").trim(); if (REPO.test(t)) return t; } catch { /* not a fetched one */ }
    for (const e of Object.values(manifest())) if (e.repo && REPO.test(e.repo) && e.original_path && same(e.original_path, modelPath)) return e.repo;
    const cached = /[\\/]models--([^\\/]+?)--([^\\/]+)([\\/]|$)/.exec(modelPath);
    if (cached) return `${cached[1]}/${cached[2]}`;
    // model folders are usually <root>/<maker>/<name>
    const maker = path.dirname(modelPath), above = path.dirname(maker);
    const guess = `${path.basename(maker)}/${path.basename(modelPath)}`;
    return roots().some((r) => same(r, above)) && REPO.test(guess) ? guess : "";
  }

  // the backup's text models by their key, for the tiles that offer them
  function listed() {
    return Object.fromEntries(Object.entries(manifest()).filter(([, e]) => e.kind === "llm" && REPO.test(e.repo || "")).map(([k, e]) => [k, { repo: e.repo, gb: Number(e.gb) || 0, inBackup: e.status === "hetzner" && !!e.hetzner_snapshot && !!e.original_path }]));
  }

  // -> { name, repo, gb, path, onPc, inBackup } for a copy that stands for another model, or null
  function originalOf(file, found = [], model = {}) {
    const ollama = model.source === "Ollama" && OLLAMA[model.name];
    if (ollama) return { key: "", name: ollama.split("/")[1], repo: ollama, gb: 0, path: "", onPc: false, inBackup: false, same: true };
    const m = manifest();
    const item = sources().find((s) => s.source && (same(s.local, file) || same(s.local, path.dirname(file))));
    if (item) {
      const e = m[item.source];
      const where = e?.original_path || (path.isAbsolute(item.source) ? item.source : "");
      const onPc = !!where && fs.existsSync(path.join(where, "config.json"));
      const repo = e?.repo && REPO.test(e.repo) ? e.repo : REPO.test(item.source) ? item.source : repoOf(where);
      return { key: item.source, name: path.basename(where || item.source), repo, gb: Number(e?.gb) || 0, path: onPc ? where : "", onPc, inBackup: !!e?.hetzner_snapshot };
    }
    // no record: a folder on this PC whose name the file's name starts with (Qwen3.5-9B-Q4_K_M -> Qwen3.5-9B)
    const stem = path.basename(file).toLowerCase();
    const hit = found.filter((f) => f.ok && f.format === "folder" && stem.startsWith(f.name.toLowerCase() + "-")).sort((a, b) => b.name.length - a.name.length)[0];
    if (hit) return { key: "", name: hit.name, repo: repoOf(hit.path), gb: hit.gb, path: hit.path, onPc: true, inBackup: false };
    // the description a download came with often names the full-precision release it was packed from
    let card = "";
    try { card = fs.readFileSync(path.join(path.dirname(file), "README.md"), "utf8").slice(0, 4000); } catch { return null; }
    const front = /^---\r?\n([\s\S]*?)\r?\n---/.exec(card)?.[1] || "";
    const repo = /^base_model:\s*(?:\r?\n\s*-\s*)?["']?([\w.-]+\/[\w.-]+)/m.exec(front)?.[1];
    if (!repo) return null;
    const release = repo.split("/")[1];
    return { key: "", name: release, repo, gb: 0, path: "", onPc: false, inBackup: false, same: path.basename(path.dirname(file)).replace(/-GGUF$/i, "").toLowerCase() === release.toLowerCase() };
  }

  // a folder holding only the model's config.json, so that a run on a rented machine can be planned
  async function stub(repo, { tokenizer = false } = {}) {
    if (!REPO.test(String(repo || "")) || String(repo).includes("..")) throw new Error("give the model's Hugging Face name, like Qwen/Qwen3.8-27B");
    const to = path.join(dir, repo.replace("/", "--"));
    if (!fs.existsSync(path.join(to, "config.json"))) {
      let res;
      try { res = await fetchFn(`https://huggingface.co/${repo}/resolve/main/config.json`, { headers: { "User-Agent": "finetuner" }, signal: AbortSignal.timeout(30_000) }); }
      catch (e) { throw new Error(`Hugging Face could not be reached: ${e.message}`); }
      if (!res.ok) throw new Error(res.status === 401 || res.status === 403 ? `${repo} asks you to sign in on Hugging Face, so a rented machine cannot fetch it` : `there is no public model called ${repo} on Hugging Face (${res.status})`);
      const text = await res.text();
      try { JSON.parse(text); } catch { throw new Error(`${repo} did not answer with a settings file`); }
      fs.mkdirSync(to, { recursive: true });
      fs.writeFileSync(path.join(to, "config.json"), text);
    }
    fs.writeFileSync(path.join(to, "repo.txt"), repo);
    if (tokenizer) { // what unpacking a copy needs beside the settings; a file the model does not have is skipped
      for (const f of ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "vocab.json", "merges.txt"]) {
        if (fs.existsSync(path.join(to, f))) continue;
        const res = await fetchFn(`https://huggingface.co/${repo}/resolve/main/${f}`, { headers: { "User-Agent": "finetuner" }, signal: AbortSignal.timeout(120_000) }).catch(() => null);
        if (res?.ok) fs.writeFileSync(path.join(to, f), Buffer.from(await res.arrayBuffer()));
      }
    }
    const cfg = readJsonFile(path.join(to, "config.json")) || {}, text = cfg.text_config || cfg;
    const moe = /qwen4|qwen3_5_moe/i.test(String(cfg.model_type || text.model_type || "")); // the kind whose experts can take turns
    let gb = Object.values(listed()).find((x) => x.repo === repo)?.gb || 0;
    if (!gb) { // how big it is, so that a big enough card is asked for
      try { const info = await (await fetchFn(`https://huggingface.co/api/models/${repo}`, { headers: { "User-Agent": "finetuner" }, signal: AbortSignal.timeout(30_000) })).json(); gb = Math.round((info.safetensors?.total || 0) * 2 / 1e8) / 10; } catch { /* unknown */ }
    }
    return { path: to, name: repo.split("/")[1], repo, gb, moe };
  }

  return { repoOf, listed, originalOf, stub };
}
