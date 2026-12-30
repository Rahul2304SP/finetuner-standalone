// Packed copies (the newer Qwen GGUF kinds, Ollama's own copies, FP8 folders) are unpacked once into an ordinary 16-bit
// model folder under data/unpacked, which every trainer takes. The copy keeps its own weights. trainers/unpack_gguf.py
// does the work; this file says which folder gives it the model's shape, checks the disk, and makes the run.
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { inspectModel, findModels } from "./models.mjs";
import { readJsonFile } from "./settings.mjs";

// sizes of the published models a copy is usually made from: hidden size and layers -> where its settings and tokenizer are
const KNOWN = [
  { arch: "qwen35", hidden: 2048, layers: 24, repo: "Qwen/Qwen3.5-2B" },
  { arch: "qwen35", hidden: 4096, layers: 32, repo: "Qwen/Qwen3.5-9B" },
  { arch: "qwen35moe", hidden: 2048, layers: 40, repo: "Qwen/Qwen3.6-35B-A3B" },
];

const run = promisify(execFile);
const safe = (s) => String(s).replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[-.]+|[-.]+$/g, "").slice(0, 80) || "model";

export function createUnpack({ settings, originals, runs, myModels }) {
  const root = path.join(settings.dataDir, "unpacked");
  const folderFor = (m) => path.join(root, safe(m.name));

  const sizesOf = (folder) => {
    const c = readJsonFile(path.join(folder, "config.json"));
    const t = c?.text_config || c;
    return t ? { type: String(c.model_type || t.model_type || ""), hidden: t.hidden_size, layers: t.num_hidden_layers } : null;
  };
  const family = (arch) => (arch === "qwen4exp" ? /^qwen4/ : arch === "qwen35moe" ? /^qwen3_5_moe/ : /^qwen3_5(_text)?$/);
  const fits = (folder, want) => {
    const s = folder && sizesOf(folder);
    return !!s && family(want.arch).test(s.type) && s.hidden === want.hidden && s.layers === want.layers;
  };
  const hasTokenizer = (folder) => ["tokenizer.json", "tokenizer.model", "vocab.json"].some((f) => fs.existsSync(path.join(folder, f))) || fs.existsSync(path.join(folder, "tokenizer-compat"));

  const script = () => path.join(settings.root, "trainers", "unpack_gguf.py");
  // the file's own kind and sizes
  async function describe(file) {
    const { stdout } = await run(settings.python.train || "python", ["-I", script(), "--describe", file], { timeout: 180_000, windowsHide: true, maxBuffer: 1 << 20 });
    const r = JSON.parse(stdout.trim().split("\n").at(-1)).result;
    if (!r?.ok) throw new Error(r?.error || "the file could not be read");
    return r;
  }

  // the folder that gives a GGUF its shape and tokenizer: on this PC if possible, else the small files from Hugging Face
  async function shapeFor(file, want, found) {
    const { arch } = want;
    const local = found.filter((f) => f.ok && f.format === "folder" && !f.unpacked && fits(f.path, want) && hasTokenizer(f.path));
    if (arch === "qwen4exp") {
      if (!local.length) throw new Error("Qwen 4 copies need the original Qwen 4 folder on this PC: its large n-gram table comes from there");
      return local[0].path;
    }
    const orig = originals.originalOf(file, found);
    if (orig?.path && fits(orig.path, want) && hasTokenizer(orig.path)) return orig.path;
    if (local.length) return local[0].path;
    const fromFile = /huggingface\.co\/([\w.-]+\/[\w.-]+)/.exec(want.base || "")?.[1];
    const guesses = [orig?.repo, fromFile, ...KNOWN.filter((k) => k.arch === arch && k.hidden === want.hidden && k.layers === want.layers).map((k) => k.repo), arch === "qwen35" ? "Qwen/Qwen3.8-27B" : ""];
    let last = "";
    for (const repo of [...new Set(guesses.filter(Boolean))]) {
      try {
        const s = await originals.stub(repo, { tokenizer: true });
        if (fits(s.path, want)) return s.path;
      } catch (e) { last = e.message; }
    }
    throw new Error(`no settings were found for a model of this size (${want.layers} layers, ${want.hidden} wide)${last ? `: ${last}` : ""}`);
  }

  // -> { folder } when it is already unpacked, or { run }
  async function start(file) {
    const full = path.resolve(String(file || "").replace(/^"|"$/g, ""));
    const found = await findModels({ settings });
    const m = found.find((x) => path.resolve(x.path).toLowerCase() === full.toLowerCase()) || await inspectModel(full);
    if (!m.unpack) throw new Error(m.ok ? "this model can be taught as it is" : m.why || "this kind of file cannot be unpacked");
    const out = folderFor(m);
    if (fs.existsSync(path.join(out, "unpacked-from.json"))) { myModels.add(out); return { folder: out }; }
    const busy = runs.active().find((r) => r.type === "unpack" && r.info?.to === out);
    if (busy) return { run: busy };

    const gbNeeded = m.unpack.gb;
    fs.mkdirSync(root, { recursive: true });
    const disk = fs.statfsSync(root), free = (disk.bavail * disk.bsize) / 1e9;
    if (gbNeeded && free < gbNeeded * 1.1 + 5) throw new Error(`unpacking needs about ${gbNeeded} GB and this drive has ${Math.floor(free)} GB free`);

    let args;
    if (m.unpack.kind === "fp8") args = ["--fp8", full];
    else {
      args = ["--gguf", full, ...(m.unpack.needsShape ? ["--shape", await shapeFor(full, await describe(full), found)] : [])];
      if (m.arch === "qwen4exp" && !settings.python.qwen4) throw new Error("set the Python that knows Qwen 4 in the settings file (python.qwen4)");
    }
    const python = (m.arch === "qwen4exp" && settings.python.qwen4) || settings.python.train || "python";
    const run = runs.create({
      type: "unpack", lane: "light", title: `Unpack ${m.name}`, info: { from: full, to: out }, params: {},
      steps: () => [
        { name: "unpack", label: "Unpacking the model into 16-bit", needsResult: true, argv: [python, script(), ...args, "--out", out] },
        { name: "add", label: "Adding it to your models", call: "addModel", args: { path: out } },
      ],
    });
    return { run };
  }

  runs.calls.addModel = async ({ path: folder }) => { myModels.add(folder); return { ok: true }; };
  return { start, folderFor };
}
