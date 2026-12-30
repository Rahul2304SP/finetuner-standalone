// "What works on this PC": looks for every tool the program uses and says, in words, what is missing and what that stops.
// It reads and runs version questions only. It installs nothing and changes nothing.
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { cardMemory } from "./gpu.mjs";

const run = (exe, args, timeout = 90_000) => new Promise((resolve) => {
  execFile(exe, args, { windowsHide: true, timeout, maxBuffer: 4 * 1024 * 1024 }, (err, stdout, stderr) => resolve({ ok: !err, out: String(stdout || "").trim(), err: String(stderr || err?.message || "").trim() }));
});
const has = (p) => Boolean(p) && fs.existsSync(p);
const LIBS = "import json,sys\nout={'python':sys.version.split()[0]}\nfor m in ('torch','transformers','peft','pyarrow','zstandard','bitsandbytes'):\n    try:\n        out[m]=__import__(m).__version__\n    except Exception as e:\n        out[m]=None\nimport importlib.util\nout['fla']=importlib.util.find_spec('fla') is not None\ntry:\n    import torch\n    out['cuda']=torch.cuda.is_available()\nexcept Exception:\n    out['cuda']=False\nprint(json.dumps(out))";

export async function checkPc(settings) {
  const items = [];
  const add = (id, label, ok, detail, needFor) => items.push({ id, label, ok, detail, needFor });

  const card = await cardMemory();
  add("gpu", "Graphics card", Boolean(card), card ? `${card.name}, ${Math.round(card.totalMiB / 1024)} GB, ${Math.round(card.usedMiB / 1024)} GB in use` : "no NVIDIA card answered", "all training on this PC");

  // importing torch takes several seconds, so the two are asked at once
  const pythons = [["python", "Python for training", settings.python.train, "dense chat models, text preparation, corpus tools, from-scratch training"], ["pythonQwen4", "Python for Qwen 4", settings.python.qwen4, "fine-tuning Qwen 4 (mixture-of-experts)"]];
  const answers = await Promise.all(pythons.map(([, , exe]) => (exe ? run(exe, ["-c", LIBS]) : null)));
  for (const [i, [id, label, exe, needFor]] of pythons.entries()) {
    if (!exe) { add(id, label, false, "not set up", needFor); continue; }
    const r = answers[i];
    let v = null;
    try { v = JSON.parse(r.out.split(/\r?\n/).pop()); } catch { /* not python, or it failed */ }
    if (!v) { add(id, label, false, `${exe} did not run (${r.err.slice(0, 200) || "no answer"})`, needFor); continue; }
    const missing = ["torch", "transformers", "peft"].filter((m) => !v[m]);
    add(id, label, !missing.length, missing.length ? `missing: ${missing.join(", ")}` : `Python ${v.python}, torch ${v.torch}, transformers ${v.transformers}, peft ${v.peft}${v.cuda ? ", sees the card" : ", does NOT see the card"}`, needFor);
    const kept = has(path.join(settings.root, "vendor", "py", "bitsandbytes")); // the program's own copy, for a Python that lacks it
    add(`${id}-4bit`, id === "python" ? "4-bit library" : "4-bit library for Qwen 4", Boolean(v.bitsandbytes || kept), v.bitsandbytes ? `bitsandbytes ${v.bitsandbytes}` : kept ? "using the copy kept inside the program" : "needs the bitsandbytes package", "4-bit training and the fast way for big mixture-of-experts models");
    if (id === "pythonQwen4") {
      const fast = has(path.join(settings.root, "vendor", "fast", "fla"));
      add(`${id}-fast`, "Faster maths for Qwen 4", Boolean(v.fla || fast), v.fla ? "flash-linear-attention" : fast ? "using the copy kept inside the program" : "not installed (see requirements-train.txt): training works, only slower", "faster Qwen 4 training (not required)");
    }
    if (id === "python") add("zstd", "Reading .zst files", Boolean(v.zstandard || v.pyarrow), v.zstandard ? `zstandard ${v.zstandard}` : v.pyarrow ? "through pyarrow" : "needs the zstandard or pyarrow package", "the accounting corpus");
  }

  const reader = "import json\nout={}\nfor m in ('pypdfium2','PIL','surya','bs4','tesserocr'):\n    try:\n        __import__(m); out[m]=True\n    except Exception:\n        out[m]=False\nprint(json.dumps(out))";
  const r = await run(settings.ocr.python || "python", ["-I", "-c", reader]);
  let libs = {};
  try { libs = JSON.parse(r.out.split(/\r?\n/).pop()); } catch { /* did not run */ }
  add("ocr-read", "Reading PDF pages", Boolean(libs.pypdfium2 && libs.PIL), libs.pypdfium2 && libs.PIL ? settings.ocr.python : "needs the pypdfium2 and pillow packages", "preparing PDFs");
  const model = path.join(settings.ocr.modelDir || "?", "surya-2.5.gguf");
  add("ocr-surya", "Surya page reader", Boolean(libs.surya && libs.bs4) && has(settings.ocr.llamaServer) && has(model), !libs.surya || !libs.bs4 ? "needs the surya-ocr and beautifulsoup4 packages" : !has(settings.ocr.llamaServer) ? "llama-server is not set up" : !has(model) ? "the Surya model folder is not set up" : settings.ocr.modelDir, "OCR of scanned pages (best quality)");
  add("ocr-tesseract", "Tesseract page reader", Boolean(libs.tesserocr) && has(settings.ocr.tessdata), !libs.tesserocr ? "needs the tesserocr package" : has(settings.ocr.tessdata) ? settings.ocr.tessdata : "no language files folder set", "OCR on the processor (not required)");

  const ff = await run(settings.ffmpeg, ["-version"], 15_000);
  add("ffmpeg", "ffmpeg", ff.ok, ff.ok ? ff.out.split(/\r?\n/)[0] : "not found", "pictures, video and audio: thumbnails, lengths, captions");

  add("llamacpp", "llama.cpp converter", has(path.join(settings.llamaCpp.convertDir || "?", "convert_hf_to_gguf.py")), settings.llamaCpp.convertDir || "not set up", "installing a trained chat model");
  add("quantize", "llama-quantize", has(settings.llamaCpp.quantize), settings.llamaCpp.quantize || "not set up", "installing a trained chat model");
  add("llamacppQwen4", "llama.cpp for Qwen 4", has(path.join(settings.llamaCppQwen4.convertDir || "?", "convert_lora_to_gguf.py")) || has(path.join(settings.llamaCppQwen4.convertDir || "?", "convert_hf_to_gguf.py")), settings.llamaCppQwen4.convertDir || "not set up", "using a Qwen 4 training result in llama.cpp");
  add("perplexity", "llama-perplexity", has(settings.llamaCpp.perplexity) || has(settings.llamaCppQwen4.perplexity), settings.llamaCpp.perplexity || settings.llamaCppQwen4.perplexity || "not set up", "an extra score of a finished model (not required)");

  for (const [k, label, needFor] of [["musubi", "musubi-tuner", "Krea 2 and Wan 2.2 training"], ["oneTrainer", "OneTrainer", "SDXL training"], ["aceStep", "ACE-Step", "music model training"]]) {
    add(k, label, has(settings.trainers[k]), settings.trainers[k] || "not set up", needFor);
  }
  for (const [k, dir] of Object.entries(settings.modelRoots)) add(`models-${k}`, `${k} models folder`, has(dir), dir || "not set up", "choosing a model to train");
  add("vision", "Vision server for captions", Boolean(settings.vision.url), settings.vision.url || "not set up", "automatic captions (not required)");
  return { items, card };
}
