// Preparing: PDFs and pictures of pages become clean text before a corpus is trained on. The work is done by
// corpus/prep.py (read only on the sources) as an ordinary run, so it can be watched, stopped and continued.
// Steps: read the text layers, OCR what needs it, clean, list the documents again, write the train-ready file.
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { sendJson, readJson } from "./http.mjs";
import { readJsonFile, writeJsonFile } from "./settings.mjs";
import { parseLine } from "./runs.mjs";
import { saveCopy } from "./library.mjs";

export const PREP_DEFAULTS = Object.freeze({ mode: "auto", engine: "surya", device: "card", headers: true, pageNumbers: true, joinWords: true, joinLines: true, dpi: 192, languages: "eng", minConfidence: 0, again: false });

export function cleanOptions(input = {}) {
  const o = { ...PREP_DEFAULTS };
  const pick = (k, list) => { if (input[k] === undefined) return; if (!list.includes(input[k])) throw new Error(`"${input[k]}" is not a choice for ${k}`); o[k] = input[k]; };
  pick("mode", ["auto", "ocr", "text"]);
  pick("engine", ["surya", "tesseract"]);
  pick("device", ["card", "processor"]);
  for (const k of ["headers", "pageNumbers", "joinWords", "joinLines", "again"]) if (input[k] !== undefined) o[k] = Boolean(input[k]);
  const number = (k, lo, hi) => { if (input[k] === undefined || input[k] === "") return; const v = Number(input[k]); if (!Number.isFinite(v) || v < lo || v > hi) throw new Error(`${k} must be between ${lo} and ${hi}`); o[k] = v; };
  number("dpi", 96, 400);
  number("minConfidence", 0, 1);
  if (input.languages !== undefined) {
    const s = String(input.languages).trim();
    if (!/^[A-Za-z_]+([+, ]+[A-Za-z_]+)*$/.test(s)) throw new Error("languages are written like eng or eng+fra");
    o.languages = s;
  }
  return o;
}

export function createPrep(ctx, api, overrides = {}) {
  const { settings, log } = ctx;
  const { corpora, runs } = api;
  const script = path.join(settings.root, "corpus", "prep.py");
  const python = () => settings.ocr.python || settings.python.train || "python";

  // which OCR engines this PC can run, in words
  function engines() {
    const has = (p) => Boolean(p) && fs.existsSync(p);
    const surya = [["llama-server", settings.ocr.llamaServer], ["the Surya model (surya-2.5.gguf)", settings.ocr.modelDir && path.join(settings.ocr.modelDir, "surya-2.5.gguf")], ["the Surya picture part", settings.ocr.modelDir && path.join(settings.ocr.modelDir, "surya-2.5-mmproj.gguf")]].filter(([, p]) => !has(p)).map(([n]) => n);
    const tess = settings.ocr.tessdata && has(settings.ocr.tessdata) ? fs.readdirSync(settings.ocr.tessdata).filter((f) => f.endsWith(".traineddata") && f !== "osd.traineddata").map((f) => f.slice(0, -12)) : [];
    return { surya: { ok: !surya.length, missing: surya }, tesseract: { ok: Boolean(tess.length), missing: tess.length ? [] : ["the Tesseract language files"], languages: tess } };
  }

  function ask(id, command, extra = []) {
    const { file } = corpora.resolved(id);
    return new Promise((resolve, reject) => {
      execFile(python(), ["-I", script, command, "--def", file, "--data", corpora.dirOf(id), ...extra], { windowsHide: true, timeout: 300_000, maxBuffer: 32 * 1024 * 1024, env: { ...process.env, PYTHONIOENCODING: "utf-8" } }, (err, stdout, stderr) => {
        const result = String(stdout).split(/\r?\n/).map(parseLine).filter((o) => o?.result).pop()?.result;
        if (result && result.ok !== false) return resolve(result);
        reject(new Error(result?.error || String(stderr || err?.message || "the preparing tool gave no answer").trim().split(/\r?\n/).slice(-2).join(" ")));
      });
    });
  }

  const running = (id) => runs.active().find((r) => r.corpus === id && r.type === "prepare") || null;

  function plan(id, input) {
    const c = corpora.need(id);
    if (c.kind === "media") throw new Error("a pictures, video or sound corpus is not turned into text: it is captioned on the Train page");
    if (running(id)) throw new Error("this corpus is being prepared already");
    const o = cleanOptions(input);
    const eng = engines()[o.engine];
    if (o.mode !== "text" && !eng.ok) throw new Error(`${o.engine === "surya" ? "Surya" : "Tesseract"} is not set up on this PC: missing ${eng.missing.join(", ")}. See This PC, Page reading.`);
    const dir = corpora.dirOf(id);
    const card = o.engine === "surya" && o.device === "card";
    return {
      type: "prepare", lane: card ? "train" : "light", corpus: id, title: `Prepare documents: ${c.name}`, params: o, info: {},
      steps: (runDir) => {
        const opts = path.join(runDir, "options.json"), cfg = path.join(runDir, "ocr.json"), stopFile = path.join(runDir, "STOP");
        writeJsonFile(opts, o);
        writeJsonFile(cfg, settings.ocr);
        const { file } = corpora.resolved(id);
        const tool = (command, more = []) => [python(), "-I", "-X", "utf8", script, command, "--def", file, "--data", dir, "--options", opts, ...more];
        const steps = [
          { name: "read", label: "Reading the pages", argv: tool("read", o.again ? ["--again"] : []), needsResult: true },
          { name: "ocr", label: `OCR with ${o.engine === "surya" ? "Surya" : "Tesseract"} on the ${card ? "graphics card" : "processor"}`, argv: tool("ocr", ["--settings", cfg, "--stop-file", stopFile]), needsResult: true, stopFile, onlyIf: path.join(dir, "prepared", "queue.json"), gpu: card, needMiB: 9000, legMinutes: card ? 180 : 0 },
          { name: "clean", label: "Cleaning and putting each document together", argv: tool("finish"), needsResult: true },
          { name: "scan", label: "Checking the documents", argv: corpora.toolArgs(id, "scan"), needsResult: true },
        ];
        if (c.kind === "folder") steps.push({ name: "file", label: "Writing the train-ready file", argv: corpora.toolArgs(id, "export"), needsResult: true, allowFail: true });
        return steps;
      },
    };
  }

  async function status(id) {
    const c = corpora.need(id);
    if (c.kind === "media") return { files: 0, prepared: 0, waiting: 0, documents: [], applies: false };
    const s = await ask(id, "status");
    const r = running(id);
    return { ...s, applies: true, engines: engines(), run: r ? { id: r.id, status: r.status, progress: r.progress } : null };
  }

  const trainFile = (id) => path.join(corpora.dirOf(id), "prepared", "train-ready.jsonl");

  async function answer(req, res, url, id, what) {
    if (!corpora.get(id)) return { code: 404, error: "no such corpus" };
    if (req.method === "GET") {
      if (what === "") return await status(id);
      if (what === "doc") return await ask(id, "show", ["--id", String(url.searchParams.get("id") || "")]);
      if (what === "page") {
        const n = Number(url.searchParams.get("n") || 0);
        if (!Number.isInteger(n) || n < 0) return { code: 400, error: "which page?" };
        const r = await ask(id, "page", ["--id", String(url.searchParams.get("id") || ""), "--n", String(n)]);
        const png = fs.readFileSync(r.png);
        res.writeHead(200, { "Content-Type": "image/png", "Content-Length": png.length, "Cache-Control": "max-age=3600", "X-Content-Type-Options": "nosniff" });
        res.end(png);
        return "sent";
      }
      if (what === "file") {
        const file = trainFile(id);
        if (!fs.existsSync(file)) return { code: 404, error: "there is no train-ready file yet: prepare the corpus first" };
        res.writeHead(200, { "Content-Type": "application/x-ndjson", "Content-Length": fs.statSync(file).size, "Content-Disposition": `attachment; filename="${id}-train-ready.jsonl"`, "Cache-Control": "no-store" });
        fs.createReadStream(file).pipe(res);
        return "sent";
      }
      return null;
    }
    if (req.method !== "POST") return null;
    const body = await readJson(req, 4000);
    if (what === "") { const run = runs.create(plan(id, body)); return { runId: run.id }; }
    if (what === "save") {
      const to = String(body.to || "").trim().replace(/^"|"$/g, "");
      if (!path.isAbsolute(to)) throw new Error("choose a folder to save into (a full path)");
      const files = [trainFile(id), path.join(corpora.dirOf(id), "prepared", "test-set.jsonl")];
      return { saved: await saveCopy(files, path.normalize(to), `${corpora.need(id).name} train-ready`) };
    }
    return null;
  }

  async function route(req, res, url) {
    const m = /^\/api\/corpora\/([a-z0-9-]+)\/prep(?:\/(doc|page|file|save))?$/.exec(url.pathname);
    if (!m) return false;
    let out;
    try { out = (await answer(req, res, url, m[1], m[2] || "")) || { code: 404, error: "nothing here" }; } catch (e) { out = { code: 400, error: e.message }; log(`prepare ${m[1]}: ${e.message}`); }
    if (out === "sent") return true;
    if (out.error && out.code) { req.resume?.(); sendJson(res, out.code, { status: "error", response: out.error }); }
    else sendJson(res, 200, { ...out, status: "success" });
    return true;
  }

  return { route, plan, status, engines };
}
