// Runs: every long job this program does (scan a corpus, fetch new documents, train). A run is a list of steps, and
// each step is one program with its arguments, written into data/runs/<id>/run.json BEFORE anything starts, so that a
// person or another agent can read exactly what will run and what did run. Nothing is hidden in memory.
//
//   data/runs/<id>/run.json        the plan and the state
//   data/runs/<id>/<n>-<step>.log  everything the step printed
//   data/runs/<id>/metrics.jsonl   the numbers the dashboard draws
//
// A training step can run in "legs": it saves, stops and carries on (the studio lends the card for 4 hours at most,
// and the same path continues a run after a stop, a crash or a restart).
// Status: queued -> running -> done | failed | stopped. A failed or stopped run keeps everything and can be continued.
import fs from "node:fs";
import { snapshot } from "./snapshot.mjs";
import { smallerBatch, ranOutOfMemory } from "./optimise.mjs";
import path from "node:path";
import os from "node:os";
import { spawn as nodeSpawn, execFile } from "node:child_process";
import { writeJsonFile, readJsonFile } from "./settings.mjs";
import { killTree } from "./finetune-host.mjs";

const ACTIVE = new Set(["queued", "running", "stopping"]);
const LEG_MARGIN_MINUTES = 45; // room in the studio's loan for loading the model and scoring around the training
const now = () => new Date().toISOString();

export function readLines(file, maxBytes = 2_000_000) {
  let fd;
  try { fd = fs.openSync(file, "r"); } catch { return []; }
  try {
    const size = fs.fstatSync(fd).size, start = Math.max(0, size - maxBytes), buf = Buffer.alloc(size - start);
    fs.readSync(fd, buf, 0, buf.length, start);
    const lines = buf.toString("utf8").split(/\r?\n/);
    if (start) lines.shift(); // the first line of a tail is cut in the middle
    return lines.filter(Boolean);
  } finally { fs.closeSync(fd); }
}

// one JSON line from a trainer -> a point for the dashboard, or null
export function pointOf(o) {
  if (!o || typeof o !== "object") return null;
  if (o.type === "train" && Number.isFinite(o.loss)) return { kind: "loss", step: o.step, loss: o.loss, lr: o.lr, tokensPerSecond: o.tokens_per_s };
  if (o.type === "eval" && Number.isFinite(o.held_loss)) return { kind: "held", step: o.step, loss: o.held_loss };
  if (o.stage === "eval") return Number.isFinite(o.loss) ? { kind: "score", when: o.when, name: o.name, loss: o.loss } : null;
  if (Number.isFinite(o.loss) && Number.isFinite(o.step)) return { kind: "loss", tokensPerSecond:o.tokens_per_s, step: o.step, of: o.of, loss: o.loss };
  return null;
}
export const parseLine = (line) => { const s = String(line).trim(); if (s[0] !== "{") return null; try { return JSON.parse(s); } catch { return null; } };

const hasCheckpoint = (r) => { try { return fs.readdirSync(r.dir).some((n) => new RegExp(r.pattern).test(n)); } catch { return false; } };

export function createRuns({ settings, gpu, log = () => {}, spawn = nodeSpawn }) {
  const calls = { snapshot }; // steps done by this program itself: name -> async (args) => result
  const root = path.join(settings.dataDir, "runs");
  const live = new Map(); // id -> { abort, child, gpuJob }
  const cache = new Map(); // id -> run object (the file is the truth between restarts)
  const pending = [];
  let training = false, paused = false, timer;
  function pump() {
    clearTimeout(timer);
    if (training || paused || !pending.length) return;
    const nowMs = Date.now();
    const at = pending.findIndex(r => !r.scheduled || r.scheduled <= nowMs);
    if (at < 0) {
      const delay = Math.min(...pending.map(r => r.scheduled - nowMs));
      timer = setTimeout(pump, Math.max(1, Math.min(delay, 2_000_000_000)));
      timer.unref();
      return;
    }
    const [item] = pending.splice(at, 1);
    training = true;
    drive(item).catch(e => log(e.message)).finally(() => { training = false; pump(); });
  }
  function queue(change) {
    if (change) {
      if (typeof change.paused === "boolean") paused = change.paused;
      if (change.id) {
        const at = pending.findIndex(r => r.id === change.id);
        if (at < 0) throw Error("Only waiting jobs can be moved.");
        const item = pending[at];
        if (change.when !== undefined) {
          const time = change.when ? Date.parse(change.when) : 0;
          if (!Number.isFinite(time)) throw Error("Choose a valid time.");
          item.scheduled = time;
          save(item);
        }
        if (change.direction) {
          const target = Math.max(0, Math.min(pending.length - 1, at + Math.sign(Number(change.direction))));
          pending.splice(at,1);
          pending.splice(target,0,item);
        }
      }
      pump();
    }
    return { paused, items: pending.map(({id,title,scheduled}) => ({id,title,scheduled})) };
  }
  const lightLines = new Map();
  const finishHooks = [];

  const dirOf = (id) => {
    if (!/^[A-Za-z0-9_-]+$/.test(String(id))) throw new Error("no such run");
    return path.join(root, id);
  };
  const save = (run) => { run.updatedAt = now(); writeJsonFile(path.join(dirOf(run.id), "run.json"), run); };
  function load(id) {
    if (cache.has(id)) return cache.get(id);
    const run = readJsonFile(path.join(dirOf(id), "run.json"));
    if (run) cache.set(id, run);
    return run;
  }
  function list() {
    let names = [];
    try { names = fs.readdirSync(root); } catch { /* none yet */ }
    return names.map((n) => { try { return load(n); } catch { return null; } }).filter(Boolean).sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  }
  const newId = (type) => `${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "")}-${type}-${Math.random().toString(36).slice(2, 6)}`;

  // plan: { type, title, corpus, lane: "train"|"light", params, info, steps: (runDir) => [step] }
  function create(plan) {
    if (plan.corpus && list().some((r) => r.corpus === plan.corpus && ACTIVE.has(r.status) && (r.lane === plan.lane))) {
      throw new Error("that corpus already has a job of this kind running or waiting");
    }
    const id = newId(plan.type);
    const dir = dirOf(id);
    fs.mkdirSync(dir, { recursive: true });
    const planned = plan.steps(dir);
    if (["scratch","finetune","cluster","search"].includes(plan.type) && planned.some(s => s.name === "cut" || s.name === "pairs")) {
      if (planned.some(s => s.name === "pairs" && s.args.mode === "mix"))
        planned.unshift({ name: "reserve", label: "Reserving evaluation sources", call: "qaReserve", args: { corpusId: plan.corpus } });
      const index = planned.findLastIndex(s => s.name === "cut" || s.name === "pairs") + 1;
      planned.splice(index, 0, { name: "snapshot", label: "Sealing the dataset snapshot", call: "snapshot", args: { data: path.join(dir, "data") } });
    }
    const steps = planned.map((s, i) => ({ ...s, n: i + 1, status: "todo", log: `${i + 1}-${s.name}.log` }));
    const run = { id, type: plan.type, title: plan.title, corpus: plan.corpus || null, lane: plan.lane || "train", status: "queued", createdAt: now(), params: plan.params || {}, info: plan.info || {}, steps, progress: {}, notes: [], error: null };
    run.scheduled = plan.scheduled || 0;
    cache.set(id, run);
    save(run);
    enqueue(run);
    return run;
  }

  function enqueue(run) {
    live.set(run.id, { abort: new AbortController(), child: null, gpuJob: null });
    const go = () => drive(run).catch((e) => log(`run ${run.id}: ${e.stack || e.message}`));
    if (run.lane === "train") { pending.push(run); queueMicrotask(pump); }
    else { const k = run.corpus || "-"; lightLines.set(k, (lightLines.get(k) || Promise.resolve()).then(go)); }
  }

  const note = (run, text) => { run.notes.push({ at: now(), text }); if (run.notes.length > 60) run.notes.splice(0, run.notes.length - 60); };
  const metric = (run, point) => fs.appendFileSync(path.join(dirOf(run.id), "metrics.jsonl"), JSON.stringify({ t: Date.now(), ...point }) + "\n");

  function take(run, step, line) {
    // a step on a rented machine does several things in one: "##STEP name" says which one is talking
    const mark = step.remote && /^##STEP (\S+)/.exec(line);
    if (mark) { step.sub = mark[1]; step.results ||= {}; return; }
    const o = parseLine(line);
    if (!o) return;
    const result = o.result && typeof o.result === "object" ? o.result : o.program && "ok" in o ? o : null;
    if (result) { if (step.remote) (step.results ||= {})[step.sub] = result; else step.result = result; return; }
    if (o.best) run.info.best = o.best;
    if (o.type === "train" && o.tokens_per_s && o.tokens && o.step) {
      run.info.secondsPerUpdate = o.tokens / o.step / o.tokens_per_s;
    }
    const point = pointOf(o);
    if (point) metric(run, point);
    if (Number.isFinite(o.step_s)) { (step.stepSeconds ||= []).push(o.step_s); if (step.stepSeconds.length > 200) step.stepSeconds.shift(); }
    if (o.stage === "note" && o.message) note(run, String(o.message));
    else if (o.stage || Number.isFinite(o.step)) {
      run.progress = { stage: o.stage || run.progress.stage, step: o.step ?? null, of: o.of ?? null, percent: Number.isFinite(o.progress) ? o.progress : (o.of ? Math.round((100 * o.step) / o.of) : null), tokensPerSecond: o.tokens_per_s ?? run.progress.tokensPerSecond, loss: o.loss ?? run.progress.loss ?? null, etaSeconds: o.eta_s ?? null };
    }
  }

  // runs one program, writing everything it prints to the step's log. -> exit code (null when it was stopped)
  function exec(run, step, argv, signal, ctx) {
    return new Promise((resolve) => {
      if (signal.aborted) return resolve(null);
      const logFile = path.join(dirOf(run.id), step.log);
      const out = fs.createWriteStream(logFile, { flags: "a" });
      out.write(`[${now()}] ${argv.join(" ")}\n`);
      const env = { ...process.env, PYTHONUNBUFFERED: "1", PYTHONIOENCODING: "utf-8", HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", ...(step.env || {}) };
      let child;
      try { child = spawn(argv[0], argv.slice(1), { cwd: step.cwd || settings.root, env, windowsHide: true }); }
      catch (e) { out.end(`could not start: ${e.message}\n`); return resolve(127); }
      const lv = live.get(run.id);
      lv.child = child;
      step.pid = child.pid || null;
      save(run);
      ctx?.track(child);
      if (!step.gpu && child.pid) { try { os.setPriority(child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* not allowed */ } }
      let rest = "", saved = Date.now();
      const feed = (chunk, parse) => {
        out.write(chunk);
        if (!parse) return;
        rest += chunk.toString("utf8");
        const lines = rest.split(/\r?\n/);
        rest = lines.pop();
        for (const line of lines) take(run, step, line);
        if (Date.now() - saved > 2000) { saved = Date.now(); save(run); }
      };
      child.stdout?.on("data", (c) => feed(c, true));
      child.stderr?.on("data", (c) => feed(c, false));
      const stop = () => void killTree(child.pid);
      signal.addEventListener("abort", stop, { once: true });
      let done = false;
      const end = (code) => {
        if (done) return;
        done = true;
        if (rest) take(run, step, rest);
        signal.removeEventListener("abort", stop);
        lv.child = null;
        step.pid = null;
        out.end(`[${now()}] ended with code ${code}\n`);
        resolve(signal.aborted ? null : code);
      };
      child.on("error", (e) => { out.write(`could not run: ${e.message}\n`); end(127); });
      child.on("close", (code) => end(code));
    });
  }

  // "{train.checkpoint}" in a later step stands for what the step called train reported
  const fill = (run, arg) => String(arg).replace(/^\{(\w+)\.(\w+)\}$/, (_, name, field) => {
    const v = run.steps.find((s) => s.name === name)?.result?.[field];
    if (v == null) throw new Error(`the step "${name}" did not report "${field}"`);
    return String(v);
  });

  async function oneLeg(run, step, signal) {
    const argv = step.argv.map((a) => fill(run, a));
    if (step.resumeIf && hasCheckpoint(step.resumeIf)) argv.push(step.resumeIf.flag);
    if (!step.gpu) return exec(run, step, argv, signal);
    const lv = live.get(run.id);
    const studio = (await gpu.state()).mode === "studio";
    const legMinutes = studio && step.legMinutes ? Math.min(step.legMinutes, 240 - LEG_MARGIN_MINUTES) : 0;
    if (legMinutes) argv.push("--max-seconds", String(legMinutes * 60));
    let code = null, started = false;
    const job = gpu.submit({
      kind: "run", label: run.title, needMiB: step.needMiB || 24000, maxMs: studio ? (legMinutes ? legMinutes + LEG_MARGIN_MINUTES : step.maxMinutes || 240) * 60_000 : 0,
      run: async (ctx) => {
        started = true;
        run.progress = { ...run.progress, stage: "starting" };
        save(run);
        const both = new AbortController();
        const stop = () => both.abort();
        signal.addEventListener("abort", stop, { once: true });
        ctx.signal.addEventListener("abort", stop, { once: true });
        if (signal.aborted || ctx.signal.aborted) both.abort();
        code = await exec(run, step, argv, both.signal, ctx);
        return code;
      },
    });
    lv.gpuJob = job.id;
    run.progress = { ...run.progress, stage: "waiting for the graphics card" };
    save(run);
    const cancel = () => gpu.cancel(job.id);
    signal.addEventListener("abort", cancel, { once: true });
    try { await job.promise; } catch (e) { if (!signal.aborted && (!started || code === null)) throw e; } finally { signal.removeEventListener("abort", cancel); lv.gpuJob = null; }
    return code;
  }

  async function doStep(run, step) {
    const signal = live.get(run.id).abort.signal;
    for (const p of step.clear || []) if (path.resolve(p).startsWith(path.resolve(dirOf(run.id)) + path.sep)) fs.rmSync(p, { recursive: true, force: true });
    if (step.call) {
      if (!calls[step.call]) throw new Error(`${step.label}: this program has no step called ${step.call}`);
      // "{train.checkpoint}" works in a call's arguments too
      const one = (v) => (typeof v === "string" && /^\{\w+\.\w+\}$/.test(v) ? fill(run, v) : v); // objects and scripts go through untouched
      const args = Object.fromEntries(Object.entries(step.args || {}).map(([k, v]) => [k, Array.isArray(v) ? v.map(one) : one(v)]));
      step.result = (await calls[step.call](args)) || null;
      return "done";
    }
    if (step.write) { // small files the next step needs
      for (const w of step.write) {
        fs.mkdirSync(path.dirname(w.path), { recursive: true });
        fs.writeFileSync(w.path, w.from ? readLines(w.from, 50_000_000).map((l) => parseLine(l)?.text || "").filter(Boolean).join("\n\n") : w.text, "utf8");
      }
      return "done";
    }
    if (step.onlyIf && !fs.existsSync(step.onlyIf)) return "skipped"; // nothing for it to do, so the card is not asked for
    if (step.stopFile) fs.rmSync(step.stopFile, { force: true });
    for (let leg = 1; ; leg++) {
      step.result = null;
      step.leg = (step.leg || 0) + 1;
      const code = await oneLeg(run, step, signal);
      if (signal.aborted) return "stopped";
      if (code !== 0 && run.stopRequested) return "stopped";
      if (code !== 0) {
        // the card ran out of memory: try again with half the batch (twice the accumulation, so it learns the same)
        const tail = readLines(path.join(dirOf(run.id), step.log), 6000).slice(-40).join("\n");
        const less = step.gpu && step.argv && ranOutOfMemory(tail + (step.result?.error || "")) ? smallerBatch(step.argv) : null;
        if (less && run.type === "scratch" && step.resumeIf && hasCheckpoint(step.resumeIf))
          throw Error("Insufficient memory. This checkpoint needs its original batch size. Free GPU memory and press Continue.");
        if (less && run.params.trials && fs.existsSync(path.join(dirOf(run.id),"model","trials.json")))
          throw Error("Insufficient memory after tuning. Free GPU memory or try smaller batches without tuning.");
        if (less) {
          step.argv = less;
          fs.appendFileSync(path.join(dirOf(run.id), step.log), "[the card ran out of memory: trying a smaller batch]\n");
          note(run, `The card ran out of memory, so it is trying again with a batch of ${less[less.indexOf("--batch") + 1]}.`);
          save(run);
          continue;
        }
        const why = step.result?.error || readLines(path.join(dirOf(run.id), step.log), 6000).filter((l) => !l.startsWith("[")).slice(-3).join(" | ").slice(0, 600);
        throw new Error(`${step.label} did not finish (exit ${code})${why ? `: ${why}` : ""}`);
      }
      const r = step.result;
      if (step.needsResult && (!r || r.ok === false)) throw new Error(`${step.label}: ${r?.error || "it ended without saying what it did"}`);
      const unfinished = r && (r.finished === false || (r.stopped === true && r.step < r.max_steps));
      if (!unfinished) return "done";
      if (run.stopRequested) return "stopped";
      const at = r.step ?? 0;
      if (step.lastStep != null && at <= step.lastStep) throw new Error(`${step.label}: the last leg made no progress (still at step ${at}). Raise "minutes per leg".`);
      step.lastStep = at;
      note(run, `leg ${step.leg} saved at step ${at}; carrying on`);
      save(run);
    }
  }

  async function drive(run) {
    const lv = live.get(run.id);
    if (!lv || run.status !== "queued") return;
    run.status = "running";
    run.startedAt ||= now();
    run.error = null;
    save(run);
    try {
      const sealed = run.steps.find(s => s.name === "snapshot" && s.status === "done");
      if (sealed) await snapshot(sealed.args, sealed.result.digest);
      for (const step of run.steps) {
        if (step.status === "done" || step.status === "skipped") continue;
        if (lv.abort.signal.aborted || run.stopRequested) break;
        step.status = "running";
        step.startedAt = now();
        run.current = step.n;
        save(run);
        try {
          const how = await doStep(run, step);
          step.status = how;
        } catch (e) {
          if (!step.allowFail) { step.status = "failed"; throw e; }
          step.status = "skipped";
          note(run, `${e.message}. This step is optional, so the run carried on.`);
        }
        step.endedAt = now();
        save(run);
        if (step.status === "stopped") break;
      }
      const left = run.steps.some((s) => !["done", "skipped"].includes(s.status));
      run.status = left ? "stopped" : "done";
      const times = run.steps.find((s) => s.stepSeconds?.length)?.stepSeconds;
      if (times) run.info.secondsPerUpdate = [...times].sort((a, b) => a - b)[times.length >> 1]; // for the next estimate
    } catch (e) {
      run.status = lv.abort.signal.aborted ? "stopped" : "failed";
      run.error = run.status === "failed" ? e.message : null;
      run.diagnosis = [
        [/out of memory|OutOfMemory|insufficient memory/i, "Free GPU memory, reduce evaluation batch size or shorten the training window."],
        [/ENOSPC|disk full|no space/i, "Free storage for checkpoints and model exports, then continue."],
        [/No module named|ModuleNotFoundError/i, "Check the training Python environment and installed packages under This PC."],
        [/download|fetch|arriv|safetensors|connection|ssh/i, "Check storage and the rental connection. Continue retries a failed transfer or verification."],
        [/no usable|nothing new|empty|held.back/i, "Check the available training and validation counts, then review dataset filters."],
      ].find(([pattern]) => pattern.test(e.message))?.[1] || "Review the failed step and its log before continuing.";
      note(run, e.message);
    } finally {
      run.stopRequested = false;
      run.endedAt = now();
      run.progress = { ...run.progress, stage: run.status, etaSeconds: null };
      live.delete(run.id);
      for (const hook of finishHooks) { try { await hook(run); } catch (e) { note(run, e.message); log(e.stack || e.message); } }
      save(run);
    }
  }

  // now=false: a training step that can, saves first and then stops. now=true: stop at once (the last save is kept).
  function stop(id, { now: atOnce = false } = {}) {
    const run = load(id);
    if (!run || !ACTIVE.has(run.status)) return { ok: false, reason: "that run is not running" };
    const lv = live.get(id);
    const step = run.steps.find((s) => s.status === "running");
    run.stopRequested = true;
    // on a rented machine the trainer runs there: it has to be told there
    const tell = (argv) => execFile(argv[0], argv.slice(1), { windowsHide: true, timeout: 60_000 }, (err) => { if (err) { note(run, `the machine could not be told to stop: ${err.message}`); save(run); } });
    if (step?.stopCommand && !atOnce) { tell(step.stopCommand); run.status = "stopping"; save(run); return { ok: true, status: run.status, note: step.stopNote || "the machine was told to stop at the next save" }; }
    if (step?.killCommand && atOnce) tell(step.killCommand);
    if (run.status === "queued") {
      const index = pending.indexOf(run);
      if (index >= 0) pending.splice(index, 1);
      run.status = "stopped"; live.delete(id); save(run); return { ok: true, status: "stopped" }; }
    if (!atOnce && step?.stopFile && step.pid) {
      fs.mkdirSync(path.dirname(step.stopFile), { recursive: true });
      fs.writeFileSync(step.stopFile, "stop after the next save", "utf8");
      run.status = "stopping";
      save(run);
      return { ok: true, status: run.status, note: "it will save at the next step and then stop" };
    }
    run.status = "stopping";
    save(run);
    lv?.abort.abort();
    return { ok: true, status: run.status };
  }

  function resume(id) {
    const run = load(id);
    if (!run) return { ok: false, reason: "no such run" };
    if (!["failed", "stopped"].includes(run.status)) return { ok: false, reason: "only a stopped or failed run can be continued" };
    if (run.corpus && list().some(other => other.id !== id && other.corpus === run.corpus && other.lane === run.lane && ACTIVE.has(other.status)))
      return {ok:false, reason:"This corpus already has a job of this kind waiting or running."};
    if (run.info.remote && !run.info.remote.isolated)
      return { ok: false, reason: "This older rental used a shared folder. Verify its files manually before recovery." };
    const check = run.steps.find(s => s.name === "check");
    const fetch = run.steps.find(s => s.name === "fetch");
    if (fetch && check && ["failed", "stopped"].includes(check.status)) {
      fetch.status = "todo";
      note(run, "Verification failed. Downloading this run’s result again.");
    }
    for (const s of run.steps) if (s.status !== "done" && s.status !== "skipped") { s.status = "todo"; s.lastStep = null; }
    run.status = "queued";
    run.scheduled = 0;
    run.error = null;
    run.stopRequested = false;
    note(run, "continued by the owner");
    save(run);
    enqueue(run);
    return { ok: true };
  }

  const commandLineOf = (pid) => new Promise((resolve) => {
    if (process.platform !== "win32") { try { return resolve(fs.readFileSync(`/proc/${pid}/cmdline`, "utf8")); } catch { return resolve(""); } }
    execFile("powershell", ["-NoProfile", "-Command", `(Get-CimInstance Win32_Process -Filter "ProcessId=${Number(pid)}").CommandLine`], { windowsHide: true, timeout: 30_000 }, (err, out) => resolve(err ? "" : String(out)));
  });

  // At start: a run left "running" by a closed program cannot be picked up as it is. A trainer still alive is stopped
  // only when its command line names this run's own folder, so no other program is ever touched.
  async function recover() {
    for (const run of list()) {
      if (!ACTIVE.has(run.status)) continue;
      for (const step of run.steps) {
        if (step.status !== "running") continue;
        if (step.pid && (await commandLineOf(step.pid)).replace(/\\/g, "/").includes(run.id)) await killTree(step.pid);
        step.status = "stopped";
        step.pid = null;
      }
      run.status = "stopped";
      note(run, "the program was closed during this run. Press Continue to carry on from the last save.");
      save(run);
    }
  }

  function get(id, { lines = 200 } = {}) {
    const run = load(id);
    if (!run) return null;
    const step = run.steps.find((s) => s.n === run.current) || run.steps[0];
    return { ...run, folder: dirOf(id), log: step ? readLines(path.join(dirOf(id), step.log), 200_000).slice(-lines) : [] };
  }
  function metrics(id) {
    const run = load(id);
    if (!run) return null;
    const points = readLines(path.join(dirOf(id), "metrics.jsonl"), 8_000_000).map(parseLine).filter(Boolean);
    for (const step of run.steps) if (step.metricsFile) for (const line of readLines(step.metricsFile, 8_000_000)) { const p = pointOf(parseLine(line)); if (p) points.push(p); }
    return points;
  }

  return { calls, queue, root, create, list, get, load, metrics, stop, resume, recover, dirOf, onFinish: (fn) => finishHooks.push(fn), active: () => list().filter((r) => ACTIVE.has(r.status)) };
}
