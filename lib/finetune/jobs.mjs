// TASK-271 Part C and H: the jobs. A job runs planned -> preparing (CPU, no lease) -> queued -> training (ONE gpu.submit of the kind
// `finetune`) -> installing (after the lease ends) -> done, or failed / cancelled with the reason. One training job at a time; others wait
// in `queued`. State lives in <root>\jobs.json (written atomically: tmp + rename). Nothing here starts a process but through the injected spawn.
import nodeFs from "node:fs/promises";
import path from "node:path";
import { runProcess } from "./proc.mjs";
import { normalizeSettings } from "./recipes.mjs";

const W = path.win32;
export const STATES = ["planned", "preparing", "queued", "training", "installing", "done", "failed", "cancelled"];
const RUNNING = new Set(["preparing", "queued", "training", "installing"]);
const FINAL = new Set(["done", "failed", "cancelled"]);
const MIN_FREE_RAM_GB = 6; // the gate rule keeps 4 GiB free

export function createJobs({
  root, fsx = nodeFs, recipes, spawn, killTree = async () => {}, gpuSubmit, gpuCancel = () => false, now = () => Date.now(), ids = () => `${now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
  freeRamGB = () => Infinity, freeVramMiB = () => null, exists = async (p) => Boolean(await fsx.stat(p).catch(() => null)), baseEnv = process.env, ffmpeg = null, log = () => {}, audit = async () => {}, saveEveryMs = 1500, watchMs = 5000, captionHook = null, cleanupRetryMs = 1500,
}) {
  const jobsFile = W.join(root, "jobs.json"), jobsDir = W.join(root, "jobs"), uploadsDir = W.join(root, "uploads");
  let state = null, saving = Promise.resolve(), lastSave = 0, waiters = [], slotBusy = false;
  const live = new Map(); // job id -> { abort: AbortController, gpuJobId, tail: [] }

  // ---------------------------------------------------------------- state file (atomic)
  async function load() {
    if (state) return state;
    try { state = JSON.parse(await fsx.readFile(jobsFile, "utf8")); } catch { state = null; }
    if (!state || typeof state !== "object") state = { jobs: {}, plans: {} };
    state.jobs ||= {}; state.plans ||= {};
    return state;
  }
  async function save({ force = true } = {}) {
    if (!state) return;
    if (!force && now() - lastSave < saveEveryMs) return;
    lastSave = now();
    const text = JSON.stringify(state, null, 1);
    const tmp = `${jobsFile}.tmp-${Math.random().toString(36).slice(2, 8)}`;
    saving = saving.then(async () => { await fsx.mkdir(root, { recursive: true }); await fsx.writeFile(tmp, text, "utf8"); await fsx.rename(tmp, jobsFile); }).catch((e) => log(`jobs.json not saved: ${e.message}`));
    await saving;
  }

  const recOf = (id) => state.jobs[id];
  const L = (id) => { if (!live.has(id)) live.set(id, { abort: new AbortController(), gpuJobId: null, tail: [] }); return live.get(id); };
  function jlog(job, line) { // appended in order, one at a time; the in-memory copy is whole (it stands in only when job.log cannot be read)
    const lv = L(job.id); lv.tail.push(line);
    lv.logChain = (lv.logChain || Promise.resolve()).then(() => fsx.appendFile(W.join(job.dirs.root, "job.log"), `${line}\n`, "utf8")).catch(() => {}); // the log file is best effort
    return lv.logChain;
  }
  async function setState(job, next, extra = {}) {
    job.state = next; job.updatedAt = now(); Object.assign(job, extra);
    if (FINAL.has(next)) job.finishedAt = now();
    await jlog(job, `[${new Date(now()).toISOString()}] state: ${next}${extra.error ? ` (${extra.error})` : ""}`);
    await save();
  }

  // ---------------------------------------------------------------- plans and jobs
  async function storePlan(plan, meta = {}) {
    await load();
    const id = `pl-${ids()}`;
    state.plans[id] = { ...plan, id, createdAt: now(), ...meta };
    const keys = Object.keys(state.plans);
    if (keys.length > 40) for (const k of keys.slice(0, keys.length - 40)) delete state.plans[k];
    await save();
    return state.plans[id];
  }
  async function getPlan(id) { await load(); return state.plans[id] || null; }

  const insideUploads = (p) => { const n = W.resolve(String(p || "")).toLowerCase(), u = W.resolve(uploadsDir).toLowerCase() + "\\"; return n.startsWith(u); };

  async function createJob(planJob, { planId, name, trigger, settings = {}, batch = null, concept = "auto", focus = "" }) {
    const recipe = recipes.get(planJob.recipe);
    if (!recipe) throw new Error(`no recipe ${planJob.recipe}`);
    for (const it of planJob.items) if (!insideUploads(it.path) || (it.caption && !insideUploads(it.caption))) throw new Error(`a file is outside the uploads folder: ${it.name}`);
    const id = `ft-${ids()}`;
    const dir = W.join(jobsDir, id);
    const merged = normalizeSettings(recipe, settings, planJob.settings || {});
    const job = {
      id, planId, batch, concept, focus, name, trigger, kind: planJob.kind, recipeId: planJob.recipe, model: planJob.model, data: { items: planJob.items, summary: planJob.summary }, settings: merged,
      dirs: { root: dir, data: W.join(dir, "data"), work: W.join(dir, "work"), out: W.join(dir, "out") }, state: "planned", progress: { pct: 0, stage: "planned" }, error: null, result: null,
      estimate: planJob.estimate, sentence: planJob.sentence, createdAt: now(), updatedAt: now(), startedAt: null, finishedAt: null,
    };
    for (const d of Object.values(job.dirs)) await fsx.mkdir(d, { recursive: true });
    state.jobs[id] = job;
    await jlog(job, `[${new Date(now()).toISOString()}] planned: ${planJob.sentence}`);
    await save();
    return job;
  }

  async function startPlan(planId, { settings = {} } = {}) {
    await load();
    const plan = state.plans[planId];
    if (!plan) throw new Error("no such plan: make a plan first");
    if (!plan.ok || !plan.startable) throw new Error(plan.reason || "that plan cannot be started");
    const started = [];
    // the plan's jobs (one per folder and kind; the router made every name and trigger word unique) train one after another IN THE ORDER SHOWN; an unticked job is not made
    let before = null, captionedBefore = null;
    for (const pj of plan.jobs.filter((j) => j.enabled !== false)) {
      const job = await createJob(pj, { planId, name: pj.name || plan.name, trigger: pj.trigger || plan.trigger, batch: plan.batch || null, concept: pj.concept || plan.concept || "auto", focus: pj.focus ?? plan.focus ?? "", settings: settings && typeof settings[pj.kind] === "object" ? settings[pj.kind] : settings });
      started.push(job);
      const lv = L(job.id);
      lv.reached = new Promise((r) => { lv.reach = r; }); // resolves when this job holds the slot or has ended
      lv.after = before; before = lv.reached;
      lv.captioned = new Promise((r) => { lv.markCaptioned = r; }); // resolves when this job's caption step is over (or it ended)
      lv.captionAfter = captionedBefore; captionedBefore = lv.captioned; // captions run in the order shown too, so the first job is ready first
    }
    // the helper needs the chat model on the card and training takes the card: no job of the plan asks for the GPU until every job's
    // captions are done (refuter F2: a later folder's run would otherwise race the first job's lease)
    const allCaptioned = Promise.all(started.map((j) => L(j.id).captioned));
    for (const j of started) { const lv = L(j.id); lv.planCaptioned = allCaptioned; lv.done = drive(j.id); }
    return started.map(view);
  }

  const view = (job) => { const { dirs, ...rest } = job; return { ...rest, folder: dirs.root }; };
  async function list() { await load(); return Object.values(state.jobs).sort((a, b) => b.createdAt - a.createdAt).map(view); }
  // the WHOLE log (27-Nov, the owner's rule NEVER TRUNCATE: it was the last 200 lines): job.log once every line written so far is in it, else the in-memory copy
  async function tailOf(job) {
    const lv = L(job.id);
    await lv.logChain;
    try { return (await fsx.readFile(W.join(job.dirs.root, "job.log"), "utf8")).split(/\r?\n/).filter(Boolean); } catch { return [...lv.tail]; }
  }
  async function get(id) { await load(); const job = state.jobs[id]; return job ? { ...view(job), log: await tailOf(job) } : null; }

  // ---------------------------------------------------------------- steps (preparing and installing)
  async function runSteps(job, steps, label, signal) {
    let done = 0;
    for (const step of steps) {
      if (signal.aborted) throw new Error("cancelled");
      if (step.type === "mkdir") {
        if (step.refuseIfExists && (await exists(step.path))) throw new Error(`${step.path} already exists: nothing in it was touched (rename the job and train again)`);
        await fsx.mkdir(step.path, { recursive: true });
      } else if (step.type === "refuse-if-exists") {
        for (const p of step.paths || []) if (await exists(p)) throw new Error(`${p} already exists: nothing in it was touched (rename the job and train again)`);
      }
      else if (step.type === "write") { await fsx.mkdir(W.dirname(step.path), { recursive: true }); await fsx.writeFile(step.path, step.text, "utf8"); }
      else if (step.type === "copy") {
        await fsx.mkdir(W.dirname(step.to), { recursive: true });
        if (step.refuseIfExists && (await exists(step.to))) throw new Error(`${W.basename(step.to)} already exists in ${W.dirname(step.to)}: nothing was overwritten (rename the job and train again)`);
        await fsx.copyFile(step.from, step.to);
      } else if (step.type === "remove-saves") { // the trainer's in-between saves, once the final is installed: one folder inside this job, names matching the recipe's exact pattern, regular files only
        const dir = W.resolve(String(step.dir || "")), inside = W.resolve(job.dirs.root).toLowerCase() + W.sep;
        if (!dir.toLowerCase().startsWith(inside)) await jlog(job, `[${label}] refused to tidy ${dir}: not inside this job's folder`);
        else {
          const re = new RegExp(String(step.match || "^$"));
          let n = 0, bytes = 0;
          for (const name of await fsx.readdir(dir).catch(() => [])) {
            if (!re.test(name)) continue;
            const full = W.join(dir, name), st = await fsx.stat(full).catch(() => null);
            if (!st?.isFile()) continue;
            try { await fsx.unlink(full); n++; bytes += st.size; } catch (e) { await jlog(job, `[${label}] could not remove ${name} (${e.code || e.message})`); }
          }
          if (n) await jlog(job, `[${label}] removed ${n} in-between save${n === 1 ? "" : "s"} (${(bytes / 1e9).toFixed(1)} GB); the final is in place`);
        }
      } else if (step.type === "onetrainer-config") {
        const preset = JSON.parse((await fsx.readFile(step.preset, "utf8")).replace(/^﻿/, ""));
        await fsx.mkdir(W.dirname(step.out), { recursive: true });
        await fsx.writeFile(step.out, JSON.stringify({ ...preset, ...step.overlay }, null, 1), "utf8");
      } else if (step.type === "spawn") {
        await jlog(job, `[${label}] ${step.label || step.exe}`);
        const r = await runProcess({ spawn, cmd: step, baseEnv, signal, killTree, onLine: (line) => { void jlog(job, line); } });
        if (r.code !== 0 && !step.allowFail) throw new Error(`${step.label || "a step"} failed (exit ${r.code}${r.error ? `: ${r.error}` : ""})`);
        if (r.code !== 0) await jlog(job, `[${label}] ${step.label || "a step"} did not finish (exit ${r.code}); carrying on`);
      } else throw new Error(`unknown step ${step.type}`);
      done++;
      job.progress = { ...job.progress, stage: label, pct: Math.round((100 * done) / steps.length), step: done, total: steps.length };
      await save({ force: false });
    }
  }

  // ---------------------------------------------------------------- scratch a recipe wants gone when its GPU part ends (the Krea 2
  // training copy, ~26 GB; owner 26-Nov). Only the recipe's exact paths, only regular files, only inside this job's own folder; a file
  // a dying trainer still holds gets a few tries. Run before the slot is released (so the next job's copy never sits beside it) and
  // again on every ending and at agent start (both find nothing left after a clean run).
  async function removeScratch(job, recipe) {
    const list = recipe && typeof recipe.cleanup === "function" ? recipe.cleanup(job) : [];
    if (!list.length || !job.dirs?.root) return;
    const inside = W.resolve(job.dirs.root).toLowerCase() + W.sep;
    for (const p of list) {
      const full = W.resolve(String(p || ""));
      if (!full.toLowerCase().startsWith(inside)) { await jlog(job, `[cleanup] refused ${full}: not inside this job's folder`); continue; }
      const st = await fsx.stat(full).catch(() => null);
      if (!st) continue;
      if (!st.isFile()) { await jlog(job, `[cleanup] refused ${W.basename(full)}: not a file`); continue; }
      let err = null;
      for (let t = 0; t < 3; t++) {
        try { await fsx.unlink(full); err = null; break; } catch (e) { err = e; if (t < 2) await new Promise((r) => setTimeout(r, cleanupRetryMs)); }
      }
      await jlog(job, err ? `[cleanup] could not remove ${W.basename(full)} (${err.code || err.message}); delete it by hand: ${full}` : `[cleanup] removed ${W.basename(full)} (${(st.size / 1e9).toFixed(1)} GB)`);
    }
  }

  // ---------------------------------------------------------------- what the install would create: never over something already there
  const targetsOf = (job, recipe) => { try { return (typeof recipe?.targets === "function" ? recipe.targets(job) : recipe?.results ? recipe.results(job).files : []) || []; } catch { return []; } };
  async function refuseTargets(job, recipe) {
    const taken = [];
    for (const t of targetsOf(job, recipe)) if (t && (await exists(t))) taken.push(t);
    if (taken.length) throw new Error(`${taken.map((t) => W.basename(t)).join(" and ")} already exist${taken.length === 1 ? "s" : ""} in ${W.dirname(taken[0])}: nothing was overwritten. Rename the job and start it again${job.state === "installing" ? ` (what was trained is kept in the job folder ${job.dirs.root})` : ""}.`);
  }

  // ---------------------------------------------------------------- the slot (one training job at a time)
  const acquireSlot = (id, signal) => new Promise((resolve, reject) => {
    if (signal.aborted) return reject(new Error("cancelled"));
    if (!slotBusy) { slotBusy = true; return resolve(); }
    const w = { id, go: () => { slotBusy = true; resolve(); }, fail: reject };
    waiters.push(w);
    signal.addEventListener("abort", () => { const i = waiters.indexOf(w); if (i >= 0) { waiters.splice(i, 1); reject(new Error("cancelled")); } }, { once: true }); // a cancel while waiting leaves the line at once
  });
  const releaseSlot = () => { slotBusy = false; const next = waiters.shift(); if (next) next.go(); };

  // ---------------------------------------------------------------- the pipeline of one job
  async function drive(id) {
    const job = recOf(id), lv = L(id), recipe = recipes.get(job.recipeId);
    let holding = false;
    try {
      job.startedAt = now();
      await setState(job, "preparing");
      await refuseTargets(job, recipe); // a result of that name is already installed: said now, not after hours of training (refuter F6)
      if (captionHook && (job.kind === "image" || job.kind === "video")) { // the caption helper looks BEFORE the training lease (the chat model must be on the card)
        const missing = job.data.items.filter((i) => !(typeof i.captionText === "string" ? i.captionText.trim() : i.caption)).length;
        if (missing) {
          if (lv.captionAfter) await Promise.race([lv.captionAfter, new Promise((r) => lv.abort.signal.addEventListener("abort", r, { once: true }))]); // the job before it in the plan captions first
          job.progress = { pct: 0, stage: `captioning ${missing} file${missing === 1 ? "" : "s"} with the helper first, then training` };
          await jlog(job, `[captions] ${job.progress.stage}`);
          const got = await captionHook(job, lv.abort.signal).catch((e) => { void jlog(job, `[captions] the helper could not run: ${e.message}; those files train with the trigger word only`); return null; });
          if (got) for (const it of job.data.items) { const g = got[it.rel || it.name]; if (g) { it.captionText = g.text; it.captionSource = g.source; } }
          if (lv.abort.signal.aborted) throw new Error("cancelled");
        }
      }
      lv.markCaptioned?.();
      const steps = await recipe.prepare(job, { exists, now });
      await runSteps(job, steps, "preparing", lv.abort.signal);
      if (lv.abort.signal.aborted) throw new Error("cancelled");
      await setState(job, "queued", { progress: { pct: 0, stage: "waiting for the GPU" } });
      if (lv.after) await Promise.race([lv.after, new Promise((r) => lv.abort.signal.addEventListener("abort", r, { once: true }))]); // the job before it in the plan has the slot first
      if (lv.planCaptioned) await Promise.race([lv.planCaptioned, new Promise((r) => lv.abort.signal.addEventListener("abort", r, { once: true }))]); // every job of the plan has its captions first
      await acquireSlot(id, lv.abort.signal);
      lv.reach?.();
      holding = true;
      if (lv.abort.signal.aborted) throw new Error("cancelled");
      lv.gpuReady = true; // only now may the lease build the spec (gpuSpec refuses anything else)
      const submitted = gpuSubmit(gpuSpec(id));
      lv.gpuJobId = submitted.id;
      try { await submitted.promise; } finally { await removeScratch(job, recipe).catch(() => {}); }
      holding = false; releaseSlot();
      await setState(job, "installing", { progress: { pct: 100, stage: "installing the result" } });
      await refuseTargets(job, recipe); // again, for every file before the first copy (a Wan pair never half-installs); the trained files stay in the job's out folder
      const steps2 = await recipe.install(job, { exists, now });
      await runSteps(job, steps2, "installing", lv.abort.signal);
      const res = recipe.results ? recipe.results(job) : { files: [], howToUse: "" };
      await setState(job, "done", { result: res, progress: { pct: 100, stage: "done" } });
      await audit("finetune-done", { id, name: job.name, kind: job.kind });
    } catch (e) {
      if (holding) { holding = false; releaseSlot(); }
      const cancelled = lv.cancelRequested === true;
      const reason = lv.stopReason || String(e?.message || e);
      await setState(job, cancelled && !lv.stopReason ? "cancelled" : "failed", { error: cancelled && !lv.stopReason ? "cancelled; what was saved so far is kept in the work folder" : reason });
      await audit("finetune-ended", { id, state: job.state });
    } finally { lv.gpuReady = false; lv.markCaptioned?.(); await removeScratch(job, recipe).catch(() => {}); lv.reach?.(); }
  }

  // The GPU job kind `finetune`: built from a job id only (the client never passes a script or argv)
  function gpuSpec(id) {
    if (!state) throw new Error("the finetune jobs are not loaded yet");
    const job = recOf(String(id || ""));
    if (!job) throw new Error("no such finetune job");
    const lv = L(job.id);
    if (job.state !== "queued" || !lv.gpuReady) throw new Error("that job is not waiting for the GPU");
    lv.gpuReady = false; // one spec per readiness: a second build for the same job (refuter F7: a POST of the kind while the lease unloads) is refused
    const recipe = recipes.get(job.recipeId);
    const maxMinutes = Math.max(1, Math.min(720, recipe.maxMinutes || 60));
    let ran = false;
    return {
      kind: "finetune", label: `finetune: ${job.name}`, needMiB: recipe.vramFor ? recipe.vramFor(job.model, job.settings) : 24000, needConfident: false, maxMs: maxMinutes * 60_000,
      run: async (ctx) => {
        if (ran || job.state !== "queued") throw new Error("that job is not waiting for the GPU"); // runs once, and only for a job still waiting
        ran = true;
        if (lv.abort.signal.aborted) throw new Error("cancelled");
        const need = recipe.ramGB || 0, free = freeRamGB();
        if (free < need) throw new Error(`not enough free RAM to start: this needs about ${need} GB free and ${Math.round(free * 10) / 10} GB is free`);
        await setState(job, "training", { progress: { pct: 0, stage: "starting" } });
        const cmds = await recipe.commands(job, { exists, now, freeVramMiB: await freeVramMiB() });
        const total = cmds.reduce((n, c) => n + (c.weight || 1), 0);
        const ac = new AbortController();
        const onAbort = () => ac.abort(); lv.abort.signal.addEventListener("abort", onAbort); ctx.signal?.addEventListener("abort", onAbort);
        if (lv.abort.signal.aborted || ctx.signal?.aborted) ac.abort(); // a cancel that arrived while the commands were being built
        const dog = setInterval(() => { if (freeRamGB() < MIN_FREE_RAM_GB) { lv.stopReason = `stopped: free RAM fell under ${MIN_FREE_RAM_GB} GB`; ac.abort(); } }, watchMs);
        dog.unref?.();
        let doneW = 0, lastLine = "";
        try {
          for (const [i, cmd] of cmds.entries()) {
            const st = {}, t0 = now();
            await jlog(job, `[${cmd.label}] ${cmd.exe} ${cmd.args.join(" ")}`);
            const r = await runProcess({
              spawn, cmd, baseEnv, signal: ac.signal, killTree, track: (child, info) => ctx.track?.(child, info),
              onLine: (line) => {
                lastLine = line; void jlog(job, line);
                const p = recipe.parse(line, cmd, st);
                if (!p) return;
                const frac = Number.isFinite(p.frac) ? p.frac : 0;
                const pct = Math.max(0, Math.min(99, Math.round((100 * (doneW + (cmd.weight || 1) * frac)) / total)));
                let eta = p.etaS ?? null;
                if (eta == null && p.step >= 10 && p.total) eta = Math.round(((now() - t0) / 1000 / p.step) * (p.total - p.step)); // the estimate comes from the first 10 steps
                const was = job.progress?.i === i + 1 ? job.progress : {}; // a new command starts its own count (no "240/240" from the last one while the next loads)
                job.progress = { pct: Math.max(job.progress?.pct || 0, pct), stage: p.stage || cmd.label, command: cmd.label, i: i + 1, n: cmds.length, step: p.step ?? was.step, total: p.total ?? was.total, loss: p.loss ?? was.loss, etaS: eta ?? (p.step == null ? was.etaS ?? null : null) };
                ctx.progress(job.progress.pct, `${cmd.label}${p.step != null && p.total ? ` ${p.step}/${p.total}` : ""}${p.loss != null ? ` loss ${p.loss}` : ""}`);
                void save({ force: false });
              },
            });
            if (ac.signal.aborted) throw new Error(lv.stopReason || "cancelled");
            if (r.code !== 0) throw new Error(`${cmd.label} failed (exit ${r.code}${r.error ? `: ${r.error}` : ""})`);
            doneW += cmd.weight || 1;
          }
        } finally { clearInterval(dog); lv.abort.signal.removeEventListener("abort", onAbort); }
        return { job: job.id, commands: cmds.length, last: lastLine }; // the last line whole (it was cut to 300 characters)
      },
    };
  }

  async function cancel(id) {
    await load();
    const job = recOf(id);
    if (!job) return { ok: false, reason: "no such job" };
    if (FINAL.has(job.state)) return { ok: false, reason: `the job is already ${job.state}` };
    const lv = L(id);
    lv.cancelRequested = true;
    if (job.state === "planned") { await setState(job, "cancelled", { error: "cancelled before it started" }); return { ok: true, state: job.state }; }
    if (job.state === "queued" && !lv.gpuJobId) { lv.abort.abort(); await lv.done; return { ok: true, state: job.state }; } // waiting for the slot: the pipeline's own catch records "cancelled"
    lv.abort.abort();
    if (lv.gpuJobId) gpuCancel(lv.gpuJobId); // the lease aborts the run: the PID tree is killed
    return { ok: true, state: job.state, note: "stopping; what was saved so far stays in the work folder" };
  }

  // On agent start: a job left in preparing/queued/training/installing cannot continue (no auto-resume in v1)
  async function recover() {
    await load();
    let n = 0;
    for (const job of Object.values(state.jobs)) {
      if (!RUNNING.has(job.state)) continue;
      job.state = "failed"; job.error = "the agent restarted during this job"; job.finishedAt = now(); job.updatedAt = now(); n++;
      let recipe = null; try { recipe = recipes.get(job.recipeId); } catch {}
      await removeScratch(job, recipe).catch(() => {}); // a training copy left by the run the restart cut short
    }
    if (n) await save();
    return n;
  }

  return { load, storePlan, getPlan, startPlan, list, get, cancel, recover, gpuSpec, createJob, insideUploads, paths: { jobsFile, jobsDir, uploadsDir }, _state: () => state, busy: () => slotBusy, drive };
}
