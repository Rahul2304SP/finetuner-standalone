// The one door to the graphics card. Nothing else in the program knows where the card comes from.
//   direct : this PC's card, used as it is. One job at a time, and only when the card is nearly empty.
//   studio : the card is shared with the studio (Studio). A "holder" job is queued in the studio; while it runs, the studio
//            keeps its own models off the card and our job runs here. The studio lends it for 240 minutes at most.
//   auto   : studio when the studio answers, else direct.
// A job is { kind, label, needMiB, maxMs, run(ctx) } and ctx is { signal, progress(pct, text), track(child, info) },
// the same shape the Finetuner's own jobs already use.
import fs from "node:fs/promises";
import path from "node:path";
import { execFile } from "node:child_process";

export const STUDIO_MAX_MINUTES = 240;
const sleep = (ms, signal) => new Promise((resolve) => {
  const t = setTimeout(done, ms);
  function done() { clearTimeout(t); signal?.removeEventListener("abort", done); resolve(); }
  signal?.addEventListener("abort", done, { once: true });
});

export function cardMemory({ run = execFile } = {}) {
  return new Promise((resolve) => {
    run("nvidia-smi", ["--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"], { windowsHide: true, timeout: 15_000 }, (err, stdout) => {
      if (err) return resolve(null);
      const lines = String(stdout).trim().split(/\r?\n/); // one line per card
      const [name, used, total, utilisation, temperature, watts] = lines[0].split(",").map((x) => x.trim());
      if (!Number.isFinite(Number(used))) return resolve(null);
      const value = n => Number.isFinite(Number(n)) ? Number(n) : null;
      resolve({ name, utilisation: value(utilisation), temperature: value(temperature), watts: value(watts), usedMiB: Number(used), totalMiB: Number(total), freeMiB: Number(total) - Number(used), cards: lines.length });
    });
  });
}

export function createGpu({ settings, dataDir = settings.dataDir, fetchFn = fetch, memory = cardMemory, log = () => {}, pollMs = 3000, now = () => Date.now() }) {
  const jobs = new Map(); // id -> { id, label, status, abort, mode }
  let line = Promise.resolve(), n = 0;
  const cfg = settings.gpu;

  const api = async (p, opts = {}) => {
    const r = await fetchFn(`${cfg.studioUrl}${p}`, { signal: AbortSignal.timeout(opts.timeoutMs || 30_000), ...opts });
    const body = await r.json().catch(() => ({}));
    return { ok: r.ok, status: r.status, body };
  };
  async function studioUp() { try { return (await api("/api/gpu", { timeoutMs: 8000 })).ok; } catch { return false; } }
  async function modeNow() { return cfg.mode === "auto" ? ((await studioUp()) ? "studio" : "direct") : cfg.mode; }

  async function state() {
    const [mode, mem] = await Promise.all([modeNow(), memory()]);
    return { configured: cfg.mode, mode, card: mem, jobs: [...jobs.values()].map(({ abort, ...j }) => j) };
  }

  // ---------------------------------------------------------------- direct
  async function runDirect(job, spec) {
    const mem = await memory();
    if (!mem) throw new Error("no NVIDIA graphics card could be read on this PC (nvidia-smi did not answer)");
    if (mem.usedMiB > cfg.busyAboveMiB) throw new Error(`the graphics card is in use (${mem.usedMiB} MiB taken); close what is using it and start again`);
    job.status = "running";
    const timer = spec.maxMs ? setTimeout(() => job.abort.abort(), spec.maxMs) : null;
    try { return await spec.run(ctxOf(job)); } finally { clearTimeout(timer); }
  }

  // ---------------------------------------------------------------- studio
  async function runStudio(job, spec) {
    const ops = await api("/api/ops").catch(() => null);
    if (ops?.ok && ops.body?.board?.stopped) throw new Error("the studio's stop-everything is pressed: release it in the studio first");
    const leaseDir = path.join(dataDir, "leases");
    await fs.mkdir(leaseDir, { recursive: true });
    const flag = path.join(leaseDir, `${job.id}.flag`);
    await fs.rm(flag, { force: true });
    const minutes = Math.max(1, Math.min(STUDIO_MAX_MINUTES, Math.ceil((spec.maxMs || 60 * 60_000) / 60_000) + 2));
    const needMiB = Math.min(30_000, Math.max(1000, spec.needMiB || 16_000));
    const sub = await api("/api/gpu/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: "lab_python", params: { script: cfg.holdScript, args: [flag, String(minutes * 60 - 60)], needMiB, maxMinutes: minutes } }) });
    const holder = sub.body?.job?.id;
    if (!holder) throw new Error(`the studio did not lend the card: ${sub.body?.response || `answer ${sub.status}`}`);
    job.studioJob = holder;
    const statusOfHolder = async () => (await api(`/api/gpu/jobs/${holder}`).catch(() => null))?.body?.job?.status || null;
    try {
      job.status = "waiting for the studio";
      for (;;) {
        if (job.abort.signal.aborted) throw new Error("cancelled");
        const st = await statusOfHolder();
        if (st === "running") { const mem = await memory(); if (!mem || mem.usedMiB <= cfg.busyAboveMiB) break; }
        else if (["done", "failed", "cancelled", "error"].includes(st)) throw new Error(`the studio's holder job ended before the card was ours (${st})`);
        await sleep(pollMs, job.abort.signal);
      }
      job.status = "running";
      let blind = 0, over = false;
      const watch = (async () => {
        while (!over && !job.abort.signal.aborted) {
          await sleep(pollMs, job.abort.signal);
          if (over) return;
          const st = await statusOfHolder();
          blind = st === "running" ? 0 : st ? 99 : blind + 1;
          if (!over && blind >= 10) { job.lost = `the studio took the card back (${st || "it stopped answering"})`; job.abort.abort(); }
        }
      })();
      try {
        const out = await spec.run(ctxOf(job));
        if (job.lost) throw new Error(job.lost);
        return out;
      } catch (e) { throw job.lost ? new Error(job.lost) : e; } finally { over = true; void watch; }
    } finally {
      await fs.writeFile(flag, "release").catch(() => {});
      if (job.abort.signal.aborted && !job.lost) await api(`/api/gpu/jobs/${holder}/cancel`, { method: "POST" }).catch(() => {});
    }
  }

  const ctxOf = (job) => ({
    signal: job.abort.signal,
    progress: (pct, text) => { job.pct = pct; job.text = text; },
    track: (child) => { job.pid = child?.pid || null; },
  });

  // -> { id, promise }. Jobs of this program run one after another in the order submitted.
  function submit(spec) {
    const job = { id: `gpu-${now().toString(36)}-${++n}`, label: spec.label || spec.kind, status: "queued", abort: new AbortController(), mode: null };
    jobs.set(job.id, job);
    const promise = line.then(async () => {
      if (job.abort.signal.aborted) throw new Error("cancelled");
      job.mode = await modeNow();
      try { return await (job.mode === "studio" ? runStudio(job, spec) : runDirect(job, spec)); }
      catch (e) { log(`gpu job ${job.id} (${job.label}) ended: ${e.message}`); throw e; }
    }).finally(() => jobs.delete(job.id));
    line = promise.catch(() => {});
    return { id: job.id, promise };
  }
  function cancel(id) { const j = jobs.get(id); if (!j) return false; j.abort.abort(); return true; }

  return { submit, cancel, state, studioUp, memory };
}
