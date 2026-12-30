// Transparent capacity estimates. Prefer timings from comparable completed jobs.
import os from "node:os";
import fs from "node:fs";
import { paramsOf } from "./plans.mjs";
import { isFull } from "../web/methods.js";

export function simulate(plan, status, estimate, runs, settings) {
  const p = plan.params, info = plan.info, scratch = !!info.parameters;
  const full = isFull(p.technique);
  let billions = info.paramsB || info.parameters / 1e9;
  if (!billions && info.base) {
    try { billions = paramsOf(info.weights || info.base); } catch { return null; }
  }
  if (!billions) return null;
  const history = runs.list().find(r => r.status === "done" && !r.info?.remote &&
    r.info?.secondsPerUpdate && r.info?.base === info.base && r.info?.parameters === info.parameters &&
    ["technique","batch","gradAccum","accum","ctx","maxLen","bits","experts"].every(k => p[k] === r.params[k]));
  const length = p.ctx || p.maxLen;
  const updates = scratch ? p.maxSteps || Math.ceil((p.maxTokens || (status?.usableChars || 0) / 4) / length / p.batch / p.accum) : estimate?.updates;
  const bytes = scratch ? p.precision === "half" || (p.precision === "auto" && billions >= 10) ? 8 : 16 :
    full ? p.optimizer === "adamw8bit" ? 6 : 8 : p.bits === "4" || info.experts === "compact" ? .65 : 2;
  const time = history?.info.secondsPerUpdate || settings.secondsPerUpdate?.[info.family] || null;
  const rounded = n => Math.ceil(n * 10) / 10;
  const disk = fs.statfsSync(settings.dataDir);
  const trialUpdates = 3 * (p.trials || 0);
  return { vram: rounded(billions * bytes + 2 + p.batch * length / 1024 * (.5 + Math.sqrt(billions) * .3)),
    ram: rounded(4 + billions * (p.quant && p.quant !== "off" ? 4 : 2)), availableRam: rounded(os.freemem()/1e9),
    disk: rounded(2 + billions * (scratch ? bytes * 3 : full ? 12 : p.quant && p.quant !== "off" ? 6 : .2) + (status?.usableChars || 0) * 2e-9),
    freeDisk: rounded(disk.bavail * disk.bsize / 1e9), updates, trialUpdates, perUpdate: time, measured: !!history,
    hours: updates && time ? (updates + trialUpdates) * time / 3600 : null };
}
