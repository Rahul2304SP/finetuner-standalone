// TASK-271: wires the Finetuner together for agent.mjs (one call) with the real fs and the agent's own spawn, lease and tree-kill.
// Everything is injectable so the tests build the same thing from fixtures. Nothing here starts at import time.
import os from "node:os";
import path from "node:path";
import nodeFs from "node:fs/promises";
import { createRegistry } from "./registry.mjs";
import { createRecipes } from "./recipes.mjs";
import { createJobs } from "./jobs.mjs";
import { createUploads } from "./uploads.mjs";
import { createPull, DEFAULT_FLOOR_GB } from "./pull.mjs";
import { createFinetuneRoutes } from "./routes.mjs";
import { createCaptioner } from "./captioner.mjs";
import { DEFAULT_CAPS } from "./router.mjs";

const W = path.win32;
export const DEFAULT_ROOT = "data/finetune";
export const DEFAULT_MANIFEST = "data/trainable-manifest.json";
export const DEFAULT_SOURCES = "data/trainable-sources.json";

export function createFinetune({
  env = process.env, roots, fsx = nodeFs, spawn, killTree = async () => {}, gpuSubmit, gpuCancel = () => false, createWriteStream, ffmpegExe = null, probeSeconds = null,
  audit = async () => {}, log = () => {}, see = null, canSee = null, pictureUrl = null, frameUrls = null, thumb = null, freeRamGB = () => os.freemem() / 1024 ** 3, freeVramMiB = async () => null, freeDiskGB = null, now = () => Date.now(), minBytes = undefined,
  captionWaitMs = 30 * 60_000, captionPollMs = 2000,
}) {
  const e = (k, d) => (env[k] && String(env[k]).trim()) || d;
  const root = e("AGENT_FINETUNE_ROOT", DEFAULT_ROOT);
  const manifestPath = e("AGENT_FINETUNE_MANIFEST", DEFAULT_MANIFEST), sourcesPath = e("AGENT_FINETUNE_SOURCES", DEFAULT_SOURCES);
  const home = env.USERPROFILE || os.homedir();
  const recipes = createRecipes({ env, roots: { ...roots, ffmpeg: ffmpegExe } });
  const readManifest = async () => { try { return JSON.parse((await fsx.readFile(manifestPath, "utf8")).replace(new RegExp("^" + String.fromCharCode(0xFEFF)), "")); } catch { return null; } }; // the byte-order mark is built from its code (no backslash-u escape: TASK-261's new-line scan)
  const disk = freeDiskGB || (async (p) => { const s = await fsx.statfs(W.parse(String(p)).root || "."); return (Number(s.bavail) * Number(s.bsize)) / 1e9; });
  const floorGB = Number(env.AGENT_FINETUNE_DISK_FLOOR_GB) > 0 ? Number(env.AGENT_FINETUNE_DISK_FLOOR_GB) : DEFAULT_FLOOR_GB;
  const pull = createPull({
    root, fsx, spawn, killTree, manifest: readManifest, resticExe: e("AGENT_RESTIC_EXE", W.join(home, "Tools", "restic", "restic.exe")), repo: e("AGENT_RESTIC_REPO", "not-configured"),
    passFile: e("AGENT_RESTIC_PASSWORD_FILE", W.join(home, ".restic", "repository.pass")), freeDiskGB: disk, floorGB, modelRoots: Object.values(roots).filter(Boolean), now, log, audit,
  });
  const registry = createRegistry({ fsx, roots, manifestPath, sourcesPath, pulls: () => pull.loadPulls(), recipes, env, now, log, ...(minBytes ? { minBytes } : {}) });
  const noSight = { ok: false, reason: "no model here can look at pictures" };
  const captioner = createCaptioner({ uploadsDir: W.join(root, "uploads"), fsx, see: see || (async () => { throw new Error("no model here can look at pictures"); }), canSee: canSee || (() => noSight), pictureUrl, frameUrls, thumb, audit, now, log });
  // before the training lease: files with no caption are captioned by the helper first (a file the helper cannot or will not caption trains with the trigger word only).
  // The jobs of a plan start together, and the helper runs one at a time: each job's run waits its turn here, and waits out a run the owner
  // started by hand (refuter F2, 27-Nov: the second folder's run was refused "one at a time" and its files trained on "photo of sea" with no word).
  // When it still cannot run, the reason is thrown, so the job's log says so.
  let captionTurn = Promise.resolve();
  const captionOnce = async (job, signal) => {
    const names = job.data.items.filter((i) => !(typeof i.captionText === "string" ? i.captionText.trim() : i.caption)).map((i) => i.rel || i.name);
    if (!names.length || !job.batch) return null;
    let r = null;
    for (const t0 = now(); ;) {
      if (signal.aborted) return null;
      r = await captioner.run({ batch: job.batch, concept: job.concept, trigger: job.trigger, focus: job.focus, only: names });
      if (r.ok || !r.busy || now() - t0 > captionWaitMs) break;
      await new Promise((res) => setTimeout(res, captionPollMs));
    }
    if (!r.ok) throw new Error(r.busy ? "another caption run was still going after waiting" : r.reason || "the helper could not start");
    const stop = () => captioner.cancel(job.batch); signal.addEventListener("abort", stop, { once: true });
    try { await r.promise; } finally { signal.removeEventListener("abort", stop); }
    return captioner.finalFor(job.batch);
  };
  const captionHook = (job, signal) => { const mine = captionTurn.then(() => captionOnce(job, signal)); captionTurn = mine.catch(() => {}); return mine; };
  const jobs = createJobs({ root, fsx, recipes, spawn, killTree, gpuSubmit, gpuCancel, now, freeRamGB, freeVramMiB, ffmpeg: ffmpegExe, log, audit, captionHook });
  const uploads = createUploads({ root, fsx, createWriteStream, caps: DEFAULT_CAPS, now, probeSeconds });
  const routes = createFinetuneRoutes({ registry, jobs, uploads, pull, recipes, captioner, readFile: (f) => fsx.readFile(f, "utf8"), caps: DEFAULT_CAPS, now });
  return {
    root, registry, recipes, jobs, uploads, pull, routes, captioner,
    handle: routes.handle,
    gpuSpec: (params = {}) => jobs.gpuSpec(String(params.job || "")), // the GPU job kind `finetune`: a job id only
    recover: async () => { await jobs.load(); return jobs.recover(); },
  };
}
