// Runs the Finetuner (lib/finetune, copied from the studio) inside this program. The library takes everything it needs from
// outside (card, ffmpeg, captions), so the files in lib/finetune stay as they are in the studio and can be compared with them.
import os from "node:os";
import path from "node:path";
import { spawn, execFile } from "node:child_process";
import { createWriteStream } from "node:fs";
import { createFinetune } from "../lib/finetune/index.mjs";
import { recipeEnv } from "./settings.mjs";

export const killTree = (pid) => new Promise((resolve) => {
  if (!pid) return resolve();
  if (process.platform !== "win32") { try { process.kill(pid, "SIGKILL"); } catch { /* gone */ } return resolve(); }
  execFile("taskkill", ["/PID", String(pid), "/T", "/F"], { windowsHide: true }, () => resolve());
});

export function createFinetuneHost({ settings, gpu, media, log = () => {} }) {
  const root = path.join(settings.dataDir, "finetune");
  const env = {
    ...recipeEnv(settings),
    AGENT_FINETUNE_ROOT: root,
    AGENT_FINETUNE_MANIFEST: settings.manifest || path.join(settings.dataDir, "no-manifest.json"),
    AGENT_FINETUNE_SOURCES: settings.sources || path.join(settings.dataDir, "no-sources.json"),
    AGENT_RESTIC_EXE: settings.restic.exe || path.join(settings.dataDir, "not-set-up", "restic"),
    AGENT_RESTIC_REPO: settings.restic.repo || "not-set-up",
    AGENT_RESTIC_PASSWORD_FILE: settings.restic.passwordFile || path.join(settings.dataDir, "not-set-up", "password"),
    AGENT_FINETUNE_DISK_FLOOR_GB: process.env.AGENT_FINETUNE_DISK_FLOOR_GB || "",
  };
  return createFinetune({
    env, roots: settings.modelRoots, spawn, killTree, createWriteStream,
    gpuSubmit: (spec) => gpu.submit(spec), gpuCancel: (id) => gpu.cancel(id),
    ffmpegExe: settings.ffmpeg, probeSeconds: media.probeSeconds, see: media.see, canSee: media.canSee,
    pictureUrl: media.pictureUrl, frameUrls: media.frameUrls, thumb: media.thumb,
    freeRamGB: () => os.freemem() / 1024 ** 3, freeVramMiB: async () => (await gpu.memory())?.freeMiB ?? null,
    log: (m) => log(`[finetune] ${m}`),
  });
}
