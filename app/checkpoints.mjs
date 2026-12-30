// Only offer local training outputs. Never follow links inside a downloaded model.
import fs from "node:fs/promises";
import path from "node:path";
import { saveCopy } from "./library.mjs";

export async function freeBytes(folder) {
  try {
    const { bavail, bsize } = await fs.statfs(folder);
    return bavail * bsize;
  } catch { return null; }
}

async function sizeOf(file) {
  const stat = await fs.lstat(file);
  if (stat.isFile()) return stat.size;
  if (!stat.isDirectory()) return null;
  let total = 0;
  for (const name of await fs.readdir(file)) {
    const size = await sizeOf(path.join(file, name));
    if (size === null) return null;
    total += size;
  }
  return total;
}

async function inventory(folder) {
  const items = [];
  async function visit(dir, nested) {
    const entries = await fs.readdir(dir, { withFileTypes: true });
    for (const e of entries) {
      const file = path.join(dir, e.name);
      if (nested) {
        if (!e.isDirectory() || !/^checkpoint-\d+$/.test(e.name)) continue;
      } else if (e.isDirectory()) {
        if (e.name === "checkpoints") { await visit(file, true); continue; }
        if (!/^(best|full|adapter|ckpt-\d+)$/.test(e.name)) continue;
      } else if (!e.isFile() || !/^[\w.-]+\.gguf$/i.test(e.name)) continue;
      const bytes = await sizeOf(file);
      if (bytes) items.push({ name: e.name, bytes, file });
    }
  }
  const root = path.join(folder, "model");
  const stat = await fs.lstat(root).catch(e => {
    if (e.code !== "ENOENT") throw e;
  });
  if (stat?.isDirectory()) await visit(root, false);
  return items.sort((a,b) => a.name.localeCompare(b.name, "en", { numeric: true }));
}

export async function checkpoints(runs, id, to, copy = null) {
  const run = runs.load(id);
  const ready = () => ["done","stopped","failed"].includes(runs.load(id)?.status);
  if (!["finetune","scratch"].includes(run?.type) || !ready()) throw Error("Wait for training to finish or stop.");
  const folder = runs.dirOf(id);
  const items = await inventory(folder);
  if (!copy) return { to, items: items.map(({name, bytes}) => ({name, bytes})) };
  const item = items.find(i => i.name === copy.name);
  if (!item) throw Error("Unknown checkpoint.");
  if (!to || !path.isAbsolute(to)) throw Error("Choose a save folder in This PC.");
  const inside = (root, target) => {
    const rel = path.relative(root, target);
    return !path.isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + path.sep);
  };
  if (inside(folder, to)) throw Error("Choose a save folder outside this run.");
  await fs.mkdir(to, { recursive: true });
  if (inside(await fs.realpath(folder), await fs.realpath(to))) throw Error("Choose a save folder outside this run.");
  const free = await freeBytes(to);
  if (free !== null && item.bytes > free) throw Error("Insufficient space in the save folder.");
  if (!ready()) throw Error("The run has restarted.");
  return { saved: await saveCopy([item.file], to, id + "-" + item.name) };
}
