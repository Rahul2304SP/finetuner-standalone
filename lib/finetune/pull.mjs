// TASK-271 Part F: pull a 16-bit trainable model back from Hetzner (restic), check it, move it to its original path.
// The manifest (written by the download pipeline) is read only; the agent's own record is <root>\pulls.json.
// The restic password FILE's path is passed in the environment only (RESTIC_PASSWORD_FILE): never in an argument, a log line or an answer, and the file is never read here.
import nodeFs from "node:fs/promises";
import path from "node:path";
import { runProcess } from "./proc.mjs";
import { normPath } from "./registry.mjs";

const W = path.win32;
export const DEFAULT_FLOOR_GB = 500;
// a key made of dots only ("..", ".") would name the restore folder itself, which a pull clears first (refuter F8): never a bare dot name
export const safeKey = (key) => { const s = String(key).replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 80); return /^\.*$/.test(s) ? `k_${s.length}` : s; };

export function createPull({
  root, fsx = nodeFs, spawn, killTree = async () => {}, manifest, resticExe, repo = "not-configured", passFile, freeDiskGB, floorGB = DEFAULT_FLOOR_GB,
  modelRoots = [], now = () => Date.now(), baseEnv = process.env, log = () => {}, audit = async () => {},
}) {
  const pullsFile = W.join(root, "pulls.json"), restoreDir = W.join(root, "restore");
  const running = new Map(); // key -> { status, pct, message, error, startedAt }
  let pulls = null;

  const scrub = (text) => { let s = String(text ?? ""); if (passFile) s = s.split(String(passFile)).join("<password file>"); return s; };
  async function loadPulls() {
    if (pulls) return pulls;
    try { pulls = JSON.parse(await fsx.readFile(pullsFile, "utf8")); } catch { pulls = {}; }
    return pulls;
  }
  async function savePulls() {
    const tmp = `${pullsFile}.tmp-${Math.random().toString(36).slice(2, 7)}`;
    await fsx.mkdir(root, { recursive: true }); await fsx.writeFile(tmp, JSON.stringify(pulls, null, 1), "utf8"); await fsx.rename(tmp, pullsFile);
  }
  const env = () => ({ ...baseEnv, RESTIC_REPOSITORY: repo, RESTIC_PASSWORD_FILE: passFile });
  const exeOk = () => Boolean(resticExe && passFile);

  const entryOf = async (key) => { const m = await manifest(); return m?.models?.[key] || null; };

  // The answer the page shows BEFORE a pull starts
  async function check(key) {
    const e = await entryOf(key);
    if (!e) return { ok: false, reason: "that model is not in the Hetzner list" };
    if (e.status !== "hetzner") return { ok: false, reason: e.status === "local" ? "that model is already on this PC" : `that model cannot be pulled (status ${e.status})` };
    if (!e.hetzner_snapshot || !e.original_path) return { ok: false, reason: "the Hetzner list has no snapshot or no target path for it" };
    if (!exeOk()) return { ok: false, reason: "restic or its password file is not set up on this PC" };
    const ld = await loadPulls();
    if (ld[key] && (await fsx.stat(e.original_path).catch(() => null))) return { ok: false, reason: "it was already pulled" };
    if (await fsx.stat(e.original_path).catch(() => null)) return { ok: false, reason: `something already exists at ${e.original_path}; nothing is overwritten` };
    const needGB = Number(e.gb) || 0;
    const free = await freeDiskGB(e.original_path);
    const after = free - needGB - 1;
    if (!(after >= floorGB)) return { ok: false, reason: `The drive would fall under ${floorGB} GB free after this pull (${Math.round(free)} GB free now, ${needGB} GB to pull, ${Math.round(after)} GB would be left)`, needGB, freeGB: Math.round(free), floorGB, afterGB: Math.round(after) };
    return { ok: true, reason: `${needGB} GB to pull; ${Math.round(free)} GB free now, about ${Math.round(after)} GB left (the floor is ${floorGB} GB)`, needGB, freeGB: Math.round(free), floorGB, afterGB: Math.round(after), target: e.original_path };
  }

  const restoredPathOf = (target, original) => W.join(target, original.replace(/^([A-Za-z]):/, "$1"));

  async function sizeOf(p) {
    const st = await fsx.stat(p);
    if (!st.isDirectory()) return { bytes: st.size, files: 1, sizes: new Map([[p, st.size]]) };
    let bytes = 0, files = 0; const sizes = new Map();
    const walk = async (d) => { for (const it of await fsx.readdir(d, { withFileTypes: true })) { const f = W.join(d, it.name); if (it.isDirectory()) await walk(f); else { const s = (await fsx.stat(f)).size; bytes += s; files++; sizes.set(f, s); } } };
    await walk(p);
    return { bytes, files, sizes };
  }

  async function snapshotListing(snapshot, signal) {
    const lines = [];
    const r = await runProcess({ spawn, cmd: { exe: resticExe, args: ["ls", "--json", snapshot], env: env() }, baseEnv: {}, signal, killTree, onLine: (l) => lines.push(l) });
    if (r.code !== 0) throw new Error(`restic could not list the snapshot (exit ${r.code})`);
    const sizes = new Map();
    for (const l of lines) { try { const n = JSON.parse(l); if (n.type === "file") sizes.set(String(n.path), Number(n.size)); } catch { /* a status line */ } }
    return sizes;
  }

  async function start(key) {
    // one at a time, claimed in the same step as the check: two quick clicks on different models could both pass it across the awaits
    // below, and each would pass the free-disk floor on its own (refuter F8)
    if ([...running.values()].some((r) => r.status !== "done" && r.status !== "failed")) return { ok: false, status: 409, reason: "another pull is running; one at a time" };
    const st = { key, status: "checking", pct: 0, message: "checking", startedAt: now(), error: null };
    const before = running.get(key);
    running.set(key, st);
    const giveBack = () => { if (before) running.set(key, before); else running.delete(key); };
    const c = await check(key).catch((err) => ({ ok: false, reason: String(err?.message || err) }));
    if (!c.ok) { giveBack(); return { ok: false, status: 409, reason: c.reason, check: c }; }
    const e = await entryOf(key);
    if (!e) { giveBack(); return { ok: false, status: 409, reason: "that model is not in the Hetzner list" }; }
    Object.assign(st, { status: "restoring", message: "restoring from Hetzner" });
    void (async () => {
      const target = W.join(restoreDir, safeKey(key));
      const contained = W.resolve(target).toLowerCase().startsWith(W.resolve(restoreDir).toLowerCase() + W.sep); // cleared below and on failure: only ever a folder INSIDE the restore area
      try {
        if (!contained) throw new Error("the restore folder for that key is not inside the restore area");
        await fsx.rm(target, { recursive: true, force: true });
        await fsx.mkdir(target, { recursive: true });
        const r = await runProcess({
          spawn, cmd: { exe: resticExe, args: ["restore", e.hetzner_snapshot, "--target", target, "--json"], env: env() }, baseEnv: {}, killTree,
          onLine: (line) => { try { const j = JSON.parse(line); if (j.message_type === "status" && Number.isFinite(j.percent_done)) { st.pct = Math.round(j.percent_done * 100); st.message = `restoring: ${st.pct}%`; } } catch { /* not a status line */ } },
        });
        if (r.code !== 0) throw new Error(`restic restore failed (exit ${r.code})`);
        st.status = "verifying"; st.message = "checking the restored files";
        const restored = restoredPathOf(target, e.original_path);
        if (!(await fsx.stat(restored).catch(() => null))) throw new Error("the snapshot did not contain the expected path");
        const got = await sizeOf(restored);
        const wantBytes = (Number(e.gb) || 0) * 1e9;
        if (wantBytes && Math.abs(got.bytes - wantBytes) > Math.max(0.06e9, wantBytes * 0.02)) throw new Error(`the restored size (${(got.bytes / 1e9).toFixed(2)} GB) does not match the list (${e.gb} GB)`);
        if (Number.isFinite(e.files) && got.files !== e.files) throw new Error(`the restored file count (${got.files}) does not match the list (${e.files})`);
        const listing = await snapshotListing(e.hetzner_snapshot);
        const want = new Map([...listing].map(([p, s]) => [p.replace(/^\/([A-Za-z])\//, "$1:/").replace(/\//g, "\\").toLowerCase(), s]));
        let matched = 0;
        for (const [f, s] of got.sizes) {
          const rel = f.slice(target.length + 1).replace(/^([A-Za-z])(?=\\)/, "$1:").toLowerCase();
          if (want.get(rel) === undefined) continue;
          matched++;
          if (want.get(rel) !== s) throw new Error(`a restored file's size differs from the snapshot's: ${W.basename(f)}`);
        }
        // a listing whose paths match none of the restored files checked nothing (refuter F8): that is a failure, not a pass
        if (!matched) throw new Error(`the snapshot's file list named none of the ${got.sizes.size} restored files, so their sizes could not be checked; nothing was moved`);
        if (matched < got.sizes.size) log(`pull ${safeKey(key)}: ${matched} of ${got.sizes.size} restored files were found in the snapshot's list and checked`);
        st.status = "moving"; st.message = "moving it into place";
        if (await fsx.stat(e.original_path).catch(() => null)) throw new Error(`something appeared at ${e.original_path}; nothing was overwritten`);
        await fsx.mkdir(W.dirname(e.original_path), { recursive: true });
        await fsx.rename(restored, e.original_path);
        await fsx.rm(target, { recursive: true, force: true });
        const ld = await loadPulls(); ld[key] = { path: e.original_path, time: new Date(now()).toISOString(), gb: e.gb }; await savePulls();
        st.status = "done"; st.pct = 100; st.message = "done";
        await audit("finetune-pulled", { key });
      } catch (err) {
        st.status = "failed"; st.error = scrub(err.message); st.message = "failed";
        log(`pull ${key} failed: ${scrub(err.message)}`);
        if (contained) await fsx.rm(target, { recursive: true, force: true }).catch(() => {});
      }
    })();
    return { ok: true, status: 202, pull: { ...st }, check: c };
  }

  const get = (key) => (running.has(key) ? { ...running.get(key) } : null);

  // Only a copy this feature restored: the manifest says hetzner, pulls.json has the key with the same path, and the path is inside a model root
  async function remove(key) {
    const e = await entryOf(key), ld = await loadPulls(), rec = ld[key];
    if (!e || e.status !== "hetzner") return { ok: false, status: 409, reason: "only a copy pulled from Hetzner can be removed here (this one is not)" };
    if (!rec || normPath(rec.path) !== normPath(e.original_path)) return { ok: false, status: 409, reason: "this copy was not pulled by the finetuner, so it is not removed here" };
    const p = W.resolve(rec.path).toLowerCase();
    const okRoot = modelRoots.some((r) => { const rr = W.resolve(r).toLowerCase(); return p.startsWith(rr + "\\") && p !== rr; });
    if (!okRoot) return { ok: false, status: 409, reason: "that path is not inside a model folder" };
    await fsx.rm(rec.path, { recursive: true, force: true });
    delete ld[key]; await savePulls();
    running.delete(key);
    await audit("finetune-pull-removed", { key });
    return { ok: true, status: 200 };
  }

  return { check, start, get, remove, pulls: () => pulls || {}, loadPulls, restoredPathOf, _running: running };
}
