// The web routes for corpuses, runs and rented machines. Every answer is JSON: {status: "success", ...} or
// {status: "error", response: "why, in words"}. AGENTS.md lists them all.
import { checkpoints, freeBytes } from "./checkpoints.mjs";
import { snapshot } from "./snapshot.mjs";
import { simulate } from "./simulation.mjs";
import { evaluation } from "./evaluation.mjs";
import fs from "node:fs";
import path from "node:path";
import { sendJson, readJson } from "./http.mjs";
import { createRuns, pointOf, parseLine, readLines } from "./runs.mjs";
import { createCorpora, KINDS } from "./corpora.mjs";
import { createPlans, schema, estimateFinetune } from "./plans.mjs";
import { createInUse } from "./inuse.mjs";
import { createVast, DEFAULT_IMAGE } from "./vast.mjs";
import { createRemote } from "./remote.mjs";
import { createQA } from "./qa.mjs";
import { isFull } from "../web/methods.js";
import { readJsonFile, writeJsonFile } from "./settings.mjs";
import { saveCopy } from "./library.mjs";

const ID = "([A-Za-z0-9_-]+)";
const LOSS_FILE = /(\.out|\.log|log\.jsonl)$/i;

export function createApi(ctx, overrides = {}) {
  const { settings, gpu, finetune, log } = ctx;
  const runs = createRuns({ settings, gpu, log, ...(overrides.spawn ? { spawn: overrides.spawn } : {}) });
  const corpora = createCorpora({ settings, log });
  const evaluationTools = evaluation({ runs, corpora, settings });
  const inuse = createInUse({ settings, corpora, runs });
  const qa = createQA({ settings, corpora, runs });
  Object.assign(runs.calls, qa.calls);
  const plans = createPlans({ settings, corpora, inuse, qa });
  const vast = overrides.vast || createVast({ settings, log });
  const remote = createRemote({ settings, vast, plans, corpora, runs });
  Object.assign(runs.calls, remote.calls);
  runs.calls.save = async ({ from, to, name }) => ({ ok: true, saved: await saveCopy(from, to, name) });

  // after a scan or a fetch the counts are read again, so the page is right without a button
  runs.onFinish(async (run) => {
    if (!run.corpus || !corpora.get(run.corpus)) return;
    corpora.forget(run.corpus);
    if (run.type === "prepare" || (run.type === "scan" && run.status === "done")) await corpora.status(run.corpus, { refresh: true }).catch((e) => log(e.message));
  });

  // ---------------------------------------------------------------- the watcher
  // Every "watchHours" it looks at what is new: a paper corpus asks the sources how many are waiting, any other reads its
  // new files. It only counts. Downloading and training stay the owner's buttons.
  const watched = (c) => readJsonFile(path.join(corpora.dirOf(c.id), "watched.json"))?.at || null;
  async function watch(nowMs = Date.now()) {
    const done = [];
    for (const c of corpora.list()) {
      // a corpus made only of attached files has nowhere new to look: it changes only when you attach more
      const attachedOnly = c.kind === "folder" && path.resolve(c.path || "") === path.resolve(corpora.dirOf(c.id), "added");
      if (c.kind === "media" || attachedOnly || !(c.watchHours > 0) || (watched(c) && nowMs - Date.parse(watched(c)) < c.watchHours * 3_600_000)) continue;
      if (runs.active().some((r) => r.corpus === c.id)) continue;
      writeJsonFile(path.join(corpora.dirOf(c.id), "watched.json"), { at: new Date(nowMs).toISOString() });
      try {
        if (c.kind === "papers") { await corpora.waiting(c.id); await corpora.status(c.id, { refresh: true }); }
        else runs.create(corpora.jobPlan(c.id, "scan"));
        done.push(c.id);
      } catch (e) { log(`watcher, ${c.name}: ${e.message}`); }
    }
    return done;
  }
  let watching = null;
  function startWatcher(everyMs = 10 * 60_000) {
    if (watching) return;
    let busy = false;
    const tick = async () => { if (busy) return; busy = true; try { await watch(); } catch (e) { log(`watcher: ${e.message}`); } finally { busy = false; } };
    watching = setInterval(tick, everyMs);
    watching.unref();
    setTimeout(tick, 30_000).unref();
  }

  // ---------------------------------------------------------------- runs made elsewhere (read only)
  function outsideRuns() {
    const found = [];
    const look = (dir) => {
      let names = [];
      try { names = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
      const logs = names.filter((n) => n.isFile() && LOSS_FILE.test(n.name)).map((n) => path.join(dir, n.name));
      if (logs.length) {
        const at = Math.max(...logs.map((f) => fs.statSync(f).mtimeMs));
        found.push({ name: path.basename(dir), dir, files: logs, changedAt: new Date(at).toISOString() });
      }
      return names;
    };
    for (const root of settings.watchRuns) for (const n of look(root) || []) if (n.isDirectory()) look(path.join(root, n.name));
    return found.sort((a, b) => b.changedAt.localeCompare(a.changedAt)).slice(0, 40);
  }
  function pointsOfFiles(files) {
    const byKey = new Map();
    for (const file of [...files].sort((a, b) => fs.statSync(a).mtimeMs - fs.statSync(b).mtimeMs)) {
      for (const line of readLines(file, 4_000_000)) {
        const p = pointOf(parseLine(line));
        if (p) byKey.set(`${p.kind}:${p.step ?? ""}:${p.name ?? ""}:${p.when ?? ""}`, p);
      }
    }
    return [...byKey.values()];
  }
  async function others() {
    const jobs = (await finetune.jobs.list()).map((j) => ({ id: `job:${j.id}`, title: `${j.name} (${j.kind}, from files)`, status: j.state, at: new Date(j.createdAt).toISOString(), progress: j.progress, source: "files page" }));
    const watched = outsideRuns().map((r, i) => ({ id: `watch:${i}`, key: r.dir, title: r.name, status: Date.now() - Date.parse(r.changedAt) < 10 * 60_000 ? "writing" : "quiet", at: r.changedAt, source: "made outside this program", folder: r.dir }));
    return [...jobs, ...watched];
  }
  async function otherPoints(id) {
    if (id.startsWith("job:")) { const j = await finetune.jobs.get(id.slice(4)); return j ? { title: j.name, points: (j.log || []).map((l) => pointOf(parseLine(l))).filter(Boolean), log: (j.log || []).slice(-200) } : null; }
    const run = outsideRuns().find((r) => r.dir === id);
    if (!run) return null;
    const newest = [...run.files].sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs)[0];
    return { title: run.name, folder: run.dir, points: pointsOfFiles(run.files), log: readLines(newest, 100_000).slice(-200) };
  }

  const summary = (r) => ({ id: r.id, type: r.type, title: r.title, corpus: r.corpus, status: r.status, createdAt: r.createdAt, progress: r.progress, error: r.error });

  function corpusView(c) {
    return { ...c, state: { status: corpora.cached(c.id, "status"), waiting: corpora.cached(c.id, "waiting"), inUse: inuse.current(c.id), busy: runs.active().filter((r) => r.corpus === c.id).map(summary) } };
  }

  function preview(corpusId, body) {
    const plan = plans.make(corpusId, body);
    const status = corpora.cached(corpusId, "status");
    // a time measured on this PC: an earlier run on the same base model, or the figure in the settings
    const measured = runs.list().find((r) => r.info?.base === plan.info.base && (r.info?.experts || null) === plan.info.experts && r.info?.secondsPerUpdate && !r.info.remote)?.info.secondsPerUpdate;
    // the figure in the settings was timed the exact (16-bit) way; the fast way was 2.9 times quicker on this card
    const listed = settings.secondsPerUpdate?.[plan.info.family];
    const perUpdate = measured || (listed ? listed / (plan.info.experts === "compact" ? 2.9 : 1) : null);
    let estimate = plan.type === "finetune" ? estimateFinetune(status, plan.params, plan.info.technique === "lora" ? perUpdate : null) : null;
    if (plan.info.technique === "sft") { // learned from the approved pairs, not from the documents
      const p = plan.params, pairs = qa.counts(corpusId).approved;
      estimate = { pairs, documents: null, updates: Math.ceil((pairs * 0.9 * p.epochs) / (p.batch * p.gradAccum)) || 1, hours: null };
    }
    return { title: plan.title, params: plan.params, info: plan.info, estimate, simulation: simulate(plan,status,estimate,runs,settings),
      steps: plan.steps("<the run's folder>").map((s) => ({ label: s.label, command: s.argv ? s.argv.join(" ") : null })) };
  }

  async function corpusRoutes(req, res, url) {
    const p = url.pathname;
    if (p === "/api/corpora") {
      if (req.method === "GET") return { corpora: corpora.list().map(corpusView), kinds: KINDS, schema: schema() };
      if (req.method === "POST") return { corpus: corpora.create(await readJson(req, 100_000)) };
    }
    const m = new RegExp(`^/api/corpora/${ID}(?:/([a-z]+))?$`).exec(p);
    if (!m) return null;
    const [, id, what] = m;
    if (!corpora.get(id)) return { code: 404, error: "no such corpus" };
    if (!what) {
      if (req.method === "GET") return { corpus: corpusView(corpora.get(id)), history: inuse.read(id).history, runs: runs.list().filter((r) => r.corpus === id).map(summary) };
      if (req.method === "PUT") return { corpus: corpora.update(id, await readJson(req, 100_000)) };
      if (req.method === "DELETE") {
        if ((await readJson(req, 1000)).confirm !== id) throw new Error("confirm the corpus to remove");
        if (runs.active().some((r) => r.corpus === id)) throw new Error("stop its running jobs first");
        return { movedTo: corpora.remove(id) };
      }
      return null;
    }
    if (req.method === "GET") {
      if (what === "quality") return { report: readJsonFile(path.join(corpora.dirOf(id), "quality.json")) };
      if (what === "errors") return await corpora.ask(id, "errors", ["--why", url.searchParams.get("why") || "", "--limit", String(Math.min(200, Number(url.searchParams.get("limit")) || 50)), "--offset", String(Number(url.searchParams.get("offset")) || 0)]);
      if (what === "show") return await corpora.ask(id, "show", [`--key=${url.searchParams.get("key") || ""}`]);
      if (what === "qa") return { ...qa.list(id, { status: url.searchParams.get("status") || "", from: Math.max(0, Number(url.searchParams.get("from")) || 0), take: 20 }), writers: url.searchParams.has("writers") ? await qa.writers() : undefined };
      return null;
    }
    if (req.method !== "POST") return null;
    const body = await readJson(req, 100_000);
    if (what === "quality") {
      const extra = [];
      for (const key of ["encoder", "tokenizer"]) if (body[key]) {
        if (!path.isAbsolute(body[key]) || !fs.statSync(body[key]).isDirectory()) throw new Error("Choose a local model folder");
        extra.push("--" + key, body[key]);
      }
      return { run: summary(runs.create({ type: "quality", lane: "light", corpus: id, title: "Dataset quality · " + corpora.need(id).name,
        steps: () => [{ name: "audit", label: "Measuring documents", needsResult: true, argv: corpora.toolArgs(id, "quality", extra) }] })) };
    }
    if (what === "status") return { state: await corpora.status(id, { refresh: true }) };
    if (what === "waiting") return { waiting: await corpora.waiting(id) };
    if (what === "scan" || what === "fetch") return { run: summary(runs.create(corpora.jobPlan(id, what))) };
    if (what === "exclude") { corpora.exclude(id, body.key, body.on !== false); return {}; }
    if (what === "qa") { // question and answer pairs: have some written, add one, or approve, reject and edit them
      if (body.action === "make") return { run: summary(await qa.make(id, body)) };
      return { counts: body.action === "add" ? qa.typed(id, body) : qa.change(id, body) };
    }
    if (what === "preview") return { plan: preview(id, body) };
    if (what === "train") {
      const plan = plans.make(id, body);
      if (body.when) {
        plan.scheduled = Date.parse(body.when);
        if (!Number.isFinite(plan.scheduled)) throw Error("Choose a valid time.");
      }
      plans.fitsHere(plan, plan.type === "scratch" || isFull(plan.info.technique) ? await gpu.memory?.() : null);
      return { run: summary(runs.create(plan)) };
    }
    if (what === "adopt") return { inUse: inuse.adopt(id, body) };
    if (what === "revert") return inuse.revert(id, body.id || null);
    return null;
  }

  async function runRoutes(req, res, url) {
    const p = url.pathname;
    if (p === "/api/runs/queue" && req.method === "POST") return { queue: runs.queue(await readJson(req, 4096)) };
    if (p === "/api/runs" && req.method === "GET") return { freeBytes: await freeBytes(settings.dataDir), queue: runs.queue(), usage: vast.usage?.(), runs: runs.list().slice(0, 100).map(summary), others: await others(), gpu: await gpu.state() };
    if (p === "/api/other" && req.method === "GET") { const r = await otherPoints(url.searchParams.get("id") || ""); return r || { code: 404, error: "no such run" }; }
    const m = new RegExp(`^/api/runs/${ID}(?:/([a-z]+))?$`).exec(p);
    if (!m) return null;
    const [, id, what] = m;
    if (!runs.load(id)) return { code: 404, error: "no such run" };
    if (req.method === "GET" && !what) return { run: runs.get(id), verdict: inuse.verdict(runs.load(id)) };
    if (what === "checkpoints" && req.method === "GET") return checkpoints(runs, id, settings.saveFolder);
    if (what === "checkpoints" && req.method === "POST") return checkpoints(runs, id, settings.saveFolder, await readJson(req, 4096));
    if (req.method === "GET" && what === "report") return { report: evaluationTools.report(runs.load(id)) };
    if (what === "compare" && req.method === "POST") return { run: summary(evaluationTools.compare(id, await readJson(req, 16_000))) };
    if (req.method === "GET" && what === "metrics") return { points: runs.metrics(id) };
    if (req.method !== "POST") return null;
    const body = await readJson(req, 10_000);
    if (what === "stop") { const r = runs.stop(id, { now: body.now === true }); return r.ok ? r : { code: 409, error: r.reason }; }
    if (what === "continue") { const r = runs.resume(id); return r.ok ? r : { code: 409, error: r.reason }; }
    if (what === "use") {
      const seal = runs.load(id).steps.find(s => s.name === "snapshot");
      if (seal?.result) await snapshot(seal.args,seal.result.digest);
      return { inUse: inuse.use(id) };
    }
    return null;
  }

  async function vastRoutes(req, res, url) {
    const p = url.pathname;
    if (!p.startsWith("/api/vast")) return null;
    if (p === "/api/vast" && req.method === "GET") return { hasKey: vast.hasKey(), keySource: vast.keySource(), keyFile: vast.keySource() === "vastai" ? vast.fallbackKeyFile : vast.keyFile, image: DEFAULT_IMAGE };
    if (p === "/api/vast/machines" && req.method === "GET") return { ...(await vast.machines()), ...(vast.hasKey() ? await vast.account() : {}) };
    if (p === "/api/vast/key" && req.method === "DELETE") { vast.removeKey(); return {}; }
    if (req.method !== "POST") return null;
    const body = await readJson(req, 20_000);
    if (p === "/api/vast/key") { vast.saveKey(body.key); return {}; }
    if (p === "/api/vast/search") return { offers: await vast.search(body) };
    if (p === "/api/vast/quote") return { quote: await vast.quote(body.offerId) };
    if (p === "/api/vast/rent") return await vast.rent(body);
    if (p === "/api/vast/destroy") return await vast.destroy(body.id, { confirm: body.confirm });
    if (p === "/api/vast/addkey") { await vast.addKey(body.id); return {}; }
    if (p === "/api/vast/train") return { run: summary(await remote.create(body)) };
    return null;
  }

  async function route(req, res, url) {
    if (!/^\/api\/(corpora|runs|other|vast)(\/|$)/.test(url.pathname)) return false;
    let out;
    try {
      out = (await corpusRoutes(req, res, url)) || (await runRoutes(req, res, url)) || (await vastRoutes(req, res, url)) || { code: 404, error: "nothing here" };
    } catch (e) { out = { code: 400, error: e.message }; }
    if (out.error && out.code) { req.resume?.(); sendJson(res, out.code, { status: "error", response: out.error }); }
    else { const { ok, ...rest } = out; sendJson(res, 200, { ...rest, status: "success" }); }
    return true;
  }

  return { route, spawn: overrides.spawn, qa, runs, corpora, inuse, plans, vast, remote, watch, startWatcher, recover: () => runs.recover() };
}
