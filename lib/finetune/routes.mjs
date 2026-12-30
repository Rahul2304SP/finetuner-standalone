// TASK-271 Part E and I: the HTTP routes of the Finetuner, owner only. A remote guest or artist key is refused with 403 here even if the website
// gate's list ever changes (the gate already answers 403 for any /api/ route it does not list). Used by agent.mjs and by the fixture server of the tests.
import { route as planRoute, kindOfFile } from "./router.mjs";

export const isOwnerRequest = (req) => !req.agentAuth || req.agentAuth.role === "owner";
const ID = "[A-Za-z0-9_.-]+";
const KEY = "([^/]+)";

export function createFinetuneRoutes({ registry, jobs, uploads, pull, recipes, captioner = null, readFile = null, caps, now = Date.now }) {
  const qs = (req) => new URL(req.url, "http://127.0.0.1").searchParams;

  async function countRows(file) { // the rows of a jsonl chat file, for the plan's summary (small files only)
    try { const text = await readFile(file); return String(text).split("\n").filter((l) => l.trim()).length; } catch { return null; }
  }

  async function filesOfBatch(batch) {
    const files = await uploads.listBatch(batch);
    if (!files) return null;
    for (const f of files) if (kindOfFile(f.name) === "chat" && readFile && f.size < 64 * 1024 * 1024) f.rows = await countRows(f.path);
    if (captioner) { // the caption that stands for each picture or video (the owner's typed one, the uploaded .txt, or the helper's)
      const fin = await captioner.finalFor(batch);
      for (const f of files) if (f.kind === "images" || f.kind === "videos") { f.captionText = fin[f.rel || f.name]?.text || ""; f.captionSource = fin[f.rel || f.name]?.source || null; }
    }
    return files;
  }

  const CAP_RE = new RegExp("^/api/finetune/batches/(" + ID + ")/(?:captions(?:/(auto|cancel|[^/]+))?|thumb/([^/]+))$");

  // -> true when the request was a finetune route (answered), false when it is not ours
  async function handle(req, res, pathname, { sendJson, readJson }) {
    if (!pathname.startsWith("/api/finetune/")) return false;
    if (!isOwnerRequest(req)) { req.resume?.(); sendJson(403, { status: "error", response: "The Finetuner is the owner's only." }); return true; }
    const method = req.method;
    try {
      if (method === "GET" && pathname === "/api/finetune/models") {
        const data = await registry.get({ refresh: qs(req).get("refresh") === "1" });
        const models = [];
        for (const m of data.models) models.push(m.status === "on-hetzner" && m.pull?.key ? { ...m, pullCheck: await pull.check(m.pull.key).catch((e) => ({ ok: false, reason: e.message })) } : m);
        const pulls = await pull.loadPulls();
        sendJson(200, { status: "success", scannedAt: data.scannedAt, kinds: groupBy(models), models, parts: data.parts, counts: data.counts, pulled: pulls, trainers: recipes.list().map((r) => ({ id: r.id, kind: r.kind, label: r.label, trainerName: r.trainerName })) });
        return true;
      }
      if (method === "POST" && pathname === "/api/finetune/upload") {
        const r = await uploads.receive({ req, batch: qs(req).get("batch") || null, name: qs(req).get("name") || "", folder: qs(req).get("folder") || "" });
        if (!r.ok) { sendJson(r.status, { status: "error", response: r.reason }); return true; }
        sendJson(200, { status: "success", batch: r.batch, folder: r.folder, name: r.name, size: r.size, kind: r.kind, seconds: r.seconds });
        return true;
      }
      const batchRoute = new RegExp("^/api/finetune/batches/(" + ID + ")$").exec(pathname);
      if (batchRoute) {
        if (method === "GET") { const files = await filesOfBatch(batchRoute[1]); if (files) sendJson(200, { status: "success", batch: batchRoute[1], files }); else sendJson(404, { status: "error", response: "no such batch" }); return true; }
        if (method === "DELETE") { const r = await uploads.removeBatch(batchRoute[1]); sendJson(r.status, r.ok ? { status: "success" } : { status: "error", response: r.reason }); return true; }
      }
      // Part I: the caption helper's routes
      const capRoute = captioner ? CAP_RE.exec(pathname) : null;
      if (capRoute) {
        const batch = capRoute[1], sub = capRoute[2] ? decodeURIComponent(capRoute[2]) : null, thumbName = capRoute[3] ? decodeURIComponent(capRoute[3]) : null;
        const isCaptions = !thumbName;
        if (thumbName && method === "GET") {
          const jpg = await captioner.thumbOf(batch, thumbName).catch(() => null);
          if (!jpg) { sendJson(404, { status: "error", response: "no thumbnail for that file" }); return true; }
          res.writeHead(200, { "Content-Type": "image/jpeg", "Content-Length": jpg.length, "Cache-Control": "private, max-age=300" });
          res.end(jpg);
          return true;
        }
        if (isCaptions && !sub && method === "GET") { const r = await captioner.rows(batch); if (r) sendJson(200, { status: "success", ...r }); else sendJson(404, { status: "error", response: "no such batch" }); return true; }
        if (isCaptions && sub === "auto" && method === "POST") {
          const b = await readJson(req, 20_000);
          let only = null; // one group (a folder; "" = loose files): the group's own concept, trigger word and focus
          if (typeof b.group === "string") { const all = await captioner.rows(batch); only = (all?.rows || []).filter((x) => x.folder === b.group).map((x) => x.name); if (!only.length) { sendJson(409, { status: "error", response: "that group has no pictures or videos" }); return true; } }
          const r = await captioner.run({ batch, concept: String(b.concept || "auto"), trigger: String(b.trigger || ""), focus: String(b.focus || ""), redo: b.redo === true, only });
          sendJson(r.ok ? 202 : r.status || 409, r.ok ? { status: "success", run: r.run } : { status: "error", response: r.reason });
          return true;
        }
        if (isCaptions && sub === "cancel" && method === "POST") { const r = captioner.cancel(batch); sendJson(r.ok ? 200 : 409, r.ok ? { status: "success" } : { status: "error", response: r.reason }); return true; }
        if (isCaptions && sub && method === "PUT") {
          const b = await readJson(req, 20_000);
          const r = b.helper === true ? await captioner.useHelper(batch, sub) : await captioner.setUser(batch, sub, b.text);
          sendJson(200, { status: "success", ...r });
          return true;
        }
      }
      if (method === "POST" && pathname === "/api/finetune/plan") {
        const body = await readJson(req, 200_000);
        const files = await filesOfBatch(String(body.batch || ""));
        if (!files) { sendJson(404, { status: "error", response: "no such batch: upload the files first" }); return true; }
        const models = (await registry.get()).models;
        const helper = captioner ? await captioner.canSee() : { ok: false };
        const plan = planRoute({ model: body.model || "auto", files, name: String(body.name || ""), models, recipes, caps, now, settings: body.settings && typeof body.settings === "object" ? body.settings : {}, trigger: String(body.trigger || ""), concept: String(body.concept || "auto"), focus: String(body.focus || ""), helper: { canSee: Boolean(helper?.ok), reason: helper?.reason || "" }, overrides: body.overrides && typeof body.overrides === "object" ? body.overrides : {}, order: Array.isArray(body.order) ? body.order.map(String) : [] });
        if (!plan.ok) { sendJson(200, { status: "success", plan: { ...plan, id: null } }); return true; }
        const stored = await jobs.storePlan({ ...plan, batch: String(body.batch) });
        sendJson(200, { status: "success", plan: stored });
        return true;
      }
      if (method === "POST" && pathname === "/api/finetune/jobs") {
        const body = await readJson(req, 200_000);
        const started = await jobs.startPlan(String(body.plan || ""), { settings: body.settings && typeof body.settings === "object" ? body.settings : {} });
        sendJson(202, { status: "success", jobs: started });
        return true;
      }
      if (method === "GET" && pathname === "/api/finetune/jobs") { sendJson(200, { status: "success", jobs: await jobs.list() }); return true; }
      const jobRoute = new RegExp("^/api/finetune/jobs/(" + ID + ")(/cancel)?$").exec(pathname);
      if (jobRoute) {
        if (method === "GET" && !jobRoute[2]) { const j = await jobs.get(jobRoute[1]); if (j) sendJson(200, { status: "success", job: j }); else sendJson(404, { status: "error", response: "no such job" }); return true; }
        if (method === "POST" && jobRoute[2]) { const r = await jobs.cancel(jobRoute[1]); sendJson(r.ok ? 200 : 409, r.ok ? { status: "success", ...r } : { status: "error", response: r.reason }); return true; }
      }
      if (method === "POST" && pathname === "/api/finetune/pull") {
        const body = await readJson(req, 10_000);
        const r = await pull.start(String(body.key || ""));
        sendJson(r.ok ? 202 : r.status || 409, r.ok ? { status: "success", pull: r.pull, check: r.check } : { status: "error", response: r.reason, check: r.check || null });
        return true;
      }
      const pullRoute = new RegExp("^/api/finetune/pulls/" + KEY + "$").exec(pathname);
      if (method === "GET" && pullRoute) { const key = decodeURIComponent(pullRoute[1]); sendJson(200, { status: "success", pull: pull.get(key), check: await pull.check(key) }); return true; }
      const rmRoute = new RegExp("^/api/finetune/local/" + KEY + "/remove$").exec(pathname);
      if (method === "POST" && rmRoute) { const r = await pull.remove(decodeURIComponent(rmRoute[1])); sendJson(r.status, r.ok ? { status: "success" } : { status: "error", response: r.reason }); return true; }
      sendJson(404, { status: "error", response: "no such finetune route" });
      return true;
    } catch (e) {
      sendJson(400, { status: "error", response: e.message });
      return true;
    }
  }
  return { handle };
}

function groupBy(models) { const k = { llm: [], image: [], video: [], audio: [] }; for (const m of models) (k[m.kind] || (k[m.kind] = [])).push(m); return k; }
