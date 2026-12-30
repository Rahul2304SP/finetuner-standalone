// The Finetuner as a program of its own. Start it with start.cmd, or:  node server.mjs [--open] [--check] [--port 8770]
// It serves its web page on this PC only, unless the settings say otherwise. Settings: settings.json / settings.local.json.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { APP_ROOT, loadSettings, readJsonFile, writeJsonFile, merge } from "./app/settings.mjs";
import { sendJson, readJson, readBody, serveStatic, mayAsk, ownNames, isLoopbackAddress } from "./app/http.mjs";
import { createGpu } from "./app/gpu.mjs";
import { createMedia } from "./app/media.mjs";
import { createFinetuneHost } from "./app/finetune-host.mjs";
import { checkPc } from "./app/check.mjs";
import { createApi } from "./app/api.mjs";
import { createLibrary } from "./app/library.mjs";
import { createPrep } from "./app/prep.mjs";
import { createInsights } from "./app/insights.mjs";
import { createVersions } from "./app/versions.mjs";
import { createHelp } from "./app/help.mjs";

export const APP_NAME = "finetuner-standalone";
// only from the PC the program runs on, whatever the access key says: money and keys, and anything that reads or
// writes a place on this PC by its path
const localOnly = (method, p) => /^\/api\/(?:runs\/[\w-]+\/(?:compare|report|checkpoints)|corpora\/[\w-]+\/quality)$/.test(p) || (/^\/api\/vast(\/|$)/.test(p) && method !== "GET") || /^\/api\/app\/(browse|mkdir)$/.test(p) || (method !== "GET" && /^\/api\/(models|tokenizers\/add|app\/save-after|corpora\/[a-z0-9-]+\/prep\/save)(\/|$)/.test(p));
const EDITABLE = ["saveFolder", "port", "listen", "accessKey", "modelRoots", "moreModelFolders", "manifest", "sources", "python", "llamaCpp", "llamaCppQwen4", "trainers", "ocr", "ffmpeg", "ffprobe", "vision", "restic", "gpu", "watchRuns", "vast"];

export async function createApp({ settings = loadSettings(), log = console.log, overrides = {} } = {}) {
  fs.mkdirSync(settings.dataDir, { recursive: true });
  const webDir = path.join(settings.root, "web");
  const gpu = overrides.gpu || createGpu({ settings, log });
  const media = overrides.media || createMedia({ settings });
  const finetune = createFinetuneHost({ settings, gpu, media, log });
  await finetune.recover();
  const ctx = { settings, gpu, media, finetune, log };
  const api = createApi(ctx, overrides); // corpuses, training runs, rented machines
  await api.recover();
  const library = createLibrary(ctx, api); // browsing, chosen models, tokenizers, attached documents
  const prep = createPrep(ctx, api); // PDFs and scans into train-ready text
  const insights = createInsights(ctx, api); // what is in a corpus, and a local model's advice on it
  const help = createHelp(ctx, api); // the Help button
  const versions = createVersions(ctx, api, overrides); // versions, states and duplicates of a corpus, and what of it is trained on
  const routes = [library.route, prep.route, insights.route, help.route, versions.route, api.route]; // each: async (req, res, url) -> true when answered

  const remote = !isLoopbackAddress(settings.listen) && settings.listen !== "localhost";
  const names = () => ownNames(settings.extraHostNames || []);

  async function appRoutes(req, res, url) {
    const p = url.pathname;
    if (p === "/api/app/ping" && req.method === "GET") { sendJson(res, 200, { status: "success", app: APP_NAME }); return true; }
    if (p === "/api/app/check" && req.method === "GET") { sendJson(res, 200, { status: "success", ...(await checkPc(settings)) }); return true; }
    if (p === "/api/app/gpu" && req.method === "GET") { sendJson(res, 200, { status: "success", ...(await gpu.state()) }); return true; }
    if (p === "/api/app/settings" && req.method === "GET") {
      const shown = Object.fromEntries(EDITABLE.map((k) => [k, settings[k]]));
      sendJson(res, 200, { status: "success", settings: { ...shown, accessKey: settings.accessKey ? "(set)" : "" }, dataDir: settings.dataDir, programFolder: settings.root });
      return true;
    }
    if (p === "/api/app/settings" && req.method === "POST") {
      // tool paths are programs this server will run, so only the PC itself may change them
      if (!isLoopbackAddress(req.socket.remoteAddress)) { sendJson(res, 403, { status: "error", response: "settings can only be changed on the PC the program runs on" }); return true; }
      const body = await readJson(req, 100_000);
      const bad = Object.keys(body).filter((k) => !EDITABLE.includes(k));
      if (bad.length) { sendJson(res, 400, { status: "error", response: `unknown setting: ${bad.join(", ")}` }); return true; }
      if (body.accessKey === "(set)") delete body.accessKey;
      if (body.accessKey && String(body.accessKey).length < 8) { sendJson(res, 400, { status: "error", response: "use an access key of at least 8 characters" }); return true; }
      const file = path.join(settings.dataDir, "settings.saved.json");
      writeJsonFile(file, merge(readJsonFile(file, {}), body));
      sendJson(res, 200, { status: "success", response: "Saved. Close the program and start it again for the change to take effect." });
      return true;
    }
    return false;
  }

  async function handle(req, res) {
    let url;
    try { url = new URL(req.url, "http://placeholder"); } catch { res.writeHead(400); return res.end(); }
    const may = mayAsk(req, { accessKey: settings.accessKey, names: names(), allowRemote: remote });
    if (!may.ok) {
      // the only two things a machine without the key may do: see the sign-in form, and send the key
      if (may.code === 401 && url.pathname === "/login" && req.method === "POST") {
        const key = new URLSearchParams(await readBody(req, 4000)).get("key") || "";
        const again = mayAsk({ ...req, method: "GET", headers: { ...req.headers, "x-access-key": key }, socket: req.socket }, { accessKey: settings.accessKey, names: names(), allowRemote: remote });
        if (!again.ok) { await new Promise((r) => setTimeout(r, 1500)); res.writeHead(303, { Location: "/login.html?wrong=1" }); return res.end(); }
        res.writeHead(303, { Location: "/", "Set-Cookie": `ftkey=${encodeURIComponent(key)}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000` });
        return res.end();
      }
      if (may.code === 401 && req.method === "GET" && !url.pathname.startsWith("/api/")) {
        if (url.pathname === "/login.html") return void serveStatic(res, webDir, url.pathname);
        res.writeHead(303, { Location: "/login.html" }); return res.end();
      }
      req.resume();
      return sendJson(res, may.code, { status: "error", response: may.reason });
    }
    try {
      if (url.pathname === "/") { res.writeHead(303, { Location: "/index.html" }); return res.end(); }
      if (await finetune.handle(req, res, url.pathname, { sendJson: (code, obj) => sendJson(res, code, obj), readJson })) return;
      if (localOnly(req.method, url.pathname) && !isLoopbackAddress(req.socket.remoteAddress)) { req.resume(); return sendJson(res, 403, { status: "error", response: "this works only on the PC the program runs on" }); }
      if (await appRoutes(req, res, url)) return;
      for (const route of routes) if (await route(req, res, url)) return;
      if (req.method === "GET" && serveStatic(res, webDir, url.pathname)) return;
      req.resume();
      sendJson(res, 404, { status: "error", response: "nothing here" });
    } catch (e) {
      log(`request ${req.method} ${url.pathname} failed: ${e.stack || e.message}`);
      sendJson(res, e.status || 500, { status: "error", response: e.message });
    }
  }

  const server = http.createServer((req, res) => { handle(req, res).catch((e) => { log(e.stack || e.message); try { res.destroy(); } catch { /* closed */ } }); });
  server.requestTimeout = 0; // large uploads take longer than the default 5 minutes
  return { server, ctx, routes, settings, api, library, prep };
}

const openBrowser = (url) => {
  if (process.platform === "win32") execFile("cmd", ["/c", "start", "", url], { windowsHide: true }, () => {});
  else execFile(process.platform === "darwin" ? "open" : "xdg-open", [url], () => {});
};

async function main() {
  const argv = process.argv.slice(2);
  const settings = loadSettings();
  const at = argv.indexOf("--port");
  if (at >= 0) settings.port = Number(argv[at + 1]);
  if (argv.includes("--check")) {
    const { items } = await checkPc(settings);
    for (const i of items) console.log(`${i.ok ? "ok     " : "MISSING"}  ${i.label}: ${i.detail}${i.ok ? "" : `  (needed for ${i.needFor})`}`);
    return;
  }
  if (!isLoopbackAddress(settings.listen) && settings.listen !== "localhost" && !settings.accessKey) {
    console.error(`Settings say to listen on ${settings.listen}, which other machines can reach, but no accessKey is set. Set one, or set listen back to 127.0.0.1.`);
    process.exit(2);
  }
  const url = `http://127.0.0.1:${settings.port}/`;
  const ping = async () => { try { const r = await fetch(`${url}api/app/ping`, { signal: AbortSignal.timeout(3000) }); return (await r.json()).app === APP_NAME; } catch { return false; } };
  if (await ping()) { // already running: a second copy would mark the first one's jobs as failed
    console.log(`Already running at ${url}`);
    if (argv.includes("--open")) openBrowser(url);
    return;
  }
  // take the port before the job files are touched, so that two copies started together cannot both recover them
  const probe = http.createServer();
  await new Promise((resolve, reject) => { probe.once("error", reject); probe.listen(settings.port, settings.listen, () => probe.close(resolve)); })
    .catch((e) => { console.error(`Port ${settings.port} cannot be used (${e.code || e.message}). Change "port" in the settings or start with --port.`); process.exit(2); });
  const { server, api, library } = await createApp({ settings });
  server.listen(settings.port, settings.listen, () => {
    api.startWatcher();
    library.start();
    writeJsonFile(path.join(settings.dataDir, "server.json"), { pid: process.pid, port: settings.port, url, startedAt: new Date().toISOString() });
    console.log(`Finetuner is running. Open ${url}`);
    console.log("Leave this window open. Closing it stops the program and any training it started.");
    if (argv.includes("--open")) openBrowser(url);
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.join(APP_ROOT, "server.mjs")) await main();
