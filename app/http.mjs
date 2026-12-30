// Small web-server pieces: JSON in and out, static files, and the rules for who may ask.
// Who may ask: a page on this PC needs nothing. A request from another machine needs the access key.
// A request that changes something must come from this program's own page (Origin), so that a web page you happen to
// visit cannot drive the program behind your back, and the Host header must be a name this server really answers to.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";

export function sendJson(res, code, obj) {
  if (res.headersSent) return res.end();
  const body = Buffer.from(JSON.stringify(obj));
  res.writeHead(code, { "Content-Type": "application/json; charset=utf-8", "Content-Length": body.length, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" });
  res.end(body);
}

export function readBody(req, maxBytes = 1_000_000) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on("data", (c) => {
      size += c.length;
      if (size > maxBytes) { reject(new Error("the request is too large")); req.destroy(); return; }
      chunks.push(c);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}
export async function readJson(req, maxBytes) {
  const text = await readBody(req, maxBytes);
  if (!text.trim()) return {};
  const v = JSON.parse(text);
  if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error("the request must be a JSON object");
  return v;
}

const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json", ".json": "application/json; charset=utf-8", ".png": "image/png", ".ico": "image/x-icon" };

// Only plain file names directly inside web/ are ever served.
export function serveStatic(res, webDir, pathname) {
  const name = pathname.slice(1);
  if (!/^[A-Za-z0-9_][A-Za-z0-9._-]*$/.test(name)) return false;
  const type = TYPES[path.extname(name).toLowerCase()];
  if (!type) return false;
  let body;
  try { body = fs.readFileSync(path.join(webDir, name)); } catch { return false; }
  res.writeHead(200, { "Content-Type": type, "Content-Length": body.length, "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer" });
  res.end(body);
  return true;
}

export const isLoopbackAddress = (a) => a === "::1" || /^(::ffff:)?127\./.test(String(a || ""));
const hostName = (h) => String(h || "").toLowerCase().replace(/:\d+$/, "").replace(/^\[|\]$/g, "");
const LOCAL_NAMES = new Set(["localhost", "127.0.0.1", "::1"]);

export function ownNames(extra = []) {
  const names = new Set([...LOCAL_NAMES, os.hostname().toLowerCase(), `${os.hostname().toLowerCase()}.local`, ...extra.map((x) => String(x).toLowerCase())]);
  for (const list of Object.values(os.networkInterfaces())) for (const i of list || []) names.add(String(i.address).toLowerCase().split("%")[0]);
  return names;
}

const same = (a, b) => {
  const x = crypto.createHash("sha256").update(String(a)).digest(), y = crypto.createHash("sha256").update(String(b)).digest();
  return crypto.timingSafeEqual(x, y);
};
export const cookieOf = (req, name) => {
  for (const part of String(req.headers.cookie || "").split(";")) {
    const i = part.indexOf("=");
    if (i > 0 && part.slice(0, i).trim() === name) { try { return decodeURIComponent(part.slice(i + 1).trim()); } catch { return ""; } }
  }
  return "";
};

// -> { ok } or { ok: false, code, reason }
export function mayAsk(req, { accessKey = "", names = ownNames(), allowRemote = false }) {
  const local = isLoopbackAddress(req.socket?.remoteAddress);
  const host = String(req.headers.host || "");
  if (!names.has(hostName(host))) return { ok: false, code: 421, reason: "this server does not answer to that host name" };
  if (!local) {
    if (!allowRemote || !accessKey) return { ok: false, code: 403, reason: "this program only answers on the PC it runs on" };
    const given = req.headers["x-access-key"] || cookieOf(req, "ftkey");
    if (!given || !same(given, accessKey)) return { ok: false, code: 401, reason: "an access key is needed" };
  }
  if (!["GET", "HEAD"].includes(req.method)) {
    const origin = req.headers.origin;
    if (origin && origin.toLowerCase() !== `http://${host.toLowerCase()}` && origin.toLowerCase() !== `https://${host.toLowerCase()}`) return { ok: false, code: 403, reason: "that request came from another web page" };
    if (req.headers["sec-fetch-site"] === "cross-site") return { ok: false, code: 403, reason: "that request came from another web page" };
  }
  return { ok: true, local };
}
