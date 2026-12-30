// Small things every view uses: making elements, talking to the program, dialogs, icons, corpus artwork and the
// file picker for this PC. Text from files and programs is always put in as text, never as HTML.
export const $ = (s, at = document) => at.querySelector(s);
function fill(n, props, children) {
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.setAttribute("class", v);
    else if (k === "style") n.setAttribute("style", v);
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k in n && k !== "list" && !(n instanceof SVGElement)) n[k] = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat(Infinity)) if (c !== null && c !== undefined && c !== false) n.append(c instanceof Node ? c : String(c));
  return n;
}
export const el = (tag, props, ...children) => fill(document.createElement(tag), props, children);
export const sv = (tag, props, ...children) => fill(document.createElementNS("http://www.w3.org/2000/svg", tag), props, children);
export const set = (node, ...children) => { node.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false)); return node; };

// ---------------------------------------------------------------- the program
export async function api(path, { method = "GET", body } = {}) {
  let res;
  try { res = await fetch(path, { method, headers: body === undefined ? {} : { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) }); }
  catch { throw new Error("The Finetuner program is not answering. Start it with start.cmd."); }
  let j = null;
  try { j = await res.json(); } catch { /* not JSON */ }
  if (res.status === 401) { location.href = "/login.html"; throw new Error("sign in first"); }
  if (!res.ok || j?.status === "error") throw new Error(j?.response || `the program answered ${res.status}`);
  return j;
}
export const post = (path, body = {}) => api(path, { method: "POST", body });
// The first look through the model folders can take half a minute, so pages draw first and take the list when it
// arrives. "known" is the last list that arrived.
export const known = { models: null };
export const modelList = async (refresh) => (known.models = await api(`/api/finetune/models${refresh ? "?refresh=1" : ""}`));
export function upload(url, file, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", url);
    x.upload.onprogress = (e) => { if (e.lengthComputable) onProgress?.(e.loaded / e.total); };
    x.onload = () => { let j = null; try { j = JSON.parse(x.responseText); } catch { /* not JSON */ } x.status < 300 && j?.status !== "error" ? resolve(j) : reject(new Error(j?.response || `the upload failed (${x.status})`)); };
    x.onerror = () => reject(new Error("the upload was cut off"));
    x.send(file);
  });
}
// dropped folders are walked; only the first folder level is kept, as the Finetuner reads it
async function entriesOf(entry, top) {
  if (entry.isFile) return [{ file: await new Promise((res, rej) => entry.file(res, rej)), folder: top }];
  const out = [], reader = entry.createReader();
  for (;;) {
    const some = await new Promise((res, rej) => reader.readEntries(res, rej));
    if (!some.length) break;
    for (const e of some) out.push(...(await entriesOf(e, top || entry.name)));
  }
  return out;
}
export async function droppedFiles(dt) {
  const entries = [...(dt.items || [])].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...(dt.files || [])].map((file) => ({ file, folder: "" }));
  const all = [];
  for (const e of entries) all.push(...(e.isDirectory ? await entriesOf(e, e.name) : [{ file: await new Promise((res, rej) => e.file(res, rej)), folder: "" }]));
  return all;
}
export const pickedFiles = (list) => [...list].map((file) => ({ file, folder: (file.webkitRelativePath || "").split("/").length > 1 ? file.webkitRelativePath.split("/")[0] : "" }));

// a drop zone with Attach buttons; onFiles gets [{file, folder}]
export function attachZone(onFiles, { title = "Drop files or whole folders here", accept } = {}) {
  const files = el("input", { type: "file", multiple: true, hidden: true, accept, onchange: (e) => { const f = pickedFiles(e.target.files); e.target.value = ""; if (f.length) onFiles(f); } });
  const folder = el("input", { type: "file", multiple: true, hidden: true, onchange: (e) => { const f = pickedFiles(e.target.files); e.target.value = ""; if (f.length) onFiles(f); } });
  folder.setAttribute("webkitdirectory", "");
  const zone = el("div", { class: "drop" },
    el("div", { class: "glyph", style: "--hue:#0a84ff;--hue-2:#0a3f8f" }, icon("clip", 22)),
    el("h3", {}, title),
    el("div", { class: "row", style: "justify-content:center" },
      el("button", { type: "button", class: "primary", onclick: () => files.click() }, icon("clip", 16), "Attach files"),
      el("button", { type: "button", onclick: () => folder.click() }, icon("folder", 16), "Attach a folder")),
    files, folder);
  for (const t of ["dragenter", "dragover"]) zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("over"); });
  for (const t of ["dragleave", "drop"]) zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove("over"); });
  zone.addEventListener("drop", async (e) => { const f = await droppedFiles(e.dataTransfer); if (f.length) onFiles(f); });
  return zone;
}

// ---------------------------------------------------------------- words
export const num = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString("en-GB"));
export const short = (n) => (n === null || n === undefined ? "–" : n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}k` : num(n));
export const when = (iso) => (iso ? new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "never");
export const duration = (s) => (s === null || s === undefined ? "" : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : s < 48 * 3600 ? `${(s / 3600).toFixed(1)} hours` : `${Math.round(s / 86400)} days`);
export const bytes = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round((n || 0) / 1e3))} KB`);
export const fileName = (p) => String(p || "").split(/[\\/]/).filter(Boolean).pop() || "";

export function toast(text, bad = false) {
  let t = $("#toast");
  if (!t) t = el("div", { id: "toast", role: "status" });
  const host = document.querySelector("dialog[open]") || document.body; // a toast behind a dialog would not be seen
  if (t.parentNode !== host) host.append(t);
  t.textContent = text;
  t.className = bad ? "bad" : "";
  t.hidden = false;
  clearTimeout(t.timer);
  t.timer = setTimeout(() => { t.hidden = true; }, bad ? 12000 : 4500);
}
export const fail = (e) => toast(e.message || String(e), true);
// a button that shows it is working, and says what went wrong
export function act(label, fn, props = {}) {
  const b = el("button", { type: "button", ...props }, label);
  b.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    b.disabled = true;
    try { await fn(); } catch (e) { fail(e); } finally { b.disabled = false; }
  });
  return b;
}

// a model's answer as headings, lists and paragraphs: always as text, never as HTML
export function prose(text) {
  const blocks = [];
  let list = null;
  for (const raw of String(text || "").split("\n")) {
    const line = raw.replace(/\*\*|__|`/g, "").trim();
    const item = /^([-*•]|\d+[.)])\s+(.*)$/.exec(line);
    if (item) { if (!list) { list = el("ul"); blocks.push(list); } list.append(el("li", {}, item[2])); continue; }
    list = null;
    if (!line || /^-{3,}$/.test(line)) continue;
    blocks.push(line.startsWith("#") ? el("h3", {}, line.replace(/^#+\s*/, "")) : el("p", {}, line));
  }
  return el("div", { class: "advice" }, blocks);
}

// ---------------------------------------------------------------- dialogs
export function modal(title, { wide = false, onClose } = {}) {
  const body = el("div", { class: "dlg-body" });
  const heading = el("h2", {}, title);
  const dlg = el("dialog", { class: wide ? "wide" : "", "aria-label": title });
  const close = () => dlg.close();
  dlg.append(el("div", { class: "dlg-head" }, heading, el("button", { type: "button", class: "icon", "aria-label": "Close", onclick: close }, icon("x", 16))), body);
  dlg.addEventListener("close", () => { const t = $("#toast", dlg); if (t) document.body.append(t); dlg.remove(); onClose?.(); });
  document.body.append(dlg);
  dlg.showModal();
  return { dlg, body, close, title: (t) => { heading.textContent = t; }, show: (...c) => set(body, ...c) };
}
export function ask(title, text, yes = "Yes", { danger = false } = {}) {
  return new Promise((resolve) => {
    let answer = false;
    const m = modal(title, { onClose: () => resolve(answer) });
    m.show(el("p", {}, text), el("div", { class: "row end" },
      el("button", { type: "button", onclick: m.close }, "Cancel"),
      el("button", { type: "button", class: danger ? "danger" : "primary", onclick: () => { answer = true; m.close(); } }, yes)));
  });
}

// ---------------------------------------------------------------- icons (24 x 24, drawn with lines)
const PATHS = {
  home: "M3 11.5 12 4l9 7.5M5.5 10v10h13V10M10 20v-6h4v6",
  play: "M8 5.5v13l11-6.5z",
  layers: "M12 3 3 8l9 5 9-5zM3 12.5l9 5 9-5M3 17l9 5 9-5",
  chart: "M4 4v16h16M7.5 15l3.5-4 3 2.5L19 7",
  box: "M12 3l8 4.5v9L12 21l-8-4.500v-9zM4 7.500l8 4.500 8-4.500M12 12v9",
  cloud: "M7 18.500a4.500 4.500 0 0 1-.5-9A6 6 0 0 1 18 9.500a4.500 4.500 0 0 1 -.5 9z",
  chip: "M7 7h10v10H7zM10 10h4v4h-4zM9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4",
  plus: "M12 5v14M5 12h14",
  check: "M5 12.500l4.500 4.500L19 7.500",
  x: "M6 6l12 12M18 6 6 18",
  clip: "M20 11.500 12 19.500a5 5 0 0 1-7-7l8.500-8.500a3.300 3.300 0 0 1 4.700 4.700L10 17.200a1.600 1.600 0 0 1-2.300-2.300L15 7.500",
  folder: "M3 6.500A1.500 1.500 0 0 1 4.500 5H9l2 2.500h8.500A1.500 1.500 0 0 1 21 9v9a1.500 1.500 0 0 1-1.500 1.500h-15A1.500 1.500 0 0 1 3 18z",
  file: "M6 3h8l5 5v13H6zM14 3v5h5",
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM20.500 20.500 16 16",
  back: "M15 5l-7 7 7 7",
  next: "M9 5l7 7-7 7",
  up: "M12 19V5M6 11l6-6 6 6",
  down: "M12 5v14M6 13l6 6 6-6",
  download: "M12 4v11M7 11l5 5 5-5M5 20h14",
  trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13",
  stop: "M7 7h10v10H7z",
  gear: "M12 15.200a3.200 3.200 0 1 0 0-6.400 3.200 3.200 0 0 0 0 6.400zM12 2.500v3M12 18.500v3M21.500 12h-3M5.500 12h-3M18.700 5.300l-2.100 2.100M7.400 16.600l-2.100 2.100M18.700 18.700l-2.100-2.100M7.400 7.400 5.300 5.300",
  scales: "M12 4v16M8 20h8M5 7h14M5 7l-3 7a3 3 0 0 0 6 0zM19 7l-3 7a3 3 0 0 0 6 0z",
  atom: "M12 13.500a1.500 1.500 0 1 0 0-3 1.500 1.500 0 0 0 0 3zM12 21c2.200 0 4-4 4-9s-1.800-9-4-9-4 4-4 9 1.800 9 4 9zM4.200 16.500c1.100 1.900 5.500 1.400 9.800-1.100s6.900-6.100 5.800-8-5.500-1.400-9.800 1.100-6.900 6.100-5.800 8zM4.200 7.500c-1.100 1.900 1.500 5.500 5.800 8s8.700 3 9.800 1.100-1.500-5.500-5.800-8-8.700-3-9.800-1.100z",
  pages: "M8 3h9l3 3v12H8zM5 7H4v14h11v-1M11 9h6M11 13h6",
  book: "M4 5a2 2 0 0 1 2-2h14v15H6a2 2 0 0 0-2 2zM4 20a2 2 0 0 0 2 2h14v-4",
  photo: "M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M15.500 9.500h.01",
  film: "M4 4h16v16H4zM8 4v16M16 4v16M4 9h4M4 15h4M16 9h4M16 15h4",
  wave: "M3 12h2M7 8v8M11 4v16M15 7v10M19 10v4M21 12h.01",
  chat: "M4 5h16v11H10l-5 4v-4H4z",
  code: "M9 7l-5 5 5 5M15 7l5 5-5 5",
  work: "M4 8h16v12H4zM9 8V5h6v3M4 13h16",
  globe: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM3 12h18M12 3c3 3 3 15 0 18-3-3-3-15 0-18z",
  health: "M12 20s-8-4.500-8-10.500A4.500 4.500 0 0 1 12 7a4.500 4.500 0 0 1 8 2.500C20 15.500 12 20 12 20z",
  spark: "M12 3l2.200 6.800L21 12l-6.800 2.200L12 21l-2.200-6.800L3 12l6.800-2.200z",
};
export const ICONS = Object.keys(PATHS);
export const icon = (name, size = 20, width = 1.7) => sv("svg", { viewBox: "0 0 24 24", width: size, height: size, fill: "none", stroke: "currentColor", "stroke-width": width, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, sv("path", { d: PATHS[name] || PATHS.spark }));

// ---------------------------------------------------------------- what a corpus looks like
export const HUES = { indigo: ["#5e5ce6", "#1d1a6b"], blue: ["#0a84ff", "#062e6f"], cyan: ["#32ade6", "#06405c"], teal: ["#19b6a3", "#05433d"], green: ["#30b653", "#0a3d1c"], amber: ["#ff9f0a", "#6b3400"], rose: ["#ff375f", "#66071c"], violet: ["#bf5af2", "#3d1160"], slate: ["#8e8e93", "#2c2c31"] };
const hash = (s) => { let h = 2166136261; for (const c of String(s)) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };
export function identity(c) {
  const words = `${c.name} ${c.id}`.toLowerCase();
  const guess = c.kind === "media" ? ["photo", "rose"]
    : /account|tax|law|legal|audit|regulat|statut|ifrs|compliance/.test(words) ? ["scales", "amber"]
      : c.kind === "papers" || /scien|paper|research|arxiv|physic|chem|bio/.test(words) ? ["atom", "cyan"]
        : /code|program/.test(words) ? ["code", "green"] : /health|medic|clinic/.test(words) ? ["health", "rose"]
          : c.kind === "records" ? ["scales", "amber"] : null;
  const rest = ["indigo", "blue", "teal", "green", "violet", "rose"];
  return { icon: c.icon || guess?.[0] || "pages", colour: c.colour && HUES[c.colour] ? c.colour : guess?.[1] || rest[hash(c.id || c.name) % rest.length] };
}
export const hueStyle = (colour) => `--hue:${HUES[colour][0]};--hue-2:${HUES[colour][1]}`;

// every corpus gets its own picture: its colour, its sign, and orbits whose shape comes from its name
export function art(c, { title = true, badge = null, mosaic = [], banner = false } = {}) {
  const { icon: sign, colour } = identity(c);
  const [hi, lo] = HUES[colour];
  let seed = hash(c.id || c.name || "new") || 1;
  const rand = () => { seed = (Math.imul(seed, 48271) >>> 0) % 2147483647 || 7; return (seed % 1000) / 1000; };
  const id = `g${hash((c.id || c.name || "new") + colour + Math.random())}`;
  const cx = 215 + rand() * 60, spot = rand(), cy = banner ? 90 : 45 + spot * 45, tilt = rand() * 180; // a banner shows only the middle band
  const stop = (offset, color, opacity) => sv("stop", { offset, "stop-color": color, "stop-opacity": opacity });
  const orbits = Array.from({ length: 5 }, (_, i) => sv("ellipse", { cx, cy, rx: 34 + i * 30, ry: (34 + i * 30) * (0.28 + rand() * 0.34), fill: "none", stroke: "#fff", "stroke-opacity": 0.26 - i * 0.036, "stroke-width": 1, transform: `rotate(${tilt + i * (6 + rand() * 20)} ${cx} ${cy})` }));
  const stars = Array.from({ length: 22 }, () => sv("circle", { cx: rand() * 320, cy: rand() * 180, r: 0.5 + rand() * 1.5, fill: "#fff", "fill-opacity": 0.2 + rand() * 0.55 }));
  const picture = sv("svg", { viewBox: "0 0 320 180", preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true" },
    sv("defs", {},
      sv("linearGradient", { id: `${id}a`, x1: 0, y1: 0, x2: 1, y2: 1 }, stop("0", lo, 1), stop("1", "#07070a", 1)),
      sv("radialGradient", { id: `${id}b` }, stop("0", hi, 0.95), stop("1", hi, 0)),
      sv("linearGradient", { id: `${id}c`, x1: 0, y1: 0, x2: 0, y2: 1 }, stop("0.4", "#000", 0), stop("1", "#000", 0.66))),
    sv("rect", { width: 320, height: 180, fill: `url(#${id}a)` }),
    sv("g", { class: "art" },
      sv("circle", { cx, cy, r: 120, fill: `url(#${id}b)` }),
      sv("circle", { cx: 20 + rand() * 90, cy: 150 + rand() * 40, r: 90, fill: `url(#${id}b)`, opacity: 0.45 }),
      ...orbits, ...stars,
      sv("g", { transform: `translate(${cx - 30} ${cy - 30}) scale(2.5)`, fill: "none", stroke: "#fff", "stroke-width": 1.15, "stroke-linecap": "round", "stroke-linejoin": "round" }, sv("path", { d: PATHS[sign] || PATHS.pages }))),
    sv("rect", { width: 320, height: 180, fill: `url(#${id}c)` }));
  return el("div", { class: "cover" }, picture,
    mosaic.length >= 3 ? el("div", { class: "mosaic" }, mosaic.slice(0, 8).map((src) => el("img", { src, alt: "", loading: "lazy" }))) : null,
    badge ? el("span", { class: "pill badge" }, badge) : null,
    title ? el("div", { class: "title" }, c.name) : null);
}

// a ring split into shares: [{ value, color }]
export function ring(parts, { size = 68, width = 9, label } = {}) {
  const total = parts.reduce((n, p) => n + (p.value || 0), 0);
  const r = (size - width) / 2, C = 2 * Math.PI * r;
  const out = sv("svg", { class: "ring", width: size, height: size, viewBox: `0 0 ${size} ${size}`, role: "img", "aria-label": label || "" },
    sv("circle", { cx: size / 2, cy: size / 2, r, fill: "none", stroke: "var(--panel-3)", "stroke-width": width }));
  let at = 0;
  for (const p of parts) {
    if (!total || !p.value) continue;
    const len = Math.max(1.5, (p.value / total) * C - (parts.filter((x) => x.value).length > 1 ? 2 : 0));
    out.append(sv("circle", { cx: size / 2, cy: size / 2, r, fill: "none", stroke: p.color, "stroke-width": width, "stroke-dasharray": `${len} ${C - len}`, "stroke-dashoffset": -at, transform: `rotate(-90 ${size / 2} ${size / 2})` }, sv("title", {}, `${p.name}: ${num(p.value)}`)));
    at += (p.value / total) * C;
  }
  return out;
}
export const legend = (items) => el("div", { class: "legend" }, items.map((i) => el("span", {}, el("i", { style: `background:${i.color}` }), i.name, i.value !== undefined ? el("b", { style: "color:var(--ink)" }, short(i.value)) : null)));

// ---------------------------------------------------------------- picking a place on this PC
// pick: "folder" | "file" | "any". want: "folder" | "model" | "docs" (which files are listed). -> a path, or null
export function browse({ title = "Choose a place on this PC", want = "folder", pick = "folder", start = "", confirm = "Choose" } = {}) {
  return new Promise((resolve) => {
    let answer = null, at = start, chosen = null;
    const m = modal(title, { onClose: () => resolve(answer) });
    const list = el("div", { class: "browser" });
    const where = el("input", { type: "text", "aria-label": "Path", placeholder: "Paste a path, or click below", onkeydown: (e) => { if (e.key === "Enter") { e.preventDefault(); go(where.value.trim()); } } });
    const up = el("button", { type: "button", class: "icon", "aria-label": "Up one folder" }, icon("up", 16));
    const use = el("button", { type: "button", class: "primary", onclick: () => { answer = chosen || (pick === "file" ? null : at); if (answer) m.close(); } }, confirm);
    const make = pick === "folder" ? act("New folder", async () => {
      if (!at) throw new Error("open a drive or folder first");
      const name = window.prompt("Name of the new folder");
      if (name) go((await post("/api/app/mkdir", { path: at, name })).path);
    }) : null;
    async function go(path) {
      try {
        const r = await api(`/api/app/browse?want=${want}&path=${encodeURIComponent(path)}`);
        at = r.path; chosen = null; where.value = at;
        up.disabled = r.parent === null;
        up.onclick = () => go(r.parent || "");
        use.disabled = pick === "file" || !at;
        set(list, r.entries.map((e) => {
          const b = el("button", { type: "button", "aria-pressed": "false", title: e.path }, icon(e.dir ? "folder" : "file", 17), el("span", { class: "name" }, e.name), e.dir ? null : el("small", {}, bytes(e.size)));
          const select = () => { for (const x of list.children) x.setAttribute("aria-pressed", "false"); b.setAttribute("aria-pressed", "true"); chosen = e.path; use.disabled = false; };
          if (e.dir) b.addEventListener("click", () => go(e.path));
          else { b.addEventListener("click", select); b.addEventListener("dblclick", () => { select(); use.click(); }); }
          return b;
        }), r.entries.length ? null : el("div", { class: "empty" }, "Nothing to show in this folder."), r.more ? el("p", { class: "soft small", style: "padding:10px 14px" }, "This folder is very large: only the first part is listed. Paste the path you want above.") : null);
      } catch (e) { fail(e); }
    }
    m.show(el("div", { class: "row", style: "flex-wrap:nowrap" }, up, where), list,
      el("div", { class: "row between" }, el("span", {}, make), el("div", { class: "row" },
        el("span", { class: "soft small" }, pick === "file" ? "Click a file" : pick === "any" ? "Click a file, or open a folder and choose it" : "Open the folder you want"),
        el("button", { type: "button", onclick: m.close }, "Cancel"), use)));
    go(at);
  });
}
// a text box for a path with a Browse button beside it
export function pathField(label, { value = "", help, placeholder = "", want = "folder", pick = "folder", onchange, title } = {}) {
  const input = el("input", { type: "text", value, placeholder, onchange: () => onchange?.(input.value.trim()) });
  const node = el("label", { class: "field" }, label,
    el("div", { class: "row", style: "flex-wrap:nowrap" }, input,
      el("button", { type: "button", onclick: async (e) => { e.preventDefault(); const p = await browse({ title: title || label, want, pick, start: "" }); if (p) { input.value = p; onchange?.(p); } } }, "Browse")),
    help ? el("span", { class: "help" }, help) : null);
  return { node, input, get value() { return input.value.trim(); }, set value(v) { input.value = v; } };
}

export const segmented = (options, value, onpick, label) => {
  const box = el("div", { class: "seg", role: "group", "aria-label": label || "Choose" }, options.map(([v, text]) => el("button", { type: "button", "aria-pressed": String(v === value), onclick: () => { for (const b of box.children) b.setAttribute("aria-pressed", "false"); box.children[options.findIndex((o) => o[0] === v)].setAttribute("aria-pressed", "true"); onpick(v); } }, text)));
  return box;
};

// ---------------------------------------------------------------- beginner or expert
export const mode = () => (localStorage.getItem("ft.mode") === "expert" ? "expert" : "beginner");
export const setMode = (m) => { localStorage.setItem("ft.mode", m); dispatchEvent(new Event("ft:mode")); };
export const expert = () => mode() === "expert";
