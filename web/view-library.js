// Library: every model and every tokenizer the program knows, adding more, and trying a tokenizer on your own text.
import { el, set, api, post, toast, fail, act, ask, modal, icon, browse, segmented, num, short, expert, modelList } from "/ui.js";
import { textModels } from "/models.js";

const SIGN = { llm: ["chat", "#0a84ff", "#0a3f8f", "Text"], image: ["photo", "#ff375f", "#7a0f2a", "Pictures"], video: ["film", "#bf5af2", "#4a1470", "Video"], audio: ["wave", "#30b653", "#0d4a22", "Sound"] };
const STATUS = { "ready": ["Ready", "good"], "on-hetzner": ["In cloud backup", "blue"], "needs-trainer": ["Needs a trainer", "warn"], "needs-weights": ["Needs full weights", "warn"], "not-supported": ["Cannot be trained", "bad"], "unpack": ["Unpack, then teach", "blue"] };
const glyph = (kind) => { const [sign, a, b] = SIGN[kind] || SIGN.llm; return el("div", { class: "glyph", style: `--hue:${a};--hue-2:${b}` }, icon(sign, 22)); };

export default async function libraryView({ root, arg, every, alive }) {
  const tab = arg === "tokenizers" ? "tokenizers" : "models";
  root.append(el("div", { class: "head" }, el("div", {}, el("h1", {}, "Library"), el("p", {}, "The models that can learn, and the tokenisers that cut text into pieces for them.")),
    segmented([["models", "Models"], ["tokenizers", "Tokenisers"]], tab, (v) => { location.hash = `#/library/${v}`; }, "Models or tokenisers")));
  return tab === "models" ? models(root, alive) : tokenizers(root, every, alive);
}

// ---------------------------------------------------------------- models
async function models(root, alive) {
  let kind = "llm", only = !expert(), find = "";
  const out = el("div", { class: "stack" }), grid = el("div", { class: "tiles" });
  let data = [], mine = [], found = [], pulls = {};
  const load = async (refresh) => {
    const [a, b] = await Promise.all([modelList(refresh), api("/api/models")]);
    data = a.models; pulls = a.pulled || {}; mine = b.mine; found = b.found || [];
  };
  async function add() {
    const path = await browse({ title: "Choose a model: a folder, or a .gguf file", want: "model", pick: "any", confirm: "Add this model" });
    if (!path) return;
    const { model } = await post("/api/models/inspect", { path });
    if (!model.ok) { toast(`${model.name}: ${model.why}`, true); return; }
    await post("/api/models/add", { path: model.path });
    toast(`Added ${model.name}`);
    await load(); draw();
  }
  function details(m) {
    const box = modal(m.name);
    const rows = [["Where", m.path], ["Family", m.familyLabel || m.arch], ["Format", m.format], ["Size on disk", m.gb ? `${m.gb} GB` : null], ["Parameters", m.paramsB ? `${m.paramsB} billion` : null], ["Number type", m.dtype],
      ...Object.entries(m.details || {}).map(([k, v]) => [k[0].toUpperCase() + k.slice(1), v])].filter(([, v]) => v !== null && v !== undefined && v !== "");
    const st = m.pull && pulls[m.pull.key];
    box.show(
      el("p", {}, m.mine ? (m.ok ? m.note : m.why) : m.reason),
      el("div", { class: "scroll" }, el("table", {}, el("tbody", {}, rows.map(([k, v]) => el("tr", {}, el("th", {}, k), el("td", { style: "overflow-wrap:anywhere" }, String(v))))))),
      st && !["done", "failed"].includes(st.status) ? el("p", { class: "soft" }, `Pulling: ${st.pct || 0}% ${st.message || ""}`) : null,
      el("div", { class: "row end" },
        m.path && m.format !== "safetensors" ? act("Copy its tokeniser to the library", async () => { await post("/api/tokenizers/add", { path: m.path, name: m.name }); toast("Added to the tokeniser library"); }) : null,
        m.status === "on-hetzner" && m.pull ? act(`Pull from the backup (${m.pull.gb} GB)`, async () => { await post("/api/finetune/pull", { key: m.pull.key }); toast("Pulling started"); box.close(); }, { disabled: m.pullCheck && !m.pullCheck.ok }) : null,
        m.trainWith?.key && pulls[m.trainWith.key] ? act("Remove the local copy", async () => { if (await ask("Remove the local copy?", "It stays in the backup and can be pulled again.", "Remove", { danger: true })) { await post(`/api/finetune/local/${encodeURIComponent(m.trainWith.key)}/remove`); await load(true); draw(); box.close(); } }, { class: "danger" }) : null,
        m.mine ? act("Take off this list", async () => { await post("/api/models/remove", { path: m.path }); await load(); draw(); box.close(); }) : null));
  }
  const tile = (m) => {
    const [label, tone] = m.mine ? (m.ok ? ["Ready", "good"] : ["Cannot be trained", "bad"]) : STATUS[m.status] || [m.status, ""];
    return el("button", { type: "button", class: "tile", onclick: () => details(m) },
      el("div", { class: "row", style: "flex-wrap:nowrap" }, glyph(m.mine ? "llm" : m.kind), el("div", { style: "min-width:0" }, el("div", { class: "name" }, m.name), el("div", { class: "soft small" }, [m.familyLabel || m.arch, m.gb ? `${m.gb} GB` : ""].filter(Boolean).join(", ")))),
      el("div", { class: "row" }, el("span", { class: `pill ${tone}` }, label), m.format === "gguf" ? el("span", { class: "pill" }, "GGUF") : null, m.mine ? el("span", { class: "pill blue" }, "Added by you") : null));
  };
  function draw() {
    if (!alive()) return;
    const q = find.toLowerCase();
    const match = (m) => !q || `${m.name} ${m.familyLabel || m.arch || ""} ${m.where || ""}`.toLowerCase().includes(q);
    // text: what is on this PC by the program's own search, plus the originals that are in the backup
    let rows = data.filter((m) => m.kind === kind && !mine.some((x) => x.path === m.path));
    if (kind === "llm") {
      const all = textModels({ found, mine, registry: data });
      rows = [...[...all.ready, ...all.search, ...all.gguf, ...all.unpack, ...all.no].map((m) => ({ ...m, kind: "llm", status: m.ok ? "ready" : m.unpack ? "unpack" : "not-supported", reason: m.why || m.note })),
        ...all.backup.map((b) => ({ name: b.name, kind: "llm", status: "on-hetzner", path: b.path, gb: b.gb, pull: { key: b.key, gb: b.gb }, pullCheck: b.check, trainWith: { key: b.key }, reason: "The original is in your cloud backup: bring it back to teach it." }))];
    }
    const listed = rows.filter((m) => (!only || m.status === "ready") && match(m)).sort((a, b) => Number(b.status === "ready") - Number(a.status === "ready") || a.name.localeCompare(b.name));
    set(grid, el("button", { type: "button", class: "tile add", onclick: () => add().catch(fail) }, icon("plus", 30), el("b", {}, "Add a model"), el("span", { class: "small" }, "Browse to a folder or a .gguf file")),
      kind === "llm" ? mine.filter(match).map(tile) : null, listed.map(tile));
  }
  root.append(out);
  set(out, el("p", { class: "soft" }, "Looking through the model folders. The first time takes about half a minute."));
  await load();
  set(out,
    el("div", { class: "row" }, segmented(Object.entries(SIGN).map(([k, v]) => [k, v[3]]), kind, (v) => { kind = v; draw(); }, "Kind of model"),
      el("input", { type: "search", class: "grow", style: "max-width:320px", placeholder: "Find a model", "aria-label": "Find a model", oninput: (e) => { find = e.target.value; draw(); } }),
      el("label", { class: "check small" }, el("input", { type: "checkbox", checked: only, onchange: (e) => { only = e.target.checked; draw(); } }), "Only the ones ready to train"),
      el("span", { class: "grow" }), act("Look again", async () => { await load(true); draw(); }, { class: "ghost" })),
    grid);
  draw();
}

// ---------------------------------------------------------------- tokenizers
async function tokenizers(root, every, alive) {
  const have = el("div", { class: "tiles" }), more = el("div", { class: "stack" }), results = el("div", { class: "stack" });
  const chosen = new Set(), wanted = new Set();
  let lib = { have: [], available: [] }, drawn = "";
  const text = el("textarea", { rows: 3, value: "The auditor's report under IFRS 16 was signed on 3 March 2026. E = mc², naïve café, 12,450.75 INR.", "aria-label": "Text to cut into pieces" });

  async function run() {
    const ids = [...chosen];
    if (!ids.length) { set(results, el("p", { class: "soft small" }, "Tick up to four tokenisers above to see how each cuts this text.")); return; }
    const { results: got } = await post("/api/tokenizers/encode", { ids, text: text.value });
    set(results, got.map((r) => el("div", { class: "panel flat" }, el("div", { class: "row between" }, el("h3", {}, lib.have.find((t) => t.id === r.id)?.name || r.id), r.error ? null : el("span", { class: "pill blue" }, `${num(r.count)} tokens`)),
      r.error ? el("div", { class: "note bad" }, r.error) : el("div", { class: "pieces" }, r.pieces.map((p, i) => el("span", { title: `token ${r.ids[i]}` }, p))))));
  }
  const addFrom = async (want, pick, title) => {
    const path = await browse({ title, want, pick, confirm: "Add its tokeniser" });
    if (!path) return;
    await post("/api/tokenizers/add", { path });
    toast("Added");
    await load();
  };
  async function load() {
    lib = await api("/api/tokenizers");
    const key = JSON.stringify(lib);
    if (key === drawn || !alive()) return;
    drawn = key;
    set(have, el("button", { type: "button", class: "tile add", onclick: () => addFrom("model", "any", "Choose a model folder or a .gguf file").catch(fail) }, icon("folder", 28), el("b", {}, "Add from a model"), el("span", { class: "small" }, "Takes the tokeniser out of a folder or .gguf")),
      lib.have.map((t) => el("button", { type: "button", class: "tile", "aria-pressed": String(chosen.has(t.id)), title: t.source, onclick: (e) => {
        if (chosen.has(t.id)) chosen.delete(t.id); else { if (chosen.size >= 4) { toast("Four at a time is the most"); return; } chosen.add(t.id); }
        e.currentTarget.setAttribute("aria-pressed", String(chosen.has(t.id)));
        run().catch(fail);
      } }, el("span", { class: "tick" }, icon("check", 14, 2.6)), el("div", { class: "name" }, t.name), el("div", {}, el("span", { class: "figure" }, t.vocab ? short(t.vocab) : "–"), el("span", { class: "soft small" }, " words")), el("div", { class: "soft small", style: "overflow-wrap:anywhere" }, t.source))));
    const waiting = lib.available.filter((a) => a.job && a.job.state !== "failed");
    set(more, lib.available.length ? el("section", { class: "panel" }, el("div", { class: "row between" }, el("h2", {}, "Get more"), el("span", { class: "soft small" }, `${lib.available.length} from Hugging Face, the data files only`)),
      el("div", { class: "grid", style: "grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:8px" }, lib.available.map((a) => el("label", { class: "check note", title: a.repo },
        el("input", { type: "checkbox", checked: wanted.has(a.id), disabled: !!a.job && a.job.state !== "failed", onchange: (e) => { e.target.checked ? wanted.add(a.id) : wanted.delete(a.id); } }),
        el("span", { class: "grow" }, a.name, el("span", { class: a.job?.state === "failed" ? "bad small" : "soft small", style: "display:block" }, a.job ? (a.job.state === "failed" ? a.job.error : a.job.state) : `about ${a.mb} MB`))))),
      el("div", { class: "row" },
        act([icon("download", 16), "Download the ticked ones"], async () => { if (!wanted.size) throw new Error("tick some first"); await post("/api/tokenizers/download", { ids: [...wanted] }); wanted.clear(); await load(); }, { class: "primary" }),
        act(`Download all (about ${lib.available.reduce((n, a) => n + a.mb, 0)} MB)`, async () => { await post("/api/tokenizers/download", { ids: lib.available.map((a) => a.id) }); await load(); }),
        waiting.length ? el("span", { class: "soft small" }, `${waiting.length} still downloading`) : null)) : null);
  }
  root.append(have,
    el("section", { class: "panel" }, el("h2", {}, "See how text is cut up"), el("p", { class: "soft small" }, "A model reads text in pieces. Fewer pieces for the same text means it reads more in one go."), text,
      el("div", { class: "row" }, act("Cut it up", run, { class: "primary" })), results),
    more);
  await load();
  await run();
  await every(load, 3000);
}
