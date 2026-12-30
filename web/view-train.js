// Training, in four steps: the model, the corpus, the settings and where to save, then review and start.
// Beginner shows one step at a time and explains it. Expert shows all four on one page with every setting.
// Text goes through the corpus trainers (/api/corpora/<id>/train); pictures, video and sound go through the
// Finetuner's own recipes (/api/finetune), fed from a corpus.
import { el, set, api, post, toast, fail, act, icon, art, pathField, browse, modal, segmented, num, short, duration, fileName, expert, known, modelList } from "/ui.js";
import { load, book, corpusDialog, attachDialog, settingsForm, sizeOf } from "/corpus.js";
import { prepStatus } from "/prep.js";
import { modelRows, sortRows, wholeExperts } from "/models.js";
import { rentPanel, rentNeeds } from "/rent-flow.js";
import { mediaList } from "/media-lines.js";
import { RENTABLE_MEDIA } from "/rentable.js";
import { TECHNIQUES, isFull, fullNeedGB, fullMaxB } from "/methods.js";
import { qaDialog } from "/qa.js";
import { modelOf, cardsNeeded, rentalFor, diskGBFor, largestOn, sayParams } from "/size.js";

const STEPS = [["Model", "What learns"], ["Corpus", "What it learns from"], ["Settings", "How, and where to save"], ["Review", "Check and start"]];
const MODALITY = [["llm", "Text"], ["image", "Pictures"], ["video", "Video"], ["audio", "Sound"]];
const SIGN = { llm: "chat", image: "photo", video: "film", audio: "wave" };
const HUE = { llm: ["#0a84ff", "#0a3f8f"], image: ["#ff375f", "#7a0f2a"], video: ["#bf5af2", "#4a1470"], audio: ["#30b653", "#0d4a22"] };
const PRESETS = { "Quick try": { maxDocs: "100", epochs: "1" }, "Recommended": { maxDocs: "1000", epochs: "1" }, "Everything new": { maxDocs: "0", epochs: "1" } };
const glyph = (kind) => el("div", { class: "glyph", style: `--hue:${HUE[kind][0]};--hue-2:${HUE[kind][1]}` }, icon(SIGN[kind], 22));
const tick = () => el("span", { class: "tick" }, icon("check", 14, 2.6));

const unpacking = new Map(); // copies being unpacked: path -> { run, pct, stage, error }; kept while moving between pages
const coming = new Map(); // models on their way back from the cloud backup: key -> { status, pct, error }
const arriving = (key) => { const p = coming.get(key); return p && p.status !== "failed" ? p : null; };
const fresh = () => ({ step: 0, where: "pc", what: "teach", modality: "llm", model: null, picked: "", corpus: "", settings: {}, save: true, saveTo: "", size: "s50", params: "7B", tokenizer: "new", over: {}, order: [], jobName: "" });
let S = (() => { try { return { ...fresh(), ...JSON.parse(sessionStorage.getItem("ft.train") || "{}") }; } catch { return fresh(); } })();
const keep = () => sessionStorage.setItem("ft.train", JSON.stringify(S));

let view = null; // the Train page now on screen, so that a model arriving shows even after moving between pages
async function follow(key, name) {
  for (;;) {
    await new Promise((done) => setTimeout(done, 2000));
    const now = (await api(`/api/finetune/pulls/${encodeURIComponent(key)}`).catch(() => null))?.pull;
    if (!now) continue;
    coming.set(key, now);
    if (now.status === "done" || now.status === "failed") break;
    view?.progress();
  }
  const now = coming.get(key);
  if (now.status === "failed") { toast(`${name} did not come back: ${now.error}`, true); view?.progress(); return; }
  coming.delete(key);
  toast(`${name} is back`);
  await view?.arrived().catch(fail);
}

export default async function trainView({ root, arg, alive }) {
  const [corpora, mine, settings] = await Promise.all([load(), api("/api/models").catch(() => ({ mine: [], cardMiB: 0 })), api("/api/app/settings").catch(() => ({ settings: {} }))]);
  if (!alive()) return;
  view = {
    progress: () => { if (alive() && !document.querySelector("dialog[open]") && document.activeElement?.type !== "search") draw(); },
    arrived: async () => {
      if (!alive()) return;
      await reloadModels();
      data.models = (await api("/api/finetune/models?refresh=1")).models || [];
      data.flux2 = await api("/api/media/flux2").catch(() => null);
      view.progress();
    },
  };
  const data = { ...corpora, models: known.models?.models || [], mine: mine.mine || [], found: mine.found || [], backup: mine.backup || {}, cardMiB: mine.cardMiB, cards: mine.cards || 1, modelsError: "", looking: !known.models };
  data.flux2 = await api("/api/media/flux2").catch(() => null);
  if (!alive()) return;
  if (!S.saveTo) S.saveTo = settings.settings.saveFolder || "";
  const corpus = () => data.corpora.find((c) => c.id === S.corpus) || null;
  if (arg) {
    const c = data.corpora.find((x) => x.id === arg);
    if (c) {
      S = { ...fresh(), saveTo: S.saveTo, corpus: c.id };
      if (c.kind === "media") { S.modality = "image"; S.model = { id: "auto", name: "Chosen for your files", kind: "image" }; S.step = 0; }
      else if (c.method === "scratch") { S.what = "scratch"; S.step = 2; }
      else {
        const base = c.baseModel && [...data.mine, ...data.found, ...data.models].find((m) => m.path === c.baseModel);
        if (c.baseModel) S.model = { path: c.baseModel, name: base?.name || fileName(c.baseModel), kind: "llm", format: /\.gguf$/i.test(c.baseModel) ? "gguf" : "folder", note: base?.note || "" };
        S.step = S.model ? 2 : 0;
      }
    }
    history.replaceState(null, "", "#/train");
  }
  if (S.corpus && !corpus()) S.corpus = "";

  const media = () => S.what === "teach" && S.modality !== "llm";
  const method = () => (S.what === "scratch" ? "scratch" : "finetune");
  const usable = (c) => (media() ? c.kind === "media" : c.kind !== "media");
  // which of the four ways a model you have is taught; a search model is taught one way only
  const taught = () => method() === "finetune" && !media() && !S.model?.task;
  const setting = (key, fallback) => S.settings.finetune?.[key] ?? corpus()?.training?.finetune?.[key] ?? fallback;
  const technique = () => (taught() ? setting("technique", "lora") : "lora");
  // how the chosen text model sits against this PC's card
  const info = () => {
    const hit = [...data.mine, ...data.found].find((x) => x.path === S.model?.path) || {};
    const gb = S.model?.gb || hit.gb || 0, paramsB = hit.paramsB || gb / 2, format = S.model?.format || hit.format;
    const moe = !!(S.model?.moe || /qwen4_?moe|qwen3_5_?moe/i.test(hit.arch || "")), room = ((data.cardMiB * 1048576) / 1e9) * 0.82;
    const fits16 = !data.cardMiB || paramsB * 2 <= room, fits4 = format !== "gguf" && !wholeExperts(hit.arch, S.model?.name || hit.name) && paramsB * 0.62 <= room;
    const full = isFull(technique()), fullGB = full ? fullNeedGB(paramsB, setting("optimizer", "adamw_torch_fused")) : 0;
    const here = !S.model?.remoteOnly && (full ? !moe && format !== "gguf" && (!data.cardMiB || fullGB <= (data.cardMiB * 1048576) / 1e9) : moe || fits16 || fits4);
    return { gb, paramsB, moe, format, fits16, fits4, full, fullGB, unpacked: !!hit.unpacked, repo: S.model?.repo || hit.repo || "", here };
  };
  // ---- a model built from nothing: what the chosen size is, and what training it takes
  const scratchValues = () => ({ ...Object.fromEntries(data.schema.scratch.map((s) => [s.key, s.default])), ...(corpus()?.training?.scratch || {}), ...(S.settings.scratch || {}), size: S.size, params: S.params });
  const cardGB = () => (data.cardMiB * 1048576) / 1e9;
  // -> { model, here, rent: { cardGB, cards } or null } or { error }
  function sized() {
    const p = scratchValues();
    try {
      const model = modelOf(p), opts = { vocab: Number(p.vocab), ctx: Number(p.ctx), batch: Number(p.batch), precision: p.precision };
      const here = !model.custom || !data.cardMiB || cardsNeeded(model, { ...opts, cardGB: cardGB() }).cards <= data.cards;
      return { model, opts, here, rent: rentalFor(model, opts) };
    } catch (e) { return { error: e.message, here: false, rent: null }; }
  }
  function sizeLine() {
    const z = sized();
    if (z.error) return z.error;
    const { model, opts } = z;
    const what = `${sayParams(model.params)} parameters, ${model.shape.kind === "moe" ? "mixture of experts, " : ""}${model.shape.layers} layers.`;
    if (z.here) return `${what} This PC can train it.`;
    const big = cardsNeeded(model, { ...opts, cardGB: 80 }).cards;
    return `${what} ${Number.isFinite(big) ? `Needs about ${num(big)} cards of 80 GB.` : "Needs bigger cards than are sold today."} This PC can build up to about ${sayParams(largestOn(cardGB()))}.`;
  }
  // a picture or video model taught by this program's own trainer (rented, or FLUX.2 here), not by the Finetuner's plan
  const direct = () => (media() ? S.model?.direct || "" : "");
  const where = () => {
    if (media()) return direct() === "rent" ? "rent" : "pc";
    if (method() === "finetune") return S.model && !info().here ? "rent" : S.where === "cluster" ? "pc" : S.where;
    const z = sized();
    if (S.where === "cluster") return "cluster";
    if (S.where === "pc" && z.here) return "pc";
    return z.rent ? "rent" : "cluster";
  };
  const stepDone = [() => (S.what === "scratch" ? !sized().error : !!S.model), () => !!corpus() && usable(corpus()), () => stepDone[0]() && stepDone[1](), () => false];
  const summaryOf = [
    () => (S.what === "scratch" ? (S.size !== "custom" ? `New model, size ${S.size}` : sized().model ? `New model, ${sayParams(sized().model.params)} parameters` : "New model") : S.model?.name || "Not chosen"),
    () => corpus()?.name || "Not chosen",
    () => (where() === "cluster" ? "Made ready for a cluster" : where() === "rent" ? "On a rented GPU" : S.save ? `Save to the ${fileName(S.saveTo) || "chosen"} folder` : "Kept with the run"),
    () => "",
  ];

  const page = el("div", { class: "stack wide" });
  root.append(page);
  let media_ = { batch: "", plan: null, caps: null, error: "", starting: false }, form = null, formMethod = "";
  const list = { kind: "write", by: "name", find: "", open: new Set() }; // how the model list is being looked at

  const change = (patch) => { Object.assign(S, patch); keep(); draw(); };
  // at: "pc" or "rent"; picked: which line of the list was pressed
  const chooseModel = (m, at = m.remoteOnly ? "rent" : "pc", picked = "") => {
    S.model = m;
    const i = m.kind === "llm" ? info() : null, ft = { ...(S.settings.finetune || {}) };
    if (i) { delete ft.bits; if (!i.moe && !i.fits16 && i.fits4) ft.bits = "4"; }
    change({ model: m, picked, over: {}, order: [], where: at, settings: { ...S.settings, finetune: ft } });
  };
  // a model that is not on this PC, or too big for it: a rented machine fetches it from Hugging Face
  async function useRemote(repo, picked = "", pcToo = false) {
    const m = await post("/api/originals/use", { repo });
    chooseModel({ path: m.path, name: m.name, kind: "llm", format: "folder", repo: m.repo, gb: m.gb, moe: m.moe, remoteOnly: true, pcToo }, "rent", picked);
    toast(`${m.name} will train on a rented GPU`);
  }
  function askRepo({ picked = "", help = "Nothing big is downloaded to this PC. The rented machine fetches the model itself.", instead = null } = {}) {
    const input = el("input", { type: "text", placeholder: "maker/name, for example Qwen/Qwen3.8-27B" });
    const d = modal("Rented GPU: which model on Hugging Face?");
    d.show(el("p", { class: "soft" }, help), instead ? el("div", { class: "row" }, act(`Train ${instead.name}`, async () => { await instead.go(); d.close(); }, { class: "primary" })) : null,
      el("label", { class: "field" }, instead ? "Or the name of this exact copy, if it is on Hugging Face" : "Its name on Hugging Face", input),
      el("div", { class: "row end" }, el("button", { type: "button", onclick: d.close }, "Cancel"), act("Use this name", async () => { await useRemote(input.value.trim(), picked); d.close(); }, { class: instead ? "" : "primary" })));
  }
  // a packed copy is unpacked once into 16-bit, keeping its own weights, then taught like any model
  async function reloadModels() { const mine = await api("/api/models"); data.mine = mine.mine; data.found = mine.found; }
  async function unpack(m, picked = "") {
    const state = { pct: 0, stage: "starting" };
    unpacking.set(m.path, state); draw();
    try {
      let r = await post("/api/models/unpack", { path: m.path });
      let folder = r.folder;
      if (!folder) {
        folder = r.run.info.to;
        for (;;) {
          await new Promise((done) => setTimeout(done, 2000));
          const now = (await api(`/api/runs/${r.run.id}`)).run;
          state.run = now.id; state.pct = now.progress?.percent || 0; state.stage = now.progress?.stage || now.status;
          if (now.status === "done") break;
          if (["failed", "stopped"].includes(now.status)) throw new Error(now.error || "unpacking was stopped");
          if (alive()) draw();
        }
      }
      unpacking.delete(m.path);
      if (!alive()) return;
      await reloadModels();
      const made = data.mine.find((x) => x.path.toLowerCase() === folder.toLowerCase());
      chooseModel({ path: folder, name: made?.name || m.name, kind: "llm", format: "folder" }, "pc", picked);
      toast(`${m.name} is unpacked and ready to teach`);
    } catch (e) { state.error = e.message; if (alive()) draw(); toast(e.message, true); }
  }

  // ------------------------------------------------------------ the text models: one line each, the same two buttons on every line
  const chosenIs = (e) => (S.picked ? S.picked === e.id : !!S.model && !!e.path && S.model.path === e.path);
  async function teachHere(e) {
    const h = e.here;
    if (h.type === "use") return chooseModel({ path: h.m.path, name: h.m.name, kind: "llm", format: h.m.format, note: h.m.note || "", task: h.m.task }, "pc", e.id);
    if (h.type === "original") return chooseModel({ path: h.m.path, name: h.name, kind: "llm", format: "folder", task: h.m.task }, "pc", e.id);
    if (h.type === "unpack") return unpack(h.m, e.id);
    return bringBack(h.key, h.name, h.gb);
  }
  async function bringBack(key, name, gb) {
    // asked first: how much comes down and what is left on the disk afterwards
    const { check } = await api(`/api/finetune/pulls/${encodeURIComponent(key)}`);
    const d = modal(`Bring back ${name}?`);
    d.show(el("p", { class: "soft" }, check.ok ? `${check.needGB} GB comes down from your cloud backup. The disk has ${check.freeGB} GB free, so ${check.afterGB} GB will be left.` : check.reason),
      el("div", { class: "row end" }, el("button", { type: "button", onclick: d.close }, "No"), act("Bring it back", async () => {
        await post("/api/finetune/pull", { key });
        coming.set(key, { status: "starting", pct: 0 }); d.close(); draw(); follow(key, name);
      }, { class: "primary", disabled: !check.ok })));
  }
  async function rentIt(e, repo = e.rent.repo) {
    const local = [...data.mine, ...data.found].find((m) => m.ok && m.format === "folder" && m.repo === repo);
    if (local) return chooseModel({ path: local.path, name: local.name, kind: "llm", format: "folder", task: local.task, repo }, "rent", e.id);
    await useRemote(repo, e.id, e.here.type !== "none"); // the line's "This PC" button still works too
  }
  function rentPressed(e) {
    if (!e.rent.repo) return askRepo({ picked: e.id, help: "A rented machine downloads the model from Hugging Face, and I do not know this one's name there." });
    if (e.rent.changed) return askRepo({ picked: e.id, help: `A rented machine downloads models from Hugging Face, so this copy's own changes would not be there. ${e.rent.original} is the model it was made from.`, instead: { name: e.rent.original, go: () => rentIt(e) } });
    return rentIt(e);
  }
  function statusOf(e) {
    const h = e.here;
    if (h.type === "use") return ["Ready here", "good"];
    if (h.type === "original") return [`Teaches the ${h.name} folder`, "good"];
    if (h.type === "unpack") {
      const s = unpacking.get(h.m.path);
      return s && !s.error ? [`Unpacking ${s.pct || 0}%`, "busy"] : s?.error ? [s.error, "bad"] : [`Unpacks first, ${h.gb} GB of disk`, ""];
    }
    if (h.type === "pull") {
      const p = arriving(h.key);
      return p ? [`Coming back ${p.pct || 0}%`, "busy"] : h.check && !h.check.ok ? [h.check.reason, "bad"] : [`In your backup, ${h.gb} GB`, ""];
    }
    return [h.why, "off"];
  }
  function modelLine(e, { name, size = "", more = null, version = false, detail = "" }) {
    const [text, tone] = statusOf(e), on = chosenIs(e), at = where();
    const busy = tone === "busy" || (e.here.type === "pull" && e.here.check && !e.here.check.ok);
    const button = (key, label, run, off) => {
      const b = act(label, async () => run(), { "aria-pressed": String(on && at === key), disabled: off });
      b.setAttribute("aria-label", `${label}: ${name}${detail ? `, ${detail}` : ""}`);
      return b;
    };
    return el("div", { class: `mrow${version ? " version" : ""}${on ? " picked" : ""}` },
      el("div", { class: "mname" }, el("b", { title: e.path || e.rent.repo }, name), el("span", { class: `mstate ${tone}` }, [detail, text].filter(Boolean).join(" · "))),
      el("span", { class: "msize" }, size),
      button("pc", "This PC", () => teachHere(e), e.here.type === "none" || busy),
      button("rent", "Rented GPU", () => rentPressed(e), !!e.rent.no),
      el("span", { class: "mmore" }, more));
  }
  function textList() {
    const { groups, other } = modelRows({ found: data.found, mine: data.mine, registry: data.models, backup: data.backup, cardMiB: data.cardMiB });
    const host = el("div", { class: "models" });
    const fill = () => {
      const want = list.find.trim().toLowerCase();
      const shown = sortRows(groups, list.by).filter((g) => g.kind === list.kind && (!want || [g.name, ...g.entries.map((e) => e.what)].join(" ").toLowerCase().includes(want)));
      set(host, shown.map((g) => {
        const [first, ...rest] = g.entries;
        const open = list.open.has(g.key) || rest.some(chosenIs);
        const more = rest.length ? el("button", { type: "button", class: "ghost", "aria-expanded": String(open), onclick: () => { if (open) list.open.delete(g.key); else list.open.add(g.key); fill(); } }, `${rest.length} more`, icon(open ? "up" : "down", 13)) : null;
        const about = (e) => [e.what, e.main ? "" : e.packing].filter(Boolean).join(", ");
        const fuller = first.here.type === "use" && first.packing !== "16-bit" && rest.some((e) => !e.what && e.here.type === "pull");
        return [modelLine(first, { name: g.name, size: g.size, more, detail: [about(first), fuller ? "16-bit original in your backup" : ""].filter(Boolean).join(", ") }),
          open ? rest.map((e) => modelLine(e, { name: e.what || "Same model", detail: e.packing, version: true })) : null];
      }), shown.length ? null : el("p", { class: "soft mnone" }, "Nothing by that name."));
    };
    fill();
    const known_ = groups.some((g) => g.entries.some(chosenIs));
    const kindOfFile = (m) => (/page-reading/.test(m.why) ? "page reader" : /picture/.test(m.why) ? "picture model" : /forecasting/.test(m.why) ? "forecasting model" : m.why);
    return el("div", { class: "stack" },
      el("div", { class: "row between" },
        el("div", { class: "row" }, segmented([["write", "Writing"], ["search", "Search"]], list.kind, (v) => { list.kind = v; draw(); }, "Writing or search models"),
          el("input", { type: "search", style: "width:200px", placeholder: "Find a model", "aria-label": "Find a model", value: list.find, oninput: (ev) => { list.find = ev.target.value; fill(); } }),
          segmented([["name", "By name"], ["size", "By size"]], list.by, (v) => { list.by = v; draw(); }, "Order")),
        el("div", { class: "row" }, el("button", { type: "button", onclick: () => addModel().catch(fail) }, icon("folder", 15), "Add from this PC"),
          el("button", { type: "button", onclick: () => askRepo() }, icon("cloud", 15), "Add from Hugging Face"))),
      S.model && !known_ ? el("p", { class: "note blue" }, `Chosen: ${S.model.name}${where() === "rent" ? ", on a rented GPU" : ""}`) : null,
      host,
      other.length ? el("details", {}, el("summary", {}, `${other.length} files that are not writing models`), el("p", { class: "soft small" }, other.map((m) => `${m.name} (${kindOfFile(m)})`).join(", "))) : null);
  }

  // ------------------------------------------------------------ 1. the model
  function fitPill(m) {
    if (!m.paramsB || !data.cardMiB) return null;
    const card = (data.cardMiB * 1048576) / 1e9;
    if (m.paramsB * 2 <= card * 0.82) return el("span", { class: "pill good" }, "Fits your card");
    if (m.format !== "gguf" && m.paramsB * 0.62 <= card * 0.82) return el("span", { class: "pill warn" }, "Fits in 4-bit");
    return el("span", { class: "pill warn" }, "Large for your card");
  }
  // pictures, video and sound: a few models each, as tiles
  function modelTile(m, { kind }) {
    const chosen = S.model && S.model.id === m.id;
    const ready = m.status === "ready";
    const away = m.status === "on-hetzner" ? m.pull : null, p = away && arriving(away.key);
    return el("button", { type: "button", class: "tile", "aria-pressed": String(!!chosen), disabled: !ready && (!away || !!p), title: m.reason,
      onclick: () => (away ? bringBack(away.key, m.name, away.gb).catch(fail) : chooseModel({ id: m.id, name: m.name, kind, format: m.format, note: m.note || "", task: m.task })) }, tick(),
      el("div", { class: "row", style: "flex-wrap:nowrap" }, glyph(kind), el("div", { style: "min-width:0" }, el("div", { class: "name" }, m.name), el("div", { class: "soft small" }, [m.familyLabel || m.arch, m.gb ? `${m.gb} GB` : ""].filter(Boolean).join(", ")))),
      el("div", { class: "row" }, ready ? fitPill(m) : el("span", { class: `pill ${away ? "warn" : "bad"}` }, p ? `Coming back ${p.pct || 0}%` : away ? `Bring back, ${away.gb} GB` : "Not ready"), m.format === "gguf" ? el("span", { class: "pill" }, "GGUF") : null),
      !ready && !away ? el("div", { class: "soft small" }, m.why || m.reason) : null);
  }
  async function addModel() {
    const path = await browse({ title: "Choose a model: a folder, or a .gguf file", want: "model", pick: "any", confirm: "Use this model" });
    if (!path) return;
    const { model } = await post("/api/models/inspect", { path });
    if (!model.ok) { toast(`${model.name}: ${model.why}`, true); return; }
    await post("/api/models/add", { path: model.path });
    data.mine = (await api("/api/models")).mine;
    chooseModel({ path: model.path, name: model.name, kind: "llm", format: model.format, note: model.note });
  }
  function modelStep() {

    const what = el("div", { class: "tiles", style: "grid-template-columns:repeat(auto-fit,minmax(260px,1fr))" },
      [["teach", "Teach a model you have", "It keeps what it knows and learns your material. The usual choice.", "spark"], ["scratch", "Build a new model from scratch", "It starts knowing nothing, at any size you like. Needs far more material and time.", "atom"]].map(([key, title, help, sign]) =>
        el("button", { type: "button", class: "tile", "aria-pressed": String(S.what === key), onclick: () => change({ what: key, model: key === "scratch" ? null : S.model, picked: key === "scratch" ? "" : S.picked, modality: "llm" }) }, tick(),
          el("div", { class: "glyph", style: "--hue:#5e5ce6;--hue-2:#1d1a6b" }, icon(sign, 22)), el("div", { class: "name" }, title), el("div", { class: "soft small" }, help))));
    if (S.what === "scratch") {
      const sizes = data.schema.scratch.find((s) => s.key === "size").options;
      const tok = el("select", { onchange: (e) => change({ tokenizer: e.target.value }) }, el("option", { value: "new" }, "Build a new one from the corpus"));
      api("/api/tokenizers").then((t) => { for (const x of t.have) tok.append(el("option", { value: `lib:${x.id}` }, `${x.name}${x.vocab ? ` (${short(x.vocab)} words)` : ""}`)); tok.value = S.tokenizer; }).catch(fail);
      const line = el("p", { class: "note blue", role: "status" }, S.size === "custom" ? sizeLine() : "");
      const typed = el("input", { type: "text", value: S.params, placeholder: "for example 7B, 70B or 1T", oninput: (e) => { S.params = e.target.value; keep(); line.textContent = sizeLine(); }, onchange: () => change({}) });
      return el("div", { class: "stack" }, what, el("h3", {}, "How big"),
        el("div", { class: "tiles" }, sizes.map(([v, label]) => el("button", { type: "button", class: "tile", "aria-pressed": String(S.size === v), onclick: () => change({ size: v }) }, tick(), el("div", { class: "figure" }, v === "custom" ? "Any" : v), el("div", { class: "soft small" }, v === "custom" ? "Type the number of parameters" : label.replace(/^[^(]*\(|\)$/g, ""))))),
        S.size === "custom" ? el("div", { class: "stack tight" }, el("label", { class: "field", style: "max-width:460px" }, "How many parameters", typed), line) : null,
        el("label", { class: "field", style: "max-width:460px" }, "Tokeniser (how text is cut into pieces)", tok, el("span", { class: "help" }, "Building a new one is the right choice unless you want to compare models. Browse them under Library.")));
    }
    let body;
    if (S.modality === "llm") body = textList();
    else if (S.modality !== "audio") {
      const auto = S.model?.id === "auto";
      body = [el("div", { class: "tiles" }, el("button", { type: "button", class: "tile", "aria-pressed": String(auto), onclick: () => chooseModel({ id: "auto", name: "Chosen for your files", kind: S.modality }) }, tick(), el("div", { class: "row" }, glyph(S.modality), el("div", { class: "name" }, "Choose for me")), el("div", { class: "soft small" }, "The program picks the usual model for your files, on this PC."))),
        mediaList({ models: data.models, kind: S.modality, flux2: data.flux2, on: auto ? "" : S.picked, at: where(), arriving, choose: chooseModel, bringBack: (key, name, gb) => bringBack(key, name, gb).catch(fail) })];
    } else {
      const listed = data.models.filter((m) => m.kind === S.modality && (m.status === "ready" || (m.status === "on-hetzner" && m.pull)));
      const later = expert() ? data.models.filter((m) => m.kind === S.modality && !listed.includes(m) && m.status !== "not-supported") : [];
      const auto = S.model?.id === "auto";
      body = [el("div", { class: "tiles" }, el("button", { type: "button", class: "tile", "aria-pressed": String(auto), onclick: () => chooseModel({ id: "auto", name: "Chosen for your files", kind: S.modality }) }, tick(), el("div", { class: "row" }, glyph(S.modality), el("div", { class: "name" }, "Choose for me")), el("div", { class: "soft small" }, "The program picks the usual model for your files.")),
        listed.map((m) => modelTile(m, { kind: S.modality }))),
        later.length ? el("details", {}, el("summary", {}, `${later.length} more that cannot train yet`), el("p", { class: "soft small" }, "Each says why."), el("div", { class: "tiles" }, later.map((m) => modelTile(m, { kind: S.modality })))) : null];
    }
    return el("div", { class: "stack" }, what,
      el("div", { class: "row between" }, el("h3", {}, "Which model"), segmented(MODALITY, S.modality, (v) => change({ modality: v, model: null, picked: "" }), "What kind of model")),
      data.modelsError ? el("div", { class: "note warn" }, data.modelsError) : null,
      data.looking ? el("p", { class: "note blue", role: "status" }, S.modality === "llm" ? "Still checking which originals are in your cloud backup." : "Looking through the model folders on this PC. The first time takes about half a minute.") : null,
      body,
      S.model?.note ? el("div", { class: "note blue" }, S.model.note) : null);
  }

  // ------------------------------------------------------------ 2. the corpus
  function corpusStep() {
    const c = corpus();
    const clash = c && S.what === "teach" && !media() && c.state.inUse?.method === "finetune" && S.model?.path && c.state.inUse.base.toLowerCase() !== S.model.path.toLowerCase();
    return el("div", { class: "stack" },
      el("div", { class: "covers" }, data.corpora.filter(usable).map((x) => book(x, { pressed: x.id === S.corpus, onpick: () => change({ corpus: x.id, over: {}, order: [] }) })),
        el("button", { type: "button", class: "tile add", onclick: () => corpusDialog(data, null, { media: media(), baseModel: S.model?.path || "", onDone: async (made) => { Object.assign(data, await load()); change({ corpus: made.id }); } }) }, icon("plus", 30), el("b", {}, "New corpus"), el("span", { class: "small" }, "Attach files or point at a folder"))),
      c && usable(c) ? el("div", { class: "row" },
        el("span", {}, el("b", {}, c.name), el("span", { class: "soft" }, c.state.status?.built ? (c.kind === "media" ? ` holds ${num(sizeOf(c.state.status))} files.` : ` has ${num(c.state.status.waiting)} documents still to learn.`) : " is still being read.")),
        c.kind === "papers" ? null : el("button", { type: "button", onclick: () => attachDialog(c, async () => { Object.assign(data, await load()); draw(); }) }, icon("clip", 16), "Add documents")) : null,
      c && usable(c) && !media() ? prepWarning(c) : null,
      clash ? el("div", { class: "note warn" }, el("p", {}, `This corpus already has a model, built on ${fileName(c.state.inUse.base)}. Training carries on from it, so it needs the same base.`),
        el("div", { class: "row", style: "margin-top:8px" }, el("button", { type: "button", onclick: () => chooseModel({ path: c.state.inUse.base, name: fileName(c.state.inUse.base), kind: "llm", format: "folder" }) }, `Use ${fileName(c.state.inUse.base)}`), el("span", { class: "small" }, "or make a new corpus."))) : null);
  }

  // PDFs and scans that are not text yet would be left out of the training
  const prepKnown = new Map();
  function prepWarning(c) {
    const box = el("div");
    const show = (s) => set(box, s?.waiting ? el("div", { class: "note warn" },
      el("p", {}, `${num(s.waiting)} PDF${s.waiting === 1 ? " or scan is" : "s or scans are"} not prepared yet. Scanned pages are left out of training until ${s.waiting === 1 ? "it is" : "they are"}.`),
      el("div", { class: "row", style: "margin-top:8px" }, el("a", { class: "btn primary", href: `#/corpora/${c.id}/prep` }, "Prepare first"))) : null);
    if (prepKnown.has(c.id)) show(prepKnown.get(c.id));
    prepStatus(c.id).then((s) => { prepKnown.set(c.id, s); show(s); }).catch(() => {});
    return box;
  }

  // ------------------------------------------------------------ 3. settings and where to save
  function readForm() { if (form) { S.settings = { ...S.settings, [formMethod]: { ...(S.settings[formMethod] || {}), ...form.read() } }; keep(); } }
  // reads the card, processor and memory, and sets the training to run as fast as they allow
  function optimiseBox(m, values) {
    const base = m === "finetune" ? S.model?.path : "";
    const done = S.tuned && S.tuned.m === m && S.tuned.base === base ? S.tuned : null;
    const press = async () => {
      readForm();
      const current = { ...(corpus()?.training?.[m] || {}), ...(S.settings[m] || {}), ...(m === "scratch" ? { size: S.size, params: S.params } : {}) };
      const r = await post("/api/optimise", { method: m, base, settings: current });
      S.settings = { ...S.settings, [m]: { ...(S.settings[m] || {}), ...r.settings } };
      S.tuned = { m, base, pc: r.pc, changes: r.changes, notes: r.notes };
      form = null; // so that the old values on the page are not read back over the new ones
      draw();
      toast("Set for this PC");
    };
    const pc = done?.pc;
    const changed = (done?.changes || []).filter((x) => x.was !== x.value);
    const say = (x, v) => ((x.key === "resident" && v === "-1") || (x.key === "reserveGB" && v === "0") ? "automatic" : x.key === "bits" ? `${v}-bit` : v);
    return el("div", { class: "panel flat stack" },
      el("div", { class: "row between" },
        el("div", { class: "row", style: "flex-wrap:nowrap" }, el("div", { class: "glyph", style: "--hue:#30b0c7;--hue-2:#0b4a57" }, icon("spark", 22)),
          el("div", {}, el("h3", {}, "Optimise for this PC"), el("div", { class: "soft small" }, "Reads your graphics card, processor and memory, and sets the training to run as fast as they allow."))),
        act([icon("spark", 16), done ? "Check again" : "Optimise for this PC"], press, { class: "primary", disabled: m === "finetune" && !base })),
      m === "finetune" && !base ? el("p", { class: "soft small" }, "Pick a model first.") : null,
      pc?.card ? el("div", { class: "bignums" }, [[`${pc.card.totalGB} GB`, pc.card.name], [String(pc.cores || pc.threads), pc.cores ? `cores, ${pc.threads} threads${pc.cpu ? `: ${pc.cpu}` : ""}` : "processor threads"], [`${pc.ramGB} GB`, "memory"]].map(([v, l]) => el("div", {}, el("b", {}, v), el("span", {}, l)))) : null,
      changed.length ? el("div", { class: "scroll" }, el("table", {}, el("tbody", {}, changed.map((x) => el("tr", {}, el("th", {}, x.label), el("td", {}, el("span", { class: "faint" }, `${say(x, x.was)} to `), el("b", {}, say(x, x.value))), el("td", { class: "soft small" }, x.why)))))) : null,
      done?.changes.length ? el("p", { class: "soft small" }, changed.length ? (done.changes.length - changed.length === 1 ? "1 other setting was already right." : `${done.changes.length - changed.length} other settings were already right.`) : "Your settings are already right for this PC.") : null,
      done ? done.notes.map((n) => el("p", { class: "note blue" }, n)) : null,
      done?.changes.length ? el("p", { class: "soft small" }, "Worked out from the sizes, not timed. If the card runs out of memory anyway, the run halves the batch and carries on.") : null);
  }
  function textSettings() {
    const m = method(), c = corpus();
    const values = { ...(c?.training?.[m] || {}), ...(S.settings[m] || {}), ...(m === "scratch" ? { size: S.size, params: S.params, tokenizer: S.tokenizer } : {}) };
    // the way of training has its own tiles above, so it is not asked again here
    form = settingsForm({ ...data.schema, finetune: data.schema.finetune.filter((s) => s.key !== "technique") }, m, values);
    formMethod = m;
    form.box.addEventListener("change", () => { readForm(); if (m === "scratch") { S.size = S.settings.scratch.size; S.params = S.settings.scratch.params; S.tokenizer = S.settings.scratch.tokenizer; keep(); } });
    if (expert()) {
      const saved = JSON.parse(localStorage.getItem("ft.presets") || "{}");
      const all = { ...(m === "finetune" ? PRESETS : {}), ...(saved[m] || {}) };
      const preset = el("select", { "aria-label": "Preset", onchange: (e) => { const p = all[e.target.value]; if (p) { form.write(p); readForm(); toast(`${e.target.value} applied`); } e.target.value = ""; } }, el("option", { value: "" }, "Apply a preset…"), Object.keys(all).map((k) => el("option", { value: k }, k)));
      const json = el("textarea", { class: "mono", rows: 10, "aria-label": "Settings as JSON" });
      return el("div", { class: "stack" },
        where() === "pc" ? optimiseBox(m, values) : null,
        el("div", { class: "row" }, el("input", { type: "search", class: "grow", style: "max-width:340px", placeholder: "Find a setting", "aria-label": "Find a setting", oninput: (e) => form.search(e.target.value) }),
          el("div", { style: "width:220px" }, preset),
          act("Save as preset", async () => { const name = window.prompt("Name for this preset"); if (!name) return; saved[m] = { ...(saved[m] || {}), [name]: form.read() }; localStorage.setItem("ft.presets", JSON.stringify(saved)); draw(); })),
        form.box,
        el("details", { ontoggle: (e) => { if (e.target.open) json.value = JSON.stringify(form.read(), null, 2); } }, el("summary", {}, "The settings as JSON (copy, edit, paste)"), json,
          el("div", { class: "row", style: "margin-top:8px" }, act("Apply this JSON", async () => { form.write(JSON.parse(json.value)); readForm(); toast("Applied"); }))));
    }
    // beginner: one question
    const now = values.maxDocs ?? "1000";
    const waiting = c?.state.status?.waiting;
    const choose = (patch) => { S.settings = { ...S.settings, [m]: { ...(S.settings[m] || {}), ...patch } }; keep(); draw(); };
    form = null;
    return el("div", { class: "stack" }, el("h3", {}, "How much should it learn this time?"),
      el("div", { class: "tiles" }, [["100", "A quick try", "100 documents. See that everything works before a long run."], ["1000", "A normal run", "1,000 documents. Recommended."], ["0", "Everything new", waiting ? `All ${num(waiting)} documents still to learn. This can take very long.` : "Every document it has not learned."]].map(([v, title, help]) =>
        el("button", { type: "button", class: "tile", "aria-pressed": String(String(now) === v), onclick: () => choose({ maxDocs: v }) }, tick(), el("div", { class: "name" }, title), el("div", { class: "soft small" }, help)))),
      where() === "pc" ? optimiseBox(m, values) : null,
      el("p", { class: "soft small" }, "Everything else is set to safe values. Switch to Expert at the bottom left to change any of it."));
  }

  // pictures, video and sound: the Finetuner makes a plan from the corpus's files
  async function mediaPlan() {
    const c = corpus();
    if (!c || !S.model) return;
    if (direct()) return directFiles(c);
    try {
      const { batch } = await post(`/api/corpora/${c.id}/batch`);
      const { plan } = await post("/api/finetune/plan", { model: S.model.id, batch, name: S.jobName.trim(), overrides: S.over, order: S.order });
      const caps = await api(`/api/finetune/batches/${batch}/captions`).catch(() => null);
      media_ = { batch, plan, caps, error: "" };
    } catch (e) { media_ = { batch: "", plan: null, caps: null, error: e.message }; }
  }
  const ov = (j) => S.over[j.key] || {};
  const setOv = (j, patch) => { S.over = { ...S.over, [j.key]: { ...ov(j), ...patch } }; keep(); redrawMedia(); };
  let mediaHost = null;
  async function redrawMedia() { await mediaPlan(); if (alive() && mediaHost?.isConnected) set(mediaHost, mediaBody()); summaryRefresh(); }
  // for those, only the files and their captions are needed
  async function directFiles(c) {
    const spec = RENTABLE_MEDIA[S.model.family];
    try {
      const { batch } = await post(`/api/corpora/${c.id}/batch`);
      const caps = await api(`/api/finetune/batches/${batch}/captions`).catch(() => null);
      const folders = [...new Set((caps?.rows || []).map((r) => (r.name.includes("/") ? r.name.split("/")[0] : "")))];
      media_ = { batch, caps, error: "", plan: { jobs: folders.map((folder) => ({ kind: spec.kind, folder, key: folder, concept: "auto", trigger: S.over.direct?.trigger || "", focus: "" })) } };
    } catch (e) { media_ = { batch: "", plan: null, caps: null, error: e.message }; }
  }
  function directBody() {
    const spec = RENTABLE_MEDIA[S.model.family], v = S.over.direct || {};
    const put = (key, value) => { S.over = { ...S.over, direct: { ...v, ...S.over.direct, [key]: value } }; keep(); };
    const box = (label, key, fallback, help) => el("label", { class: "field" }, label, el("input", { type: "text", inputmode: "decimal", value: S.over.direct?.[key] ?? "", placeholder: String(fallback), onchange: (e) => put(key, e.target.value.trim()) }), el("span", { class: "help" }, help));
    return el("div", { class: "stack" },
      media_.error ? el("div", { class: "note warn" }, media_.error) : null,
      el("div", { class: "panel flat" }, el("h3", {}, "How much to train"), el("p", { class: "soft small" }, `Left empty, these are the usual ones for ${spec.name}. The trainer is ${spec.with}.`),
        el("div", { class: "grid" },
          box("Training steps", "steps", spec.steps, "More steps learn more, and take longer."),
          box("Learning rate", "lr", spec.lr, "How big each step is."),
          box("Size of the add-on (rank)", "rank", spec.rank, "Bigger holds more detail."),
          el("label", { class: "field" }, "Trigger word", el("input", { type: "text", maxlength: 40, value: S.over.direct?.trigger || "", placeholder: "the corpus name", onchange: (e) => put("trigger", e.target.value.trim()) }), el("span", { class: "help" }, "Used for files that have no caption.")))),
      captionsBlock());
  }
  function mediaBody() {
    if (direct()) return directBody();
    const p = media_.plan;
    if (media_.error) return el("div", { class: "note warn" }, media_.error);
    if (!p) return el("p", { class: "soft" }, "Looking at your files…");
    const jobs = p.jobs || [];
    const move = (j, d) => { const keys = jobs.map((x) => x.key), i = keys.indexOf(j.key), k = i + d; if (k < 0 || k >= keys.length) return; keys.splice(k, 0, keys.splice(i, 1)[0]); S.order = keys; keep(); redrawMedia(); };
    const field = (label, input) => el("label", { class: "field" }, label, input);
    return el("div", { class: "stack" },
      p.ok ? null : el("div", { class: "note bad" }, p.reason || "Nothing to train."),
      jobs.map((j, n) => {
        const picture = j.kind === "image" || j.kind === "video";
        return el("div", { class: "panel flat" },
          el("div", { class: "row between" }, el("label", { class: "check" }, el("input", { type: "checkbox", checked: j.enabled !== false, onchange: (e) => setOv(j, { skip: !e.target.checked }) }), el("h3", {}, j.group)),
            jobs.length > 1 ? el("div", { class: "row" }, el("button", { type: "button", class: "icon", "aria-label": "Train earlier", disabled: n === 0, onclick: () => move(j, -1) }, icon("up", 15)), el("button", { type: "button", class: "icon", "aria-label": "Train later", disabled: n === jobs.length - 1, onclick: () => move(j, 1) }, icon("down", 15))) : null),
          el("p", { class: "soft small" }, j.sentence),
          el("div", { class: "grid" },
            field("Name of the result", el("input", { type: "text", value: j.name, maxlength: 40, onchange: (e) => setOv(j, { name: e.target.value }) })),
            picture ? field("Trigger word (say it to call the result up)", el("input", { type: "text", value: j.trigger, maxlength: 40, onchange: (e) => setOv(j, { trigger: e.target.value }) })) : null,
            picture ? field("What it is for", el("select", { onchange: (e) => setOv(j, { concept: e.target.value }) }, [["auto", "Work it out"], ["person", "A person (their changing look)"], ["style", "A style"], ["motion", "Motion (video)"], ["object", "An object"], ["scene", "A scene or place"]].map(([v, t]) => el("option", { value: v, selected: (j.concept || "auto") === v }, t)))) : null,
            picture && expert() ? field("Focus note for the caption helper", el("input", { type: "text", value: j.focus || "", maxlength: 300, onchange: (e) => setOv(j, { focus: e.target.value }) })) : null),
          el("p", { class: "soft small" }, `Needs about ${Math.round((j.vramMiB || 0) / 1024)} GB of card memory.${j.estimate?.basis ? ` Time is ${j.estimate.basis}.` : ""}`),
          expert() ? el("p", { class: "mono soft" }, Object.entries(j.settings || {}).map(([k, v]) => `${k}=${v}`).join("  ")) : null,
          j.blocked ? el("div", { class: "note warn" }, `Cannot start yet: ${j.blocked}`) : null);
      }),
      captionsBlock(),
      (p.ignored || []).length ? el("details", {}, el("summary", {}, `${p.ignored.length} files are not used`), el("div", { class: "stack tight small" }, p.ignored.map((i) => el("div", {}, `${i.name}: ${i.reason}`)))) : null,
      (p.warnings || []).map((w) => el("div", { class: "note warn" }, w)));
  }
  function captionsBlock() {
    const caps = media_.caps, rows = caps?.rows || [];
    if (!rows.length) return null;
    const base = `/api/finetune/batches/${media_.batch}`;
    const save = async (name, body) => { try { await api(`${base}/captions/${encodeURIComponent(name)}`, { method: "PUT", body }); } catch (e) { fail(e); } await redrawMedia(); };
    const running = caps.run?.status === "running";
    const helper = async (redo) => {
      for (const j of (media_.plan?.jobs || []).filter((x) => (x.kind === "image" || x.kind === "video") && ov(x).skip !== true)) {
        await post(`${base}/captions/auto`, { group: j.folder, concept: j.concept, trigger: j.trigger, focus: j.focus, redo });
        for (;;) { await new Promise((r) => setTimeout(r, 1200)); const now = await api(`${base}/captions`); if (now.run?.status !== "running" || !alive()) break; }
      }
      await redrawMedia();
    };
    return el("div", { class: "panel flat" }, el("h3", {}, "Captions: what each picture or clip shows"),
      el("div", { class: "row" }, act([icon("spark", 15), "Write them for me"], () => helper(false), { disabled: running || !caps.canSee }), expert() ? act("Redo the written ones", () => helper(true), { disabled: running || !caps.canSee }) : null,
        caps.canSee ? null : el("span", { class: "soft small" }, `The caption helper is off: ${caps.cantSeeReason}. Files without a caption train with the trigger word only.`)),
      el("div", { class: "stack", style: "max-height:520px;overflow:auto" }, rows.map((r) => el("div", { class: "caption" },
        el("img", { src: `${base}/thumb/${encodeURIComponent(r.name)}`, alt: "", loading: "lazy" }),
        el("div", { class: "stack tight" }, el("span", { class: "small soft" }, r.name),
          el("textarea", { rows: 2, value: r.caption || "", "aria-label": `Caption of ${r.name}`, placeholder: "No caption: it trains with the trigger word only.", onchange: (e) => save(r.name, { text: e.target.value }) }),
          r.helperText && (r.source === "user" || r.source === "sidecar") ? el("div", {}, el("button", { type: "button", class: "ghost", onclick: () => save(r.name, { helper: true }) }, "Use the helper's")) : null)))));
  }

  function saveBlock() {
    const field = pathField("Folder", { value: S.saveTo, onchange: (v) => { S.saveTo = v; keep(); summaryRefresh(); }, title: "Where should the finished model be saved?" });
    return el("div", { class: "panel flat" }, el("h3", {}, "Where to save the finished model"),
      el("label", { class: "check" }, el("input", { type: "checkbox", checked: S.save, onchange: (e) => change({ save: e.target.checked }) }), "Save a copy to a folder I choose"),
      S.save ? field.node : null,
      el("p", { class: "soft small" }, media() ? "The result also goes into the model folders, ready to use." : "The run always keeps the result in its own folder too."));
  }
  function settingsStep() {
    if (!stepDone[0]() || !stepDone[1]()) return el("p", { class: "soft" }, "Choose a model and a corpus first.");
    if (media()) {
      mediaHost = el("div", { class: "stack" }, mediaBody());
      redrawMedia();
      if (direct()) return el("div", { class: "stack" }, mediaHost, saveBlock());
      return el("div", { class: "stack" }, el("label", { class: "field", style: "max-width:420px" }, "Name (optional)", el("input", { type: "text", value: S.jobName, maxlength: 40, placeholder: "named after your folders", onchange: (e) => { S.jobName = e.target.value; keep(); redrawMedia(); } })), mediaHost, saveBlock());
    }
    return el("div", { class: "stack" }, taught() ? howBlock() : null, whereBlock(), textSettings(), saveBlock());
  }
  // the four ways of teaching a model you have
  function howBlock() {
    const i = info(), now = technique();
    const pick = (key) => { readForm(); S.settings = { ...S.settings, finetune: { ...(S.settings.finetune || {}), technique: key } }; S.where = "pc"; change({}); };
    const signs = { lora: ["spark", ["#0a84ff", "#0a3f8f"]], fft: ["atom", ["#bf5af2", "#4a1470"]], dapt: ["pages", ["#30b0c7", "#0b4a57"]], sft: ["chat", ["#30b653", "#0d4a22"]] };
    const no = (key) => (isFull(key) && i.format === "gguf" ? "Needs the model's original folder, not a GGUF file." : isFull(key) && i.moe ? "Not possible for big expert models like this one: no single card can hold one for full training." : key === "sft" && i.format === "gguf" ? "Needs the model's original folder, not a GGUF file." : "");
    const most = data.cardMiB ? fullMaxB(cardGB(), setting("optimizer", "adamw_torch_fused")) : 0;
    return el("div", { class: "stack" }, el("h3", {}, "How should it learn?"),
      el("div", { class: "tiles pairs" }, TECHNIQUES.map(([key, name, help]) => el("button", { type: "button", class: "tile", "aria-pressed": String(now === key), disabled: !!no(key), onclick: () => pick(key) }, tick(),
        el("div", { class: "row", style: "flex-wrap:nowrap" }, el("div", { class: "glyph", style: `--hue:${signs[key][1][0]};--hue-2:${signs[key][1][1]}` }, icon(signs[key][0], 22)), el("div", { class: "name" }, name)),
        el("div", { class: "soft small" }, no(key) || help)))),
      isFull(now) ? el("p", { class: "note blue" }, `This model has about ${i.paramsB.toFixed(1)} billion parameters, so training every weight needs about ${Math.round(i.fullGB)} GB of card memory.${data.cardMiB ? ` Your ${Math.round(data.cardMiB / 1024)} GB card can train up to about ${most} billion in full.` : ""} The result is a whole new copy of the model, as large as the original.`) : null,
      now === "sft" ? pairsNote() : null);
  }
  // questions and answers trains on approved pairs only, so say how many there are
  const pairsKnown = new Map();
  function pairsNote() {
    const c = corpus();
    if (!c) return null;
    const box = el("div");
    const show = (d) => set(box, el("div", { class: `note ${d.counts.approved >= d.fewest ? "blue" : "warn"}` },
      el("p", {}, d.counts.approved >= d.fewest ? `${num(d.counts.approved)} approved pairs will be trained on${d.counts.pending ? `; ${num(d.counts.pending)} more are waiting for you to check` : ""}.`
        : d.counts.pending ? `${num(d.counts.pending)} pairs are waiting for you to check. Training starts once ${d.fewest} are approved (${num(d.counts.approved)} so far).`
          : `This corpus has ${num(d.counts.approved)} approved questions and answers, and training needs ${d.fewest}. A chat model can write some from your documents; you check them first.`),
      el("div", { class: "row", style: "margin-top:8px" }, el("button", { type: "button", onclick: () => qaDialog(c, () => { pairsKnown.delete(c.id); draw(); }) }, "Open questions and answers"))));
    if (pairsKnown.has(c.id)) show(pairsKnown.get(c.id));
    api(`/api/corpora/${c.id}/qa`).then((d) => { pairsKnown.set(c.id, d); show(d); }).catch(() => {});
    return box;
  }
  // this PC, or a rented card
  function whereBlock() {
    const i = method() === "finetune" ? info() : null, z = i ? null : sized();
    const here = i ? i.here : z.here;
    const card = data.cardMiB ? `${Math.round(data.cardMiB / 1024)} GB` : "";
    const fullMine = i?.full ? (here ? `Free. Training every weight needs about ${Math.round(i.fullGB)} GB of your ${card} card.` : S.model?.remoteOnly ? "" : i.format === "gguf" || i.moe ? "Not possible: full training needs the original folder of an ordinary model." : `Not possible: training every weight needs about ${Math.round(i.fullGB)} GB and your card has ${card}. Choose the LoRA add-on to train here.`) : "";
    const mine = fullMine ? fullMine : !i ? (z.here ? "Free. Uses your graphics card." : "Not possible: too big for the card in this PC.")
      : S.model?.remoteOnly ? (S.model.pcToo ? "You chose Rented GPU. To use this PC instead, go back and press This PC on the model's line." : "Not possible: the model's weights are not on this PC.")
        : !here ? "Not possible: too big for your card even in 4-bit."
          : i.moe && !i.fits16 ? `Free. Bigger than your ${card} card, so the fast way holds its expert layers in 4-bit and keeps most of them on the card. In a short test it was about 3 times quicker than full 16-bit.`
            : !i.fits16 ? `Free. Packed into 4-bit so that it fits your ${card} card.` : `Free. It fits your ${card} card.`;
    const tile = (key, title, help, sign, hue, off) => el("button", { type: "button", class: "tile", "aria-pressed": String(where() === key), disabled: off, onclick: () => change({ where: key }) }, tick(),
      el("div", { class: "row", style: "flex-wrap:nowrap" }, el("div", { class: "glyph", style: `--hue:${hue[0]};--hue-2:${hue[1]}` }, icon(sign, 22)), el("div", { class: "name" }, title)), el("div", { class: "soft small" }, help));
    return el("div", { class: "stack" }, el("h3", {}, "Where should it train?"), el("div", { class: "tiles", style: "grid-template-columns:repeat(auto-fit,minmax(260px,1fr))" },
      tile("pc", "This PC", mine, "atom", ["#30b653", "#0d4a22"], !here),
      tile("rent", "A rented GPU", z && !z.rent ? "Not possible: more cards than one rented machine holds." : z?.rent.cards > 1 ? `One machine with ${z.rent.cards} cards of ${z.rent.cardGB} GB from Vast.ai, paid by the hour. You see the price first, and nothing is rented without your yes.` : i?.unpacked ? "Not for unpacked copies yet: a rented machine would fetch the original instead of your copy." : S.model?.task ? "A search model is small: this PC teaches it quickly and free. Renting works too." : "A bigger card from Vast.ai, paid by the hour. You see the price first, and nothing is rented without your yes.", "cloud", ["#0a84ff", "#0a3f8f"], !!i?.unpacked || (!!z && !z.rent) || (!!i?.full && !rentNeeds(i).card)),
      z ? tile("cluster", "Your own cluster", "Several machines together. Everything is made ready here, with one script to run on each.", "spark", ["#bf5af2", "#4a1470"], !!z.error) : null));
  }

  // ------------------------------------------------------------ 4. review and start
  let scheduled = "";
  const body = () => ({ when: scheduled && where() === "pc" ? new Date(scheduled).toISOString() : "", method: method(), cluster: where() === "cluster", settings: { ...(S.settings[method()] || {}), ...(method() === "scratch" ? { size: S.size, params: S.params, tokenizer: S.tokenizer } : {}) }, baseModel: method() === "finetune" ? S.model.path : undefined, saveTo: S.save ? S.saveTo : "" });
  const startLabel = () => (where() === "cluster" ? "Make it ready" : "Start training");
  async function start() {
    if (where() === "rent") throw new Error("choose a card under Review and press it: the price is shown before anything is rented");
    readForm();
    const c = corpus();
    if (S.save && !S.saveTo) throw new Error("choose the folder to save into, or untick the box");
    if (direct() === "flux2") {
      await post(`/api/corpora/${c.id}/batch`);
      const r = await post("/api/media/flux2", { corpusId: c.id, settings: S.over.direct || {}, saveTo: S.save ? S.saveTo : "" });
      S = { ...fresh(), saveTo: S.saveTo }; keep();
      location.hash = `#/runs/${r.run.id}`;
      return;
    }
    if (media()) {
      await mediaPlan();
      const p = media_.plan;
      if (!p?.startable || !p.id) throw new Error(media_.error || p?.reason || "this cannot start yet");
      const { jobs } = await post("/api/finetune/jobs", { plan: p.id });
      if (S.save) for (const j of jobs) await post("/api/app/save-after", { job: j.id, to: S.saveTo }).catch(fail);
      S = { ...fresh(), saveTo: S.saveTo }; keep();
      location.hash = `#/runs/job:${jobs[0].id}`;
      return;
    }
    const r = await post(`/api/corpora/${c.id}/train`, body());
    if (S.model?.path && c.baseModel !== S.model.path) await api(`/api/corpora/${c.id}`, { method: "PUT", body: { baseModel: S.model.path } }).catch(() => {});
    S = { ...fresh(), saveTo: S.saveTo }; keep();
    location.hash = `#/runs/${r.run.id}`;
  }
  function flow() {
    const c = corpus();
    const cover = c ? art(c, { title: false }) : null;
    if (cover) cover.style.borderRadius = "12px";
    return el("div", { class: "flow" },
      el("div", { class: "box" }, glyph(S.what === "scratch" ? "llm" : S.modality), el("h3", {}, summaryOf[0]()), el("span", { class: "soft small" }, S.what === "scratch" ? "built from nothing" : "learns")),
      el("div", { class: "to" }, icon("next", 24)),
      el("div", { class: "box" }, cover, el("h3", {}, c?.name || "No corpus"), el("span", { class: "soft small" }, "from this corpus")),
      el("div", { class: "to" }, icon("next", 24)),
      el("div", { class: "box" }, el("div", { class: "glyph", style: "--hue:#8e8e93;--hue-2:#2c2c31" }, icon("folder", 22)), ...(where() === "cluster" ? [el("h3", {}, "launch.sh"), el("span", { class: "soft small" }, "in the run's folder, with the data")]
        : [el("h3", {}, S.save ? fileName(S.saveTo) || "A folder" : "The run's folder"), el("span", { class: "soft small" }, S.save ? S.saveTo : "kept by the program")])));
  }
  function simulation(s) {
    if (!s) return null;
    const speed = el("input", { type:"number", min:0, step:.01, value:s.perUpdate || "", placeholder:"Seconds per update" });
    const rate = el("input", { type:"number", min:0, step:.01, placeholder:"Machine price per hour ($)" });
    const total = el("b");
    const update = () => {
      const hours = Math.max(0,Number(speed.value)) * (s.updates + s.trialUpdates) / 3600;
      total.textContent = hours ? `${duration(Math.ceil(hours*3600))}${rate.value ? " · $" + (hours * Math.max(0,Number(rate.value))).toFixed(2) : ""} training only` : "Enter a speed and check the document count to estimate duration.";
    };
    speed.oninput = rate.oninput = update; update();
    return el("section",{class:"panel flat stack"},el("h3",{},"Resource estimate"),
      el("div",{class:"bignums"},[["VRAM",s.vram],["System RAM",s.ram],["Working disk",s.disk]].map(([name,n])=>el("div",{},el("b",{},n+" GB"),el("span",{},name)))),
      el("p",{class:"small soft"},`This PC has ${s.freeDisk} GB of free disk and ${s.availableRam} GB of free RAM. Estimates cover the whole model. ${s.measured ? "Using a comparable local run." : "Use a measured update time for your target GPU."} Loading, transfers and idle time cost extra.`),
      el("div",{class:"grid"},el("label",{class:"field"},"Seconds per update",speed),el("label",{class:"field"},"Hourly price ($)",rate)), total);
  }
  function reviewStep() {
    if (!stepDone[2]()) return el("p", { class: "soft" }, "Choose a model and a corpus first.");
    const out = el("div", { class: "stack" });
    const rent = media() && !direct() && RENTABLE_MEDIA[S.model.family] ? el("button", { type: "button", onclick: () => chooseModel({ id: `rent:${S.model.family}`, name: RENTABLE_MEDIA[S.model.family].name, kind: S.modality, family: S.model.family, direct: "rent" }, "rent", S.picked) }, "Run it on a rented GPU instead") : null;
    if (direct()) {
      const spec = RENTABLE_MEDIA[S.model.family], corpusId = S.corpus, family = S.model.family;
      const settings = S.over.direct || {}, saveTo = S.save ? S.saveTo : "";
      post("/api/vast/media/plan", { corpusId, family }).then(({ plan }) => {
        const facts = el("div", { class: "panel flat" }, el("div", { class: "bignums" }, [[num(plan.items), spec.kind === "video" ? "clips" : "pictures"], [num(plan.captioned), "with a caption"], [num(Number(settings.steps) || spec.steps), "training steps"]].map(([n, l]) => el("div", {}, el("b", {}, n), el("span", {}, l)))));
        if (direct() === "flux2") return set(out, facts, el("p", { class: "soft" }, "This has not been run on this PC yet, so I cannot say how long it takes. Expect hours. The card is shared with the chat studio, which waits until it has finished."));
        const token = el("input", { type: "password", autocomplete: "off", placeholder: "hf_…" });
        const check = () => { if (spec.signIn && !/^hf_[A-Za-z0-9]{10,}$/.test(token.value.trim())) throw new Error("paste your Hugging Face token first: it starts with hf_"); };
        set(out, facts, el("div", { class: "panel flat stack" }, el("h3", {}, "Rent a GPU"),
          el("p", { class: "soft small" }, `Your files and captions are sent over an encrypted connection. The machine downloads ${spec.name} and ${spec.with}, trains, and the LoRA comes back into your LoRA folder. It has not been run on a real rented machine yet.`),
          spec.signIn ? el("label", { class: "field", style: "max-width:520px" }, "Your Hugging Face token", token,
            el("span", { class: "help" }, `${spec.name} is only downloaded by a signed-in account. Accept its terms at huggingface.co/${spec.signIn} once, then paste a token that can read it. It goes to the machine for the download and is deleted there; it is not saved on this PC.`)) : null,
          rentPanel({ need: { card: spec.card, ram: spec.ram, disk: spec.disk, cards: 1 }, repo: null, check,
            start: async (instanceId, { sendLicenceNeeded }) => (await post("/api/vast/media", { instanceId: Number(instanceId), corpusId, family, settings, token: token.value.trim(), sendLicenceNeeded, saveTo })).run })));
      }).catch((e) => set(out, el("div", { class: "note bad" }, e.message)));
    } else if (media()) {
      mediaPlan().then(() => {
        const p = media_.plan;
        const jobs = (p?.jobs || []).filter((j) => j.enabled !== false);
        set(out, media_.error ? el("div", { class: "note warn" }, media_.error) : !p?.startable ? el("div", { class: "note warn" }, p?.reason || "This cannot start yet. Go back to the settings step.")
          : el("div", { class: "panel flat" }, el("h3", {}, `${jobs.length} training job${jobs.length === 1 ? "" : "s"}, one after another`), jobs.map((j) => el("div", { class: "row" }, el("span", { class: "dot queued" }), `${j.name}: ${j.model.name}`))));
      });
    } else if (where() === "rent") {
      readForm();
      const b = body(), corpusId = S.corpus, i = b.method === "finetune" ? info() : null;
      const z = i ? null : sized();
      const need = i ? rentNeeds(i) : { card: z.rent.cardGB, cards: z.rent.cards, bits: "16", disk: diskGBFor(z.model, z.opts.precision) };
      if (i?.full && !need.card) return el("div", { class: "stack" }, flow(), el("p", { class: "note warn" }, "No single rented card holds this model in full training. Choose the LoRA add-on, or a smaller model."));
      if (i && !i.moe) b.settings = { ...b.settings, bits: need.bits };
      let prepared = null;
      let reason = "Wait for the training preview before renting.";
      post(`/api/corpora/${corpusId}/preview`, b).then(({plan})=>{
        if (plan.params.quant && plan.params.quant !== "off" && !isFull(plan.info.technique))
          throw Error("For a rented adapter, turn off automatic quantisation before renting.");
        prepared = plan;
        const view = simulation(plan.simulation);
        if (view) out.prepend(view);
      }).catch(e=>{reason=e.message;out.prepend(el("p",{class:"note warn"},reason));});
      out.append(el("div", { class: "panel flat stack" }, el("h3", {}, "Rent a GPU"),
        el("p", { class: "soft small" }, `Your documents are cut on this PC and sent over an encrypted connection. The machine ${i ? "downloads the model, trains" : "builds the model, trains it"}, and the result comes back under Runs. It is scored the same way, and nothing is put into use until you press Use this one.`),
        rentPanel({ need, repo: i ? i.repo : null, check: () => { if (!prepared) throw Error(reason); },
          estimateHours: () => prepared?.simulation?.hours, start: async (instanceId, { repo, sendLicenceNeeded }) => (await post("/api/vast/train", { instanceId: Number(instanceId), corpusId, method: b.method, settings: b.settings, baseModel: b.baseModel, baseRepo: repo, sendLicenceNeeded, saveTo: b.saveTo })).run })));
    } else {
      out.append(el("p", { class: "soft" }, "Working out what will run…"));
      post(`/api/corpora/${S.corpus}/preview`, body()).then(({ plan }) => {
        const e = plan.estimate;
        set(out, simulation(plan.simulation),
          where() === "pc" ? el("label", {class:"field"}, "Earliest start on this PC (optional, keep the server running)",
            el("input",{type:"datetime-local",value:scheduled,onchange:e=>{scheduled=e.target.value;}})) : null,
          e ? el("div", { class: "panel flat" }, el("div", { class: "bignums" }, [e.pairs !== undefined ? [num(e.pairs), "approved pairs"] : [short(e.documents), "documents"], [short(e.updates), "training updates"], [e.hours === null ? "Not known yet" : duration(e.hours * 3600), "on this PC, roughly"]].map(([v, l]) => el("div", {}, el("b", {}, v), el("span", {}, l))))) : null,
          el("div", { class: "panel flat" }, el("h3", {}, "What happens"), el("div", { class: "timeline" }, plan.steps.map((s, i) => el("div", {}, el("span", { class: "pill" }, String(i + 1)), s.label))),
            el("p", { class: "soft small" }, plan.info.from ? "It carries on from the model this corpus already has. " : "", where() === "cluster" ? "When it has finished, the run's folder holds launch.sh. Put the program and that folder where your machines can all read them, and run the script on each. Its first lines say how." : "The result is scored against the current one. Nothing is put into use until you press Use this one."),
            expert() ? el("details", {}, el("summary", {}, "The exact commands"), el("pre", { class: "log" }, plan.steps.filter((s) => s.command).map((s) => s.command).join("\n\n"))) : null));
      }).catch((e) => set(out, el("div", { class: "note bad" }, e.message)));
    }
    return el("div", { class: "stack" }, flow(), out, rent ? el("p", { class: "small" }, rent) : null);
  }

  // ------------------------------------------------------------ the frame
  const bodies = [modelStep, corpusStep, settingsStep, reviewStep];
  const explain = [
    "Pick the model that will learn. Your original is never changed: the result is kept beside it.",
    "Pick what it should learn from. Every file has to be in a corpus first, so make one if it is not there yet.",
    "Say how much to do, and where you want the finished model.",
    "Check it, then start. You can stop at any time and carry on later.",
  ];
  let summaryHost = null;
  const summaryRefresh = () => { if (summaryHost?.isConnected) set(summaryHost, summaryBody()); };
  function summaryBody() {
    return [el("h3", {}, "This run"), STEPS.slice(0, 3).map(([name], i) => el("div", {}, el("div", { class: "soft small" }, name), el("div", { style: "overflow-wrap:anywhere" }, el("span", { class: `dot ${stepDone[i]() ? "done" : "stopped"}`, style: "display:inline-block;margin-right:8px" }), summaryOf[i]()))),
      act([icon("play", 16), startLabel()], start, { class: "primary big", disabled: !stepDone[2]() || where() === "rent" }),
      el("button", { type: "button", class: "ghost", onclick: () => { S = { ...fresh(), saveTo: S.saveTo }; keep(); draw(); } }, "Start over")];
  }
  function draw() {
    if (!alive()) return;
    readForm();
    form = null;
    const head = el("div", { class: "head" }, el("div", {}, el("h1", {}, "Train"), el("p", {}, expert() ? "Everything on one page. Commands, settings and presets are all open to you." : explain[S.step])));
    if (expert()) {
      summaryHost = el("div", { class: "stack" }, summaryBody());
      set(page, head, el("div", { class: "expert-train" },
        el("div", { class: "stack wide" }, STEPS.map(([name, sub], i) => el("section", { class: "panel" }, el("div", { class: "row between" }, el("h2", {}, name), el("span", { class: "soft small" }, sub)), bodies[i]()))),
        el("aside", { class: "panel summary" }, summaryHost)));
      return;
    }
    const step = Math.min(S.step, 3);
    const go = (n) => { readForm(); change({ step: n }); window.scrollTo(0, 0); };
    set(page, head,
      el("nav", { class: "steps", "aria-label": "Steps" }, STEPS.map(([name], i) => el("button", { type: "button", class: stepDone[i]() && i < step ? "done" : "", "aria-current": i === step ? "step" : null, disabled: i > 0 && !stepDone[i - 1](), onclick: () => go(i) }, el("i"), el("b", {}, `${i + 1}. ${name}`), el("small", {}, summaryOf[i]() || "")))),
      el("section", { class: "stack enter" }, bodies[step]()),
      el("div", { class: "wizbar" },
        el("button", { type: "button", disabled: step === 0, onclick: () => go(step - 1) }, icon("back", 15), "Back"),
        el("span", { class: "soft small" }, step < 3 && !stepDone[step]() ? (step === 0 ? "Pick a model to carry on." : "Pick a corpus to carry on.") : ""),
        step < 3 ? el("button", { type: "button", class: "primary", disabled: !stepDone[step](), onclick: () => go(step + 1) }, "Next", icon("next", 15))
          : where() === "rent" ? el("span", { class: "soft small" }, "Pick a card above to rent and start.") : act([icon("play", 16), startLabel()], start, { class: "primary big" })));
  }
  draw();
  modelList().then((found) => { data.models = found.models || []; }).catch((e) => { data.modelsError = e.message; })
    .finally(() => { data.looking = false; if (alive() && !document.querySelector("dialog[open]") && (expert() || S.step === 0)) draw(); });
}
