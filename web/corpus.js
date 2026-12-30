// The parts of a corpus shared by the Corpora view and the Train steps: its card, "New corpus" / settings, and
// attaching documents to it.
import { el, set, api, post, upload, toast, fail, act, modal, ask, icon, art, ring, legend, identity, HUES, hueStyle, pathField, attachZone, segmented, num, short, bytes, expert } from "/ui.js";

export const KIND_WORDS = { folder: "Documents", papers: "Research papers", records: "Law and accounting records", media: "Pictures, video, sound" };
export const COLOURS = { learned: "#3987e5", waiting: "#c98500", held: "#9085e9" };
export const load = () => api("/api/corpora");

export function parts(s) {
  return [{ name: "Learned", value: s?.trained || 0, color: COLOURS.learned }, { name: "Still to learn", value: s?.waiting || 0, color: COLOURS.waiting }, { name: "Kept for testing", value: s?.heldBack || 0, color: COLOURS.held }];
}
export const sizeOf = (s) => (!s?.built ? null : s.kind === "media" ? s.usable : s.usable);

// pictures for the cover of a picture or video corpus
export async function mosaicOf(c) {
  if (c.kind !== "media") return [];
  try {
    const { files } = await api(`/api/corpora/${c.id}/files`);
    return files.filter((f) => f.kind === "images" || f.kind === "videos").slice(0, 8).map((f) => `/api/corpora/${c.id}/thumb?file=${encodeURIComponent(f.rel)}`);
  } catch { return []; }
}

export function book(c, { onpick, pressed, footer } = {}) {
  const s = c.state.status;
  const busy = c.state.busy[0];
  const cover = art(c, { badge: KIND_WORDS[c.kind] });
  mosaicOf(c).then((m) => { if (m.length >= 3) cover.replaceWith(art(c, { badge: KIND_WORDS[c.kind], mosaic: m })); });
  let body;
  if (c.kind === "media") {
    body = el("div", { class: "body" }, el("div", { class: "grow" }, el("div", { class: "figure" }, s ? num(s.usable) : "–"), el("div", { class: "soft small" }, "files")),
      s ? el("div", { class: "stack tight" }, el("span", { class: "pill" }, icon("photo", 13), `${num(s.images)} pictures`), el("span", { class: "pill" }, icon("film", 13), `${num(s.videos)} clips`), el("span", { class: "pill" }, icon("wave", 13), `${num(s.audio)} sounds`)) : null);
  } else {
    body = el("div", { class: "body" },
      el("div", { class: "grow" }, el("div", { class: "figure" }, s?.built ? short(s.usable) : s?.index ? short(s.index.papers) : "–"), el("div", { class: "soft small" }, s?.built ? "documents" : s?.index ? `papers listed so far (${Math.floor((100 * s.index.files_done) / Math.max(1, s.index.files))}% read)` : busy ? "being read now" : "not read yet"),
        s?.built ? el("div", { class: "small", style: `color:${COLOURS.waiting};margin-top:4px` }, s.waiting ? `${short(s.waiting)} still to learn` : "All learned") : null),
      s?.built ? ring(parts(s), { label: parts(s).map((p) => `${p.name} ${p.value}`).join(", ") }) : null);
  }
  const node = el("div", { class: "book", tabindex: "0", role: "button", "aria-label": c.name, "aria-pressed": pressed === undefined ? null : String(pressed), "data-id": c.id,
    onclick: () => onpick?.(c), onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onpick?.(c); } } }, cover, body, footer || null);
  return node;
}

// files go into the corpus one after another; documents are then read
export async function attach(c, items, report) {
  let done = 0, refused = [];
  for (const [i, it] of items.entries()) {
    const label = `${it.folder ? `${it.folder}/` : ""}${it.file.name}`;
    try { await upload(`/api/corpora/${c.id}/attach?name=${encodeURIComponent(it.file.name)}&folder=${encodeURIComponent(it.folder || "")}`, it.file, (p) => report?.(`Adding ${i + 1} of ${items.length}: ${label} (${Math.round(p * 100)}%)`)); done++; }
    catch (e) { refused.push(`${label}: ${e.message}`); }
  }
  if (done && c.kind !== "media") await post(`/api/corpora/${c.id}/scan`).catch((e) => refused.push(e.message));
  await post(`/api/corpora/${c.id}/status`).catch(() => {});
  report?.("");
  if (refused.length) toast(`${done} added. Not added: ${refused.slice(0, 3).join("; ")}${refused.length > 3 ? ` and ${refused.length - 3} more` : ""}`, true);
  else toast(`${done} file${done === 1 ? "" : "s"} added to ${c.name}`);
  return done;
}

export function attachDialog(c, after) {
  const m = modal(`Add documents to ${c.name}`, { onClose: after });
  if (c.kind === "papers") {
    m.show(el("p", {}, "This set grows through its downloader: open it and press Fetch new papers."), el("p", { class: "soft" }, "For your own files, make a new corpus and attach them there."));
    return;
  }
  const note = el("p", { class: "soft small", role: "status" });
  m.show(attachZone(async (items) => { if (await attach(c, items, (t) => { note.textContent = t; })) m.close(); }, { title: c.kind === "media" ? "Drop pictures, clips or sound here" : "Drop documents or whole folders here" }),
    el("p", { class: "soft small" }, c.kind === "media" ? "A text file with the same name as a picture or clip is taken as its caption." : "PDF, Word, text, Markdown, web pages, spreadsheets, e-mail, jsonl, and pictures of scanned pages. Copies are kept inside the corpus; your originals are not touched. PDFs and scans are turned into text with Prepare, on the corpus page."),
    note);
}

// every training setting of a method, grouped, each with its sentence
export function settingsForm(schema, method, values, { basicOnly = false } = {}) {
  const box = el("div", { class: "stack" }), inputs = {}, rows = [];
  const groups = new Map();
  for (const s of schema[method]) { if (basicOnly && !s.basic) continue; if (!groups.has(s.group)) groups.set(s.group, []); groups.get(s.group).push(s); }
  for (const [group, list] of groups) {
    const grid = el("div", { class: "grid" }, list.map((s) => {
      const v = values?.[s.key] ?? s.default;
      const input = s.type === "select" ? el("select", {}, s.options.map(([o, label]) => el("option", { value: o, selected: String(v) === o }, label)))
        : el("input", { type: s.type === "number" ? "number" : "text", step: s.integer ? 1 : "any", min: s.min, max: s.max, value: v });
      inputs[s.key] = input;
      const node = el("label", { class: "field" }, s.label, input, s.help ? el("span", { class: "help" }, s.help) : null);
      rows.push({ node, words: `${s.label} ${s.key} ${s.help} ${group}`.toLowerCase() });
      return node;
    }));
    box.append(basicOnly ? grid : el("div", { class: "stack tight", "data-group": group }, el("h3", {}, group), grid));
  }
  return {
    box,
    read: () => Object.fromEntries(Object.entries(inputs).map(([k, i]) => [k, i.value])),
    write: (v) => { for (const [k, i] of Object.entries(inputs)) if (v?.[k] !== undefined) i.value = v[k]; },
    search: (q) => { const words = q.trim().toLowerCase(); for (const r of rows) r.node.hidden = words && !r.words.includes(words); for (const g of box.querySelectorAll("[data-group]")) g.hidden = ![...g.querySelectorAll(".field")].some((f) => !f.hidden); },
  };
}

// "New corpus" and a corpus's settings. onDone(corpus) after it was made or saved.
export async function corpusDialog(data, c, { onDone, onRemoved, media = false, baseModel = "" } = {}) {
  const m = modal(c ? `Settings for ${c.name}` : "New corpus", { wide: true });
  const state = { kind: c?.kind || (media ? "media" : "folder"), method: c?.method || "finetune", source: c ? "folder" : "attach", items: [], icon: c?.icon || "", colour: c?.colour || "" };
  const name = el("input", { type: "text", value: c?.name || "", placeholder: "for example Tax rulings", oninput: () => preview() });
  const coverBox = el("div", { class: "hero-cover", style: "border-radius:18px;overflow:hidden" });
  const preview = () => set(coverBox, art({ id: c?.id || "", name: name.value || "New corpus", kind: state.kind, icon: state.icon, colour: state.colour }));
  const colours = el("div", { class: "row", role: "group", "aria-label": "Colour" }, Object.keys(HUES).map((h) => el("button", { type: "button", class: "icon", "aria-label": h, title: h, style: `background:linear-gradient(145deg,${HUES[h][0]},${HUES[h][1]})`, onclick: () => { state.colour = h; preview(); } })));
  const signs = el("div", { class: "row", role: "group", "aria-label": "Sign" }, ["pages", "scales", "atom", "book", "code", "work", "globe", "health", "chat", "photo", "film", "wave", "spark"].map((s) => el("button", { type: "button", class: "icon", "aria-label": s, title: s, onclick: () => { state.icon = s; preview(); } }, icon(s, 17))));

  const kindHelp = el("span", { class: "help" });
  const kind = el("select", { disabled: !!c }, data.kinds.map((k) => el("option", { value: k.id, selected: state.kind === k.id }, k.label)));
  const folder = pathField("Folder with the documents", { value: c?.path || "", want: "docs", help: "They are only read, never changed.", placeholder: "Choose a local folder" });
  const chosen = el("p", { class: "soft small" });
  const zone = attachZone((items) => { state.items.push(...items); chosen.textContent = `${state.items.length} file${state.items.length === 1 ? "" : "s"} ready to add (${bytes(state.items.reduce((n, i) => n + i.file.size, 0))}).`; }, { title: "Attach your documents" });
  const sourcePick = segmented([["attach", "Attach files"], ["folder", "Use a folder on this PC"]], state.source, (v) => { state.source = v; show(); }, "Where the documents come from");

  const method = el("select", {}, el("option", { value: "finetune" }, "Teach a model I have"), el("option", { value: "scratch", selected: state.method === "scratch" }, "Build a new model from scratch"));
  const base = pathField("Base model", { value: c?.baseModel || baseModel, want: "model", pick: "any", placeholder: "a model folder or a .gguf file", help: "You can also choose it later, on the Train page. Its own tokeniser is used." });
  const list = el("select", { "aria-label": "Models on this PC", onchange: (e) => { if (e.target.value) base.value = e.target.value; } }, el("option", { value: "" }, "Pick one found on this PC…"));
  // the list arrives when it arrives; the box and Browse work meanwhile
  api("/api/models").then(({ found }) => { for (const x of found.filter((y) => y.ok)) list.append(el("option", { value: x.path }, `${x.name} (${x.gb} GB${x.format === "gguf" ? ", GGUF" : ""})`)); }).catch(() => {});
  const repo = el("input", { type: "text", value: c?.baseModelRepo || "", placeholder: "for example Qwen/Qwen3.5-9B" });
  const licence = el("input", { type: "checkbox", checked: c?.licenceNeeded === "include" });
  const watch = el("input", { type: "number", min: 0, max: 720, value: c ? c.watchHours || 0 : 24 });
  const forms = {};
  const holder = el("div");
  // checking for new material only means something where new material can turn up: a folder of yours, or the paper sites
  const watchName = el("span"), watchHelp = el("span", { class: "help" });
  const watchBox = el("label", { class: "field" }, watchName, watch, watchHelp);
  const attachedOnly = () => state.kind === "media" || (state.kind === "folder" && (c ? /[\\/]added$/.test(c.path || "") : state.source === "attach"));

  const sourceBox = el("div", { class: "stack" });
  const modelBox = el("div", { class: "stack" });
  const moreBox = el("details", { open: expert() });
  function show() {
    state.kind = kind.value;
    state.method = method.value;
    const isMedia = state.kind === "media";
    kindHelp.textContent = data.kinds.find((k) => k.id === state.kind)?.help || "";
    const canAttach = state.kind === "folder" || isMedia;
    if (!canAttach) state.source = "folder";
    set(sourceBox, c ? [folder.node, c.kind === "papers" ? null : el("p", { class: "soft small" }, "To add single files, open the corpus and press Add documents.")]
      : [canAttach ? sourcePick : null, state.source === "attach" ? [zone, chosen] : folder.node]);
    set(modelBox, isMedia ? el("p", { class: "soft" }, "You choose the picture, video or sound model when you train.") : [
      el("label", { class: "field" }, "What to train", method),
      state.method === "finetune" ? [list, base.node] : el("p", { class: "soft small" }, "The size and tokeniser are in the training settings below.")]);
    if (!isMedia) { forms[state.method] ||= settingsForm(data.schema, state.method, c?.training?.[state.method]); set(holder, forms[state.method].box); } else set(holder);
    moreBox.hidden = isMedia;
    watchBox.hidden = attachedOnly();
    watchName.textContent = state.kind === "papers" ? "Ask the paper sites what is new every (hours)" : "Check your folder for new files every (hours)";
    watchHelp.textContent = state.kind === "papers" ? "It only counts what is new. Downloading stays your button. 0 switches it off." : "It reads files you have added to the folder since last time. Nothing is trained on its own. 0 switches it off.";
    preview();
  }
  kind.addEventListener("change", show);
  method.addEventListener("change", show);
  set(moreBox, el("summary", {}, "All training settings and licences"),
    el("div", { class: "stack" },
      el("div", { class: "grid" },
        el("label", { class: "field" }, "Base model's Hugging Face name", repo, el("span", { class: "help" }, "Only needed to train on a rented GPU.")),
        el("label", { class: "field" }, "Documents that need a licence", el("span", { class: "check" }, licence, "Train on them too"), el("span", { class: "help" }, "Folders named licence-needed. Left out unless ticked.")),
        watchBox),
      holder));
  const note = el("p", { class: "soft small", role: "status" });
  m.show(
    el("div", { class: "grid", style: "grid-template-columns:repeat(auto-fit,minmax(270px,1fr))" },
      el("div", { class: "stack" }, coverBox, colours, signs),
      el("div", { class: "stack" }, el("label", { class: "field" }, "Name", name), el("label", { class: "field" }, "What is in it", kind, kindHelp), modelBox)),
    sourceBox, moreBox, note,
    el("div", { class: "row between" },
      c ? act("Remove this corpus", async () => {
        if (!(await ask("Remove this corpus?", `"${c.name}" leaves the program. Documents in your own folders stay where they are.`, "Remove", { danger: true }))) return;
        await api(`/api/corpora/${c.id}`, { method: "DELETE", body: { confirm: c.id } });
        m.close(); onRemoved?.();
      }, { class: "danger" }) : el("span"),
      act(c ? "Save" : "Create the corpus", async () => {
        const isMedia = state.kind === "media";
        if (!c && state.source === "attach" && !state.items.length) throw new Error("attach at least one file, or choose a folder");
        if (!c && state.source === "folder" && !folder.value) throw new Error("choose the folder the documents are in");
        const body = { name: name.value, kind: state.kind, path: c || state.source === "folder" ? folder.value : "", method: isMedia ? "finetune" : state.method, icon: state.icon, colour: state.colour,
          baseModel: base.value, baseModelRepo: repo.value.trim(), licenceNeeded: licence.checked ? "include" : "exclude", watchHours: attachedOnly() ? 0 : Number(watch.value),
          training: isMedia ? c?.training || {} : { ...(c?.training || {}), [state.method]: forms[state.method].read() } };
        let made;
        if (c) made = (await api(`/api/corpora/${c.id}`, { method: "PUT", body })).corpus;
        else {
          made = (await post("/api/corpora", body)).corpus;
          if (state.items.length && state.source === "attach") await attach(made, state.items, (t) => { note.textContent = t; });
          else if (made.kind !== "papers" && made.kind !== "media") await post(`/api/corpora/${made.id}/scan`);
          if (made.kind === "media") await post(`/api/corpora/${made.id}/status`);
        }
        m.close();
        toast(c ? "Saved" : `Created ${made.name}`);
        onDone?.(made);
      }, { class: "primary" })));
  show();
}
export { identity, hueStyle, fail, legend };
