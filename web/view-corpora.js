// Corpora: a shelf of covers, and one page per corpus (what is in it, adding to it, problems, earlier models).
import { el, set, api, post, toast, fail, act, modal, ask, icon, art, legend, pathField, attachZone, num, short, when, bytes, fileName, expert } from "/ui.js";
import { datasetPanel } from "/dataset.js";
import { qaPanel, qaDialog } from "/qa.js";
import { load, book, corpusDialog, attachDialog, attach, parts, mosaicOf, KIND_WORDS, COLOURS } from "/corpus.js";
import { prepPanel } from "/prep.js";
import { versionsSummary } from "/versions.js";

export default async function corporaView(ctx) {
  if (ctx.arg) return one(ctx);
  const { root, every } = ctx;
  let data = null, drawn = "";
  const shelf = el("div", { class: "covers" });
  const draw = async () => {
    data = await load();
    const key = JSON.stringify(data.corpora);
    if (key === drawn) return;
    drawn = key;
    set(shelf, data.corpora.map((c) => book(c, { onpick: () => { location.hash = `#/corpora/${c.id}`; } })),
      el("button", { type: "button", class: "tile add", onclick: () => corpusDialog(data, null, { onDone: (made) => { location.hash = `#/corpora/${made.id}`; } }) }, icon("plus", 30), el("b", {}, "New corpus")));
    for (const c of data.corpora) if (!c.state.status && !asked.has(c.id)) { asked.add(c.id); post(`/api/corpora/${c.id}/status`).catch((e) => toast(`${c.name}: ${e.message}`, true)); }
  };
  const asked = new Set();
  root.append(el("div", { class: "head" }, el("div", {}, el("h1", {}, "Corpora"), el("p", {}, "A corpus is a set of material a model learns from. Everything you train goes through one."))), shelf);
  await every(draw, 5000);
}

async function one({ root, arg, every, alive }) {
  const [id, tab = "overview"] = arg.split("/");
  let data = await load();
  let c = data.corpora.find((x) => x.id === id);
  if (!c) { root.append(el("div", { class: "empty" }, "There is no corpus of that name.", el("a", { class: "btn", href: "#/corpora" }, "Back to Corpora"))); return; }
  const head = el("div", { class: "stack" });
  const body = el("div", { class: "stack wide" });
  root.append(el("a", { href: "#/corpora", class: "row small" }, icon("back", 15), "All corpora"), head, body);

  const refresh = async () => {
    data = await load();
    const now = data.corpora.find((x) => x.id === id);
    if (!now) { location.hash = "#/corpora"; return; }
    c = now;
    header();
    await overview();
    await prep?.refresh();
  };
  // PDFs and scans are turned into text here, before anything is trained on
  const prep = c.kind === "media" ? null : prepPanel(c, { onAdd: () => attachDialog(c, refresh), onDone: () => { drawn = ""; refresh(); } });
  let headKey = "";
  function header() {
    const key = JSON.stringify([c.name, c.icon, c.colour, c.state.busy]);
    if (key === headKey) return;
    headKey = key;
    const cover = art(c, { badge: KIND_WORDS[c.kind], banner: true });
    cover.style.cssText = "border-radius:28px;aspect-ratio:auto;height:240px";
    mosaicOf(c).then((m) => { if (m.length >= 3 && cover.isConnected) { const n = art(c, { badge: KIND_WORDS[c.kind], mosaic: m, banner: true }); n.style.cssText = cover.style.cssText; cover.replaceWith(n); } });
    const s = c.state.status;
    set(head, cover,
      el("div", { class: "row" },
        el("a", { class: "btn primary big", href: `#/train/${c.id}` }, icon("play", 17), "Train with this corpus"),
        c.kind === "media" ? null : el("a", { class: "btn big", href: `#/insights/${c.id}` }, icon("chart", 17), "What is in it"),
        c.kind === "papers" ? null : el("button", { type: "button", class: "big", onclick: () => attachDialog(c, refresh) }, icon("clip", 17), "Add documents"),
        c.fetch ? act(c.kind === "papers" ? "Fetch new papers" : "Fetch new material", async () => { await post(`/api/corpora/${id}/fetch`); toast("Fetching started"); await refresh(); }, { class: "big" }) : null,
        el("span", { class: "grow" }),
        act([icon("gear", 16), "Settings"], () => corpusDialog(data, c, { onDone: () => { headKey = ""; refresh(); }, onRemoved: () => { location.hash = "#/corpora"; } }))),
      c.state.busy.map((r) => el("a", { class: "note blue", href: `#/runs/${r.id}` }, `${r.title}: ${r.progress?.stage || r.status}. Open it.`)),
      s && !s.exists && c.kind !== "media" ? el("div", { class: "note bad row between" }, `Its folder is not on this PC: ${c.path}`,
        el("button", { type: "button", onclick: () => corpusDialog(data, c, { onDone: () => { headKey = ""; post(`/api/corpora/${id}/status`).then(refresh).catch(fail); } }) }, "Point to its folder")) : null);
  }

  const sorted = c.kind === "records" ? versionsSummary(c) : null; // current, older, ended: only a corpus with rules shows it
  let drawn = "";
  async function overview() {
    const s = c.state.status;
    const key = JSON.stringify([s, c.state.waiting, c.state.inUse]);
    if (key === drawn) return;
    drawn = key;
    const out = [];
    if (prep) out.push(prep.node);
    if (c.kind === "media") {
      const { files } = await api(`/api/corpora/${id}/files`);
      out.push(el("section", { class: "panel" }, el("h2", {}, `${num(files.filter((f) => f.kind).length)} files`),
        files.length ? el("div", { class: "files" }, files.filter((f) => f.kind).slice(0, 120).map((f) => el("div", { class: "file" },
          el("div", { class: "thumb" }, f.kind === "audio" ? icon("wave", 34) : el("img", { src: `/api/corpora/${id}/thumb?file=${encodeURIComponent(f.rel)}`, alt: f.name, loading: "lazy" })),
          el("div", { class: "meta" }, el("span", { title: f.rel }, f.rel), f.added ? el("button", { type: "button", class: "icon", "aria-label": `Take ${f.name} out`, onclick: async () => { try { await post(`/api/corpora/${id}/detach`, { file: f.rel }); await post(`/api/corpora/${id}/status`); await refresh(); } catch (e) { fail(e); } } }, icon("x", 13)) : null))))
          : el("p", { class: "soft" }, "Nothing here yet. Press Add documents.")));
    } else if (s?.built) {
      const bySource = s.bySource || [];
      const top = Math.max(1, ...bySource.map(([, n]) => n));
      const colour = COLOURS.learned;
      out.push(el("section", { class: "panel" },
        el("div", { class: "bignums" },
          [[s.usable, "usable documents"], [s.waiting, "still to learn"], [s.trained, "learned"], [s.heldBack, "kept for testing"]].map(([v, label]) => el("div", {}, el("b", { title: num(v) }, short(v)), el("span", {}, label)))),
        el("div", { class: "meter", style: "height:14px;display:flex;gap:2px" }, parts(s).filter((p) => p.value).map((p) => el("i", { style: `width:${(100 * p.value) / Math.max(1, s.usable)}%;background:${p.color};border-radius:0`, title: `${p.name}: ${num(p.value)}` }))),
        legend(parts(s))));
      if (sorted) { out.push(sorted.node); sorted.refresh(); }
      if (bySource.length) out.push(el("section", { class: "panel" }, el("h2", {}, "Where it comes from"),
        el("div", { class: "bars" }, bySource.slice(0, 12).map(([name, n]) => el("div", { class: "bar-row" }, el("span", { title: name }, name), el("div", { class: "track" }, el("i", { style: `width:${Math.max(1, (100 * n) / top)}%;background:${colour}` })), el("span", { class: "soft" }, num(n)))))));
    } else {
      out.push(el("section", { class: "panel" }, el("h2", {}, s?.index || s?.rebuilding ? "The paper list is still being made" : "Not read yet"),
        el("p", { class: "soft" }, s?.index ? `${num(s.index.files_done)} of ${num(s.index.files)} files read, ${num(s.index.papers)} papers so far.` : "Its documents have not been counted."),
        el("div", { class: "row" }, act("Read the documents now", async () => { await post(`/api/corpora/${id}/scan`); toast("Reading started"); await refresh(); }, { class: "primary" }))));
    }
    if (c.kind !== "media") out.push(...problems(s), ...atSource(c.state.waiting), documents(), datasetPanel(c), qaPanel(c, () => qaDialog(c, () => { drawn = ""; refresh(); })));
    out.push(history());
    set(body, out);
  }

  function atSource(w) {
    if (c.kind !== "papers") return [];
    return [el("section", { class: "panel" }, el("h2", {}, "New at the source"),
      w ? el("div", { class: "bignums" }, Object.entries(w.sources).map(([name, v]) => el("div", { title: v.error || v.note || v.what || "" }, el("b", {}, v.count === null || v.count === undefined ? "–" : short(v.count)), el("span", {}, `${name}${v.atLeast ? " (at least)" : ""}`)))) : el("p", { class: "soft" }, "Not asked yet."),
      el("div", { class: "row" }, act("Ask the sources now", async () => { toast("Asking; this can take a few minutes"); await post(`/api/corpora/${id}/waiting`); await refresh(); }), w ? el("span", { class: "soft small" }, `Asked ${when(w.checkedAt)}`) : null))];
  }

  function problems(s) {
    const list = s?.problems || [];
    const total = list.reduce((n, [, v]) => n + v, 0);
    if (!total && !s?.notConvertedTotal) return [];
    const top = Math.max(1, ...list.map(([, n]) => n));
    return [el("section", { class: "panel" }, el("h2", {}, `${num(total)} documents are left out`),
      el("p", { class: "soft" }, "Damaged or doubled documents are never trained on. Nothing is deleted or repaired. Click a reason to see them."),
      el("div", { class: "bars" }, list.slice(0, 10).map(([why, n]) => el("div", { class: "bar-row", style: "cursor:pointer", tabindex: "0", role: "button", onclick: () => errorsDialog(c, why, refresh), onkeydown: (e) => { if (e.key === "Enter") errorsDialog(c, why, refresh); } },
        el("span", { title: why }, why), el("div", { class: "track" }, el("i", { style: `width:${Math.max(1, (100 * n) / top)}%;background:#d95926` })), el("span", { class: "soft" }, num(n))))),
      s.notConvertedTotal ? el("p", { class: "soft small" }, `${num(s.notConvertedTotal)} more could not be turned into text by the converter.`) : null)];
  }

  function documents() {
    const s = c.state.status;
    return el("div", { class: "row" },
      c.kind === "papers" ? act("Update the paper list", async () => { await post(`/api/corpora/${id}/scan`); toast("Started"); await refresh(); }) : act("Read new documents", async () => { await post(`/api/corpora/${id}/scan`); toast("Reading started"); await refresh(); }),
      act("Count again", async () => { await post(`/api/corpora/${id}/status`); await refresh(); }),
      c.kind === "folder" ? act("Attached files", async () => filesDialog(c, refresh)) : null,
      el("span", { class: "soft small" }, s?.scannedAt ? `Last read ${when(s.scannedAt)}.` : "", /[\\/]added$/.test(c.path || "") ? "" : c.watchHours ? ` ${c.kind === "papers" ? "The paper sites are asked" : "The folder is checked for new files"} every ${c.watchHours} hours.` : " Automatic checking is off."),
      expert() ? el("span", { class: "soft small mono" }, c.path) : null);
  }

  function history() {
    const u = c.state.inUse;
    return el("section", { class: "panel" }, el("h2", {}, "The model this corpus has made"),
      u ? el("p", {}, el("span", { class: "pill good" }, "In use"), " ", u.method === "scratch" ? fileName(u.checkpoint) : u.full ? (u.adapter ? `A fully trained ${fileName(u.base)}, with an adapter on top` : `A fully trained ${fileName(u.base)}`) : `${fileName(u.base)} with its adapter`, el("span", { class: "soft" }, `, since ${when(u.at)}`))
        : el("p", { class: "soft" }, c.kind === "media" ? "Picture, video and sound results are listed under Runs." : "None yet. The first training starts from the base model."),
      c.kind === "media" ? null : el("div", { class: "row" }, act("Earlier models", () => historyDialog(c, refresh))));
  }

  header();
  await overview();
  prep?.refresh().then(() => { if (tab === "prep") prep.node.scrollIntoView(); });
  let ticks = 0;
  // looking at the preparing stage starts a program, so it is asked often only while it is working
  await every(async () => {
    if (!alive() || document.querySelector("dialog[open]")) return;
    data = await load();
    const found = data.corpora.find((x) => x.id === id);
    if (!found) { location.hash = "#/corpora"; return; }
    c = found;
    header();
    await overview();
    if (prep && (prep.running || c.state.busy.length || ++ticks % 10 === 0)) await prep.refresh();
  }, 3000);
  if (!c.state.status) post(`/api/corpora/${id}/status`).then(refresh).catch(fail);
  if (tab === "add") attachDialog(c, refresh);
  if (tab === "qa") qaDialog(c, () => { window.history.replaceState(null, "", `#/corpora/${id}`); drawn = ""; refresh(); });
}

async function filesDialog(c, after) {
  const m = modal(`Files attached to ${c.name}`, { onClose: after });
  const draw = async () => {
    const files = (await api(`/api/corpora/${c.id}/files`)).files.filter((f) => f.added);
    m.show(files.length ? el("div", { class: "scroll" }, el("table", {}, el("tbody", {}, files.map((f) => el("tr", {}, el("td", {}, f.rel), el("td", { class: "num" }, bytes(f.size)),
      el("td", { class: "num" }, act("Take out", async () => { await post(`/api/corpora/${c.id}/detach`, { file: f.rel }); await post(`/api/corpora/${c.id}/scan`); await draw(); })))))))
      : el("p", { class: "soft" }, "No files have been attached."));
  };
  await draw();
}

function errorsDialog(c, why, after) {
  const m = modal(`Left out: ${why}`, { wide: true, onClose: after });
  const list = el("div", { class: "scroll" }), more = el("div", { class: "row" }), text = el("pre", { class: "log", hidden: true });
  let offset = 0;
  const page = async () => {
    const r = await api(`/api/corpora/${c.id}/errors?why=${encodeURIComponent(why)}&limit=50&offset=${offset}`);
    set(list, r.rows.length ? el("table", {}, el("tbody", {}, r.rows.map((row) => el("tr", {},
      el("td", {}, row.title || row.key, el("div", { class: "soft small" }, `${row.file || ""}${row.line !== null && row.line !== undefined ? `, line ${row.line}` : ""}`)),
      el("td", { class: "num" }, act("Read it", async () => { const d = await api(`/api/corpora/${c.id}/show?key=${encodeURIComponent(row.key)}`); text.textContent = d.text; text.hidden = false; text.scrollIntoView({ block: "nearest" }); })))))) : el("p", { class: "soft" }, r.note || "Nothing here."));
    set(more, el("button", { type: "button", disabled: offset === 0, onclick: () => { offset = Math.max(0, offset - 50); page().catch(fail); } }, "Previous"), el("button", { type: "button", disabled: r.rows.length < 50, onclick: () => { offset += 50; page().catch(fail); } }, "Next"));
  };
  m.show(list, more, text);
  page().catch(fail);
}

async function historyDialog(c, after) {
  const d = await api(`/api/corpora/${c.id}`);
  const inUse = d.corpus.state.inUse;
  const m = modal(`Earlier models of ${c.name}`, { wide: true, onClose: after });
  const adapter = pathField("Adapter folder", { placeholder: "folder with adapter_config.json" });
  const base = pathField("Base model it was trained on", { value: c.baseModel || "", want: "model", pick: "any" });
  const trained = pathField("Documents it has already learned (optional)", { want: "docs", pick: "file", placeholder: "a manifest.json or a list of document ids" });
  m.show(
    d.history.length ? el("div", { class: "scroll" }, el("table", {}, el("tbody", {}, [...d.history].reverse().map((h) => el("tr", {},
      el("td", {}, h.runId ? el("a", { href: `#/runs/${h.runId}` }, `Run of ${when(h.at)}`) : `Added by you ${when(h.at)}`, el("div", { class: "soft small" }, h.adapter || h.full || h.checkpoint)),
      el("td", { class: "num" }, inUse?.id === h.id ? el("span", { class: "pill good" }, "In use") : act("Go back to this one", async () => { await post(`/api/corpora/${c.id}/revert`, { id: h.id }); m.close(); })))))))
      : el("p", { class: "soft" }, "No model has been put into use yet."),
    inUse ? el("div", { class: "row" }, act("Use the plain base model again", async () => { await post(`/api/corpora/${c.id}/revert`, { id: null }); m.close(); })) : null,
    d.runs.length ? el("details", {}, el("summary", {}, "Every run of this corpus"), el("div", { class: "stack tight" }, d.runs.map((r) => el("a", { href: `#/runs/${r.id}` }, `${r.title}: ${r.status}, ${when(r.createdAt)}`)))) : null,
    c.method !== "scratch" ? el("details", {}, el("summary", {}, "Put an adapter you already have into use"),
      el("div", { class: "stack" }, adapter.node, base.node, trained.node, el("div", { class: "row end" }, act("Use this adapter", async () => {
        const r = await post(`/api/corpora/${c.id}/adopt`, { adapter: adapter.value, base: base.value, trainedList: trained.value });
        toast(`In use now; ${num(r.inUse.trained)} documents marked as already learned`); m.close();
      }, { class: "primary" })))) : null);
}
