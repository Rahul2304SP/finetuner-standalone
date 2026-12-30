// Versions and selection: which documents of a corpus are current, older, ended or unstated, which are copies, and
// what of it all goes into training. A tab of "What is in it" (view-insights.js). The numbers come from
// corpus/versions.py through app/versions.mjs, and the training cut uses the same selection.
import { el, set, api, post, toast, fail, act, modal, ask, icon, ring, legend, segmented, num, short, when, expert } from "/ui.js";

const STATES = ["current", "older version", "ended", "not yet in force", "unknown"];
const NAME = { current: "Current", "older version": "Older version", ended: "Ended", "not yet in force": "Not yet in force", unknown: "The publisher does not say" };
const HEADING = { current: "Current", "older version": "Older", ended: "Ended", "not yet in force": "Not yet", unknown: "Not stated" };
const COLOUR = { current: "#3987e5", "older version": "#199e70", ended: "#d95926", "not yet in force": "#9085e9", unknown: "#6e6e73" };
const TONE = { current: "good", "older version": "", ended: "warn", "not yet in force": "blue", unknown: "" };
const PRESETS = [
  ["current", "Current law only", "Only what is in force now, each text once. Documents whose publisher does not say are left out.",
    { states: ["current"], duplicates: "drop", covered: "drop", unchangedRepeats: "drop", history: "plain" }],
  ["history", "Current law and its history", "Also older versions and ended law, each marked as such in a line above the text, so the model can tell them apart.",
    { states: ["current", "older version", "ended"], duplicates: "drop", covered: "drop", unchangedRepeats: "drop", history: "tagged" }],
  ["all", "Everything", "Every state, every copy, nothing marked.", { states: [...STATES], duplicates: "keep", covered: "keep", unchangedRepeats: "keep", history: "plain", off: {} }],
];

// choices not yet saved stay when the page is drawn again (switching between beginner and expert does that)
const drafts = new Map();

const regions = new Intl.DisplayNames(["en"], { type: "region", fallback: "code" });
export function place(code) {
  if (!code) return "No country given";
  if (!/^[A-Za-z]{2}$/.test(code)) return code;
  let name = code;
  try { name = regions.of(code.toUpperCase()); } catch { /* not a region: shown as it is */ }
  return name === code.toUpperCase() ? code : `${name} (${code})`;
}

const norm = (s) => {
  const off = Object.fromEntries(Object.entries(s?.off || {}).filter(([, v]) => v.length).map(([k, v]) => [k, v.map((x) => JSON.stringify(x, Object.keys(Object(x)).sort())).sort()]));
  return JSON.stringify([[...(s?.states || STATES)].sort(), s?.duplicates || "keep", s?.covered || "keep", s?.unchangedRepeats || "keep", s?.history || "plain", Object.keys(off).sort().map((k) => [k, off[k]])]);
};
const copyOf = (s) => JSON.parse(JSON.stringify(s || {}));

// a refusal of the engine or a reason a document is left out, in words
export function reason(why) {
  let m;
  if ((m = /^state not chosen: (.*)$/.exec(why))) return `${m[1] === "unknown" ? "Not stated" : NAME[m[1]] || m[1]}, not chosen`;
  if ((m = /^(.*) switched off$/.exec(why))) return `Switched off: ${m[1]}`;
  if ((m = /^left out by the catalogue: (.*)$/.exec(why))) return `Held back: ${m[1]}`;
  if (/^licence needed/.test(why)) return "A licence is needed";
  return { duplicate: "A copy of another document", "covered by another source": "Covered by another source", "unchanged repeat": "Unchanged repeat",
    "excluded by you": "Taken out by you", "language not in the corpus": "A language the corpus does not take" }[why] || why;
}

// the panel on the corpus page: the ring, three numbers and the way to the rest. Hidden for a corpus without rules.
export function versionsSummary(corpus) {
  const node = el("section", { class: "panel", hidden: true });
  const open = () => { localStorage.setItem("ft.versions", corpus.id); location.hash = `#/insights/${corpus.id}`; };
  async function refresh() {
    let d;
    try { d = await api(`/api/corpora/${corpus.id}/versions?brief=1`); } catch { return; } // the rest of the page does not depend on it
    node.hidden = !d.applies;
    if (!d.applies) return;
    const link = el("div", { class: "row" }, el("button", { type: "button", onclick: open }, "Versions and selection"));
    if (!d.built) return void set(node, el("h2", {}, "What you are training"), el("p", { class: "soft" }, d.problem || "The documents have not been sorted into current, older and ended yet."), link);
    const t = d.total, parts = STATES.map((s) => ({ name: NAME[s], value: t.states[s].records, color: COLOUR[s] }));
    set(node, el("h2", {}, "What you are training"),
      el("div", { class: "row", style: "gap:24px" },
        ring(parts, { size: 84, width: 11, label: parts.map((p) => `${p.name} ${p.value}`).join(", ") }),
        // with nothing chosen, the figure is the corpus's own count: it is what a training would really take today
        el("div", { class: "bignums grow" }, (d.saved ? [[t.records, "documents"], [t.in.records - t.heldForTesting.records, "go into training"], [t.out.records, "left out"]]
          : [[t.records, "documents"], [d.catalogue?.trains, "go into training"]]).filter(([v]) => v !== null && v !== undefined)
          .map(([v, label]) => el("div", {}, el("b", { title: num(v) }, short(v)), el("span", {}, label))))),
      legend(parts.filter((p) => p.value)),
      d.saved ? null : el("p", { class: "soft small" }, "Nothing has been chosen yet, so training takes every usable document, exact copies once."),
      link);
  }
  return { node, refresh };
}

export async function versionsPanel(corpus) {
  const base = `/api/corpora/${corpus.id}/versions`;
  const node = el("div", { class: "stack wide" }, el("p", { class: "soft" }, "Open this tab to see it."));
  const view = { unit: "records", by: "bySource", sort: ["records", -1], open: new Set(), show: new Set() };
  let data = null, counts = null, counting = 0, poll = null, loading = false;

  // the definition's own words for sources and countries; without them the id or the code is shown
  const names = () => data.data?.names || {};
  const sourceName = (id) => names()[id] || id;
  const idOf = (id) => (expert() && names()[id] ? id : null); // the id stays in reach in expert mode only
  const country = (code) => Object.entries(data.data?.jurisdictions || {}).find(([k]) => k.toLowerCase() === code.toLowerCase())?.[1].name || place(code);
  const plain = (s) => Object.keys(names()).sort((a, b) => b.length - a.length).reduce((text, id) => text.replaceAll(id, names()[id]), s);

  const working = () => drafts.get(corpus.id) || data.select;
  const unsaved = () => !!drafts.get(corpus.id) && norm(drafts.get(corpus.id)) !== norm(data.select);

  async function refresh() {
    if (loading) return;
    loading = true;
    try {
      if (!data) set(node, el("p", { class: "soft" }, "Counting..."));
      data = await api(base);
      counts = data.data || null;
      draw();
      if (data.built && drafts.get(corpus.id)) await recount();
    } catch (e) {
      set(node, el("div", { class: "note bad" }, e.message), el("div", { class: "row" }, act("Try again", refresh)));
    } finally { loading = false; }
    watch();
  }

  // while the corpus is being read the tab follows it
  function watch() {
    clearTimeout(poll);
    if (!data?.running) return;
    poll = setTimeout(() => { if (node.isConnected) refresh().catch(fail); }, 3000);
  }

  async function recount() {
    const mine = ++counting;
    draw();
    const got = await post(`${base}/count`, { select: working() });
    if (mine !== counting) return;
    counting = 0;
    counts = { ...data.data, total: got.total, bySource: got.bySource, byType: got.byType };
    draw();
  }

  // every change of the choice goes through here: nothing is saved until Save is pressed
  function change(edit) {
    const next = copyOf(working());
    edit(next);
    drafts.set(corpus.id, next);
    recount().catch((e) => { counting = 0; drafts.delete(corpus.id); counts = data.data; draw(); fail(e); });
  }

  async function save() {
    data = await api(`${base}/select`, { method: "PUT", body: { select: working() } });
    drafts.delete(corpus.id);
    counts = data.data || null;
    counting = 0;
    toast("Saved. Training of this corpus now takes this.");
    draw();
  }

  async function read() {
    await post(`${base}/read`);
    toast("Reading started");
    await refresh();
  }

  // ---------------------------------------------------------------- drawing
  function draw() {
    const y = document.scrollingElement?.scrollTop;
    const out = [];
    if (data.running) out.push(el("a", { class: "note blue", href: `#/runs/${data.running.id}` }, `Working: ${data.running.stage}${data.running.progress ? `, ${Math.round(data.running.progress)}% done` : ""}. You can leave this page. Open it.`));
    if (data.failed) out.push(el("div", { class: "note bad" }, `The last attempt did not finish: ${data.failed}`));
    if (!data.applies) out.push(noRules());
    else if (!data.built) out.push(notBuilt());
    else {
      out.push(glance(), choice(), breakdown());
      if (expert()) out.push(silence(), stated(), words());
      out.push(fresh());
    }
    set(node, out);
    if (y !== undefined) document.scrollingElement.scrollTop = y;
  }

  function noRules() {
    const c = data.catalogue;
    const figures = [[c?.total, data.corpus.kind === "papers" ? "papers listed" : "documents read"], [c?.listed, "papers listed so far"], [c?.usable, "usable"], [c?.exactCopies, "exact copies, left out"]].filter(([v]) => v !== null && v !== undefined);
    return el("section", { class: "panel" }, el("h2", {}, "No versions or states here"),
      el("p", { class: "soft" }, data.corpus.kind === "papers"
        ? "Version rules are for collections of law and guidance. For a paper set, the settings on the corpus page decide what is trained, and nothing here changes it."
        : "This corpus has no rules that say which documents are current, older or ended, so everything usable is trained, and exact copies are taken once. Nothing here changes how it trains."),
      figures.length ? el("div", { class: "bignums" }, figures.map(([v, label]) => el("div", {}, el("b", { title: num(v) }, short(v)), el("span", {}, label))))
        : el("p", { class: "soft small" }, "No counts yet: the corpus page shows them once its documents have been read."));
  }

  function notBuilt() {
    return el("section", { class: "panel" }, el("h2", {}, data.needsDerive ? "The list needs working out again" : "Not sorted yet"),
      el("p", { class: "soft" }, data.needsDerive ? data.problem : data.problem || "Reading the corpus finds the versions of each law, what has ended and which texts are copies. Nothing is changed or deleted."),
      data.running ? null : el("div", { class: "row" },
        !data.local ? el("span", { class: "soft" }, "This is done on the PC the program runs on.")
          : data.needsDerive ? act("Work it out again", async () => { await post(`${base}/derive`); await refresh(); }, { class: "primary" })
            : act("Read now", read, { class: "primary" })));
  }

  // ---------------------------------------------------------------- the glance
  const trained = (g) => ({ records: g.in.records - g.heldForTesting.records, chars: g.in.chars - g.heldForTesting.chars, tokens: g.in.tokens === undefined ? undefined : g.in.tokens - g.heldForTesting.tokens });

  function saveBar() {
    if (!data.local) return el("p", { class: "soft small" }, "The choice can only be saved on the PC the program runs on.");
    const changed = unsaved();
    const button = act("Save", save, { class: "primary" });
    button.disabled = !!(data.running || counting || (data.saved && !changed));
    return el("div", { class: "row" },
      !data.saved ? el("div", { class: "note blue grow" }, "Nothing has been chosen yet. Until you save, training takes what it takes today: ",
        data.catalogue?.trains !== null && data.catalogue?.trains !== undefined ? `${num(data.catalogue.trains)} documents: every usable one, exact copies once.` : "every usable document, exact copies once.", " The numbers here show what saving this choice would give.")
        : changed ? el("div", { class: "note warn grow" }, "You have changes that are not saved. Training still takes the saved choice.")
          : el("span", { class: "soft small grow" }, "Saved. Training takes exactly this."),
      changed ? el("button", { type: "button", onclick: () => { drafts.delete(corpus.id); counting = 0; counts = data.data; draw(); } }, "Undo changes") : null,
      button);
  }

  function glance() {
    const t = counts.total, got = trained(t);
    const parts = STATES.map((s) => ({ name: NAME[s], value: t.states[s].records, color: COLOUR[s] }));
    const why = Object.entries(t.why).sort((a, b) => b[1].records - a[1].records);
    const top = Math.max(1, ...why.map(([, v]) => v.records));
    const marks = [
      t.bySilence.records ? `${num(t.bySilence.records)} are taken as in force only because their publisher says nothing and the rules read that as in force.` : "",
      t.stated.records ? `${num(t.stated.records)} rest on a fact stated by the owner of this corpus, not on the publisher's record.` : "",
    ].filter(Boolean);
    const about = data.data.tokens;
    return el("section", { class: "panel" },
      el("div", { class: "row between" }, el("h2", {}, "What you are training"), counting ? el("span", { class: "soft small" }, "Counting...") : null),
      el("div", { class: "row", style: "gap:28px" },
        ring(parts, { size: 132, width: 16, label: parts.map((p) => `${p.name} ${p.value}`).join(", ") }),
        el("div", { class: "stack grow" },
          el("div", { class: "bignums" },
            el("div", {}, el("b", { title: num(got.records) }, short(got.records)), el("span", {}, "documents go into training")),
            el("div", {}, el("b", { title: num(got.chars) }, short(got.chars)), el("span", {}, "characters")),
            got.tokens !== undefined ? el("div", {}, el("b", { title: `about ${num(got.tokens)}` }, `~${short(got.tokens)}`), el("span", {}, "tokens, estimate")) : null,
            el("div", {}, el("b", { title: num(t.out.records) }, short(t.out.records)), el("span", {}, "left out")),
            el("div", {}, el("b", { title: num(t.heldForTesting.records) }, short(t.heldForTesting.records)), el("span", {}, "kept for testing"))),
          el("p", { class: "soft small" }, `${num(t.records)} documents in all, ${short(t.chars)} characters.`, about ? ` Tokens are an estimate from a sample of ${num(about.documents)} documents counted with ${about.tokenizer}.` : ""))),
      legend(parts.filter((p) => p.value)),
      marks.length ? el("div", { class: "note" }, marks.map((m) => el("div", {}, m))) : null,
      why.length ? el("div", { class: "stack tight" }, el("h3", {}, "Left out, and why"),
        el("div", { class: "bars" }, why.map(([name, v]) => el("div", { class: "bar-row", role: "button", tabindex: "0", style: "cursor:pointer", title: "See these documents",
          onclick: () => documents({ title: reason(name), set: "out", why: name }), onkeydown: (e) => { if (e.key === "Enter") documents({ title: reason(name), set: "out", why: name }); } },
          el("span", { title: reason(name) }, reason(name)), el("div", { class: "track" }, el("i", { style: `width:${Math.max(1, (100 * v.records) / top)}%;background:var(--s2)` })), el("span", { class: "soft" }, num(v.records)))))) : null,
      saveBar());
  }

  // ---------------------------------------------------------------- the choice
  function choice() {
    const now = working();
    const match = PRESETS.find(([, , , p]) => norm({ ...p, off: p.off ?? now.off }) === norm(now));
    const onPreset = (id) => change((s) => { const p = PRESETS.find((x) => x[0] === id)[3]; Object.assign(s, copyOf(p)); });
    const states = now.states || STATES;
    const two = (key, label, help) => el("div", { class: "field" }, label, segmented([["drop", "Take once"], ["keep", "Take all"]], now[key] || "keep", (v) => change((s) => { s[key] = v; }), label), el("span", { class: "help" }, help));
    return el("section", { class: "panel" }, el("h2", {}, "What goes in"),
      el("div", { class: "row" }, segmented(PRESETS.map(([id, label]) => [id, label]), match?.[0] || "", onPreset, "Ready-made choices")),
      el("p", { class: "soft small" }, match ? match[2] : !data.saved && !drafts.get(corpus.id) ? "Nothing is chosen yet. What you see is every state, with copies of the same text taken once." : "Your own choice."),
      expert() ? el("div", { class: "stack" },
        el("div", { class: "row" }, STATES.map((st) => {
          const box = el("input", { type: "checkbox", checked: states.includes(st), onchange: (e) => {
            const next = STATES.filter((x) => (x === st ? e.target.checked : states.includes(x)));
            if (!next.length) { e.target.checked = true; toast("Choose at least one state", true); return; }
            change((s) => { s.states = next; });
          } });
          return el("label", { class: "check" }, box, NAME[st]);
        })),
        el("div", { class: "row top", style: "gap:28px" },
          two("duplicates", "Copies of the same text", "The same wording found twice."),
          two("covered", "Covered by another source", "The same law from a second, weaker source."),
          two("unchangedRepeats", "Unchanged yearly repeats", "A version whose wording did not change."),
          el("div", { class: "field" }, "Older and ended law", segmented([["tagged", "Marked"], ["plain", "Not marked"]], now.history || "plain", (v) => change((s) => { s.history = v; }), "History"),
            el("span", { class: "help" }, "Marked: a line above the text says what it is."))),
        el("p", { class: "soft small" }, "A copy is only left out when the one preferred over it goes in.")) : null);
  }

  // ---------------------------------------------------------------- by country
  function columns() {
    const state = (s) => ({ id: s, label: HEADING[s], get: (g) => g.states[s], filter: { state: s } });
    const flag = (id, label, only) => ({ id, label, get: (g) => g[id], filter: { only } });
    return [
      { id: "records", label: "All", get: (g) => g, filter: {} },
      state("current"), state("older version"), state("ended"),
      ...(expert() ? [state("not yet in force")] : []),
      state("unknown"),
      ...(expert() ? [flag("duplicates", "Copies", "dup"), flag("unchangedRepeats", "Repeats", "repeat"),
        { ...flag("licenceNeeded", "Licence", "licence"), help: "These need a licence, so they are left out of training unless you tick them for a run." },
        { ...flag("notice", "Third-party notice", "notice"), help: "The page these came from carried a copyright line of another publisher." }] : []),
      { id: "in", label: "In training", get: trained, filter: { set: "in" } },
    ];
  }

  function breakdown() {
    const cols = columns();
    const unit = view.unit === "tokens" && !data.data.tokens ? "records" : view.unit;
    const value = (g, col) => col.get(g)[unit === "records" ? "records" : unit] ?? 0;
    const [sortBy, dir] = view.sort;
    const sortCol = cols.find((c) => c.id === sortBy);
    const second = view.by === "bySource" ? "source" : "doc_type";
    const rows = [...counts[view.by]].sort((a, b) => (sortCol ? dir * (value(a, sortCol) - value(b, sortCol)) : dir * country(a.key.jurisdiction).localeCompare(country(b.key.jurisdiction))));
    const head = (id, label, numeric, help) => el("th", { class: numeric ? "num" : "", title: help || null, "aria-sort": sortBy === id ? (dir < 0 ? "descending" : "ascending") : null },
      el("button", { type: "button", class: "cell", title: help || null, onclick: () => { view.sort = [id, sortBy === id ? -dir : id === "name" ? 1 : -1]; draw(); } }, label, sortBy === id ? (dir < 0 ? " ▾" : " ▴") : ""));
    const off = working().off || {};
    const within = off.within || [];

    const cell = (g, col, where, title) => {
      const v = value(g, col);
      const note = col.id === "current" && g.bySilence.records ? `${short(g.bySilence.records)} by silence`
        : g.statedStates[col.id] ? `${short(g.statedStates[col.id])} stated` : "";
      const full = `${num(v)}${unit === "tokens" ? " tokens, about" : unit === "chars" ? " characters" : " documents"}${note ? `. Of these documents, ${note}` : ""}`;
      return el("td", { class: "num" }, v ? el("button", { type: "button", class: "cell", title: full, onclick: () => documents({ title: `${title}: ${col.label.toLowerCase()}`, ...where, ...col.filter }) }, short(v)) : el("span", { class: "faint" }, "0"),
        note ? el("div", { class: "faint small" }, note) : null);
    };
    // a row can stand for several codes of the data: it is ticked while any of them goes in, half ticked when only some do
    const toggle = (outs, label, disabled, flip) => {
      const on = outs.some((x) => !x);
      const box = el("input", { type: "checkbox", checked: on, disabled, "aria-label": `${label} goes into training`, title: on ? "In: untick to leave out" : "Left out: tick to put back", onchange: (e) => flip(e.target.checked) });
      box.indeterminate = on && outs.some((x) => x);
      return box;
    };
    const listed = (list, item, on) => { const rest = (list || []).filter((x) => JSON.stringify(x) !== JSON.stringify(item)); return on ? rest : [...rest, item]; };
    const listedAll = (list, items, on) => items.reduce((l, item) => listed(l, item, on), list || []);
    const behind = (codes) => codes.map((c) => c || "(none)").join(",");

    const body = [];
    for (const g of rows) {
      const code = g.key.jurisdiction, name = country(code), codes = g.codes || [code], where = { jurisdiction: behind(codes) };
      const countryOut = codes.map((c) => (off.jurisdiction || []).includes(c));
      const open = view.open.has(code);
      body.push(el("tr", {},
        el("td", {}, toggle(countryOut, name, false, (on) => change((s) => { s.off = { ...s.off, jurisdiction: listedAll(s.off?.jurisdiction, codes, on) }; }))),
        el("td", {}, el("button", { type: "button", class: "cell", "aria-expanded": String(open), onclick: () => { if (open) view.open.delete(code); else view.open.add(code); draw(); } }, open ? "▾ " : "▸ ", name)),
        cols.map((col) => cell(g, col, where, name))));
      if (!open) continue;
      for (const sub of g.groups || []) {
        const key = sub.key[second], mine = sub.codes || codes;
        const label = !key ? (second === "source" ? "No source rule" : "No type given") : second === "source" ? sourceName(key) : key;
        const apart = sub.part ? country(sub.part) : "";
        const full = [name, label, apart].filter(Boolean).join(", ");
        const everywhere = (off[second] || []).includes(key);
        const countryOff = mine.every((c) => (off.jurisdiction || []).includes(c));
        const outs = mine.map((c) => everywhere || (off.jurisdiction || []).includes(c) || within.some((x) => x.jurisdiction === c && x[second] === key));
        const items = mine.map((c) => ({ jurisdiction: c, [second]: key }));
        body.push(el("tr", { class: "sub" },
          el("td", {}, toggle(outs, full, countryOff || everywhere, (to) => change((s) => { s.off = { ...s.off, within: listedAll(s.off?.within, items, to) }; }))),
          el("td", {}, el("span", { class: "soft", title: second === "source" ? idOf(key) : null }, label),
            apart ? el("div", { class: "faint small" }, apart) : null,
            second === "source" && idOf(key) ? el("div", { class: "faint small" }, key) : null),
          cols.map((col) => cell(sub, col, { jurisdiction: behind(mine), [second]: key || "(none)" }, full))));
      }
    }
    const units = [["records", "Documents"], ["chars", "Characters"], ...(data.data.tokens ? [["tokens", "Tokens, about"]] : [])];
    const search = el("input", { type: "search", placeholder: "Find a document by words in its title, for example 80C", "aria-label": "Words in the title" });
    const find = () => documents({ title: "Documents found", q: search.value });
    search.addEventListener("keydown", (e) => { if (e.key === "Enter") find(); });
    return el("section", { class: "panel" },
      el("div", { class: "row between" }, el("h2", {}, "By country"),
        el("div", { class: "row" },
          expert() ? segmented([["bySource", "By source"], ["byType", "By document type"]], view.by, (v) => { view.by = v; draw(); }, "What a country opens to") : null,
          segmented(units, unit, (v) => { view.unit = v; draw(); }, "Count in"))),
      el("p", { class: "soft small" }, "Open a country to see where its documents come from. Untick a row to leave it out. Press a number to see the documents."),
      el("div", { class: "scroll" }, el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "Use"), head("name", "Country", false), cols.map((c) => head(c.id, c.label, true, c.help)))),
        el("tbody", {}, body))),
      el("div", { class: "row" }, el("div", { class: "grow" }, search), el("button", { type: "button", onclick: find }, "Find")),
      unsaved() || !data.saved ? saveBar() : null);
  }

  // ---------------------------------------------------------------- how the publishers are read
  async function reading(body, path = "rules") {
    data = await api(`${base}/${path}`, { method: "POST", body });
    counts = data.data || null;
    counting = 0;
    draw();
    if (drafts.get(corpus.id)) await recount();
  }

  const remembered = (id, summary, ...children) => {
    const box = el("details", { open: view.show.has(id) }, el("summary", {}, summary), ...children);
    box.addEventListener("toggle", () => { if (box.open) view.show.add(id); else view.show.delete(id); });
    return box;
  };

  function silence() {
    const rules = data.data.rules.filter((r) => r.bySilence || r.nothingSaid).sort((a, b) => b.bySilence + b.nothingSaid - a.bySilence - a.nothingSaid);
    const which = (match) => Object.entries(match || {}).filter(([k]) => k !== "converter").map(([k, v]) => `${k.replace(/_/g, " ")}: ${[v].flat().join(", ")}`).join("; ");
    return el("section", { class: "panel" }, el("h2", {}, "When a record says nothing"),
      el("p", { class: "soft" }, "Each choice here is a statement about the publisher. Read silence as in force only if it keeps its pages up to date and takes dead law down or marks it. Changing it takes a few seconds and reads nothing again."),
      remembered("silence", `How silence is read, publisher by publisher (${rules.length})`,
        el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Source"), el("th", { class: "num" }, "Silent records"), el("th", {}, "Silence means"))),
          el("tbody", {}, rules.map((r) => {
            const pick = segmented([["current", "In force"], ["unknown", "Keep as not stated"]], r.silentMeans, (v) => { if (v !== r.silentMeans) reading({ index: r.index, silentMeans: v }).catch((e) => { fail(e); draw(); }); }, `Silence in ${sourceName(r.name)}`);
            if (!data.local || data.running) for (const b of pick.children) b.disabled = true;
            return el("tr", {}, el("td", {}, el("span", { title: idOf(r.name) }, sourceName(r.name)), idOf(r.name) ? el("div", { class: "faint small" }, r.name) : null, which(r.match) ? el("div", { class: "faint small" }, which(r.match)) : null, r.note ? el("div", { class: "soft small" }, r.note) : null),
              el("td", { class: "num" }, num(r.bySilence + r.nothingSaid)), el("td", {}, pick));
          }))))));
  }

  // which documents a fact is about, in words
  const about = (f) => (f.work ? `Every version of ${f.work.name} from ${sourceName(f.work.source)}.`
    : `Records where ${[f.match].flat().map((c) => Object.entries(c).map(([k, v]) => `${k.replace(/_/g, " ")} is ${[v].flat().map((x) => (k === "source" ? sourceName(x) : x)).join(" or ")}`).join(" and ")).join("; or where ")}.`);

  function stated() {
    const facts = data.data.overrides;
    return el("section", { class: "panel" }, el("h2", {}, "Stated facts"),
      el("p", { class: "soft" }, "Things the publisher's records do not say and you know, such as that one Act has replaced another. They never change a document's text. To add one, open a document's versions."),
      facts.length ? facts.map((f, i) => el("div", { class: "panel flat stack tight", style: "background:var(--panel-2)" },
        el("div", { class: "row between" },
          el("b", {}, `${NAME[f.state] || f.state}${f.valid_to ? ` after ${f.valid_to}` : ""}${f.replaced_by ? `, replaced by ${f.replaced_by}` : ""}`),
          data.local ? act("Remove", async () => { if (await ask("Remove this fact?", "The documents go back to what their records say.", "Remove", { danger: true })) await reading({ remove: i, note: f.note }, "facts"); }, { class: "danger" }) : null),
        el("div", {}, f.note),
        el("div", { class: "soft small" }, `From: ${f.source}`),
        el("div", { class: "faint small" }, about(f)),
        el("div", { class: "soft small" }, `${num(f.matched)} records match; only those that had not already ended or been replaced take it.`))) : el("p", { class: "soft small" }, "None."));
  }

  function words() {
    const rows = data.data.words;
    const general = data.data.wordNotes.filter((n) => !n.word);
    const toCheck = rows.filter((r) => r.check).length + general.filter((n) => n.check).length;
    const options = (r) => [["", r.changed ? "Back to what the rules say" : `As the rules say: ${r.reads ? NAME[r.reads] || r.reads : "no meaning"}`], ...STATES.map((s) => [s, NAME[s]]), ["silent", "Says nothing"]];
    const table = () => {
      const body = [];
      let source = "";
      for (const r of rows) {
        if (r.source !== source) { source = r.source; body.push(el("tr", {}, el("th", { colspan: "4", title: idOf(source) }, sourceName(source), idOf(source) ? el("span", { class: "faint small" }, ` ${source}`) : null))); }
        const pick = el("select", { "aria-label": `What ${r.value} means` }, options(r).map(([v, label]) => el("option", { value: v }, label)));
        pick.value = r.changed ? r.reads : "";
        pick.disabled = !data.local || !!data.running;
        pick.addEventListener("change", () => reading({ source: r.source, field: r.field, word: r.value, state: pick.value || null }).catch((e) => { fail(e); draw(); }));
        body.push(el("tr", {},
          el("td", {}, r.value, r.meaning ? el("div", { class: "soft small" }, r.meaning) : null, r.check ? el("div", {}, el("span", { class: "pill warn", title: r.note || "" }, "check this")) : null),
          el("td", { class: "num" }, num(r.count)),
          el("td", {}, Object.entries(r.states).map(([s, n]) => el("div", { class: "small" }, `${NAME[s] || s}${Object.keys(r.states).length > 1 ? ` (${num(n)})` : ""}`))),
          el("td", {}, pick)));
      }
      return el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "The publisher's word"), el("th", { class: "num" }, "Records"), el("th", {}, "They ended up as"), el("th", {}, "Read it as"))), el("tbody", {}, body)));
    };
    return el("section", { class: "panel" }, el("h2", {}, "The publishers' own words"),
      el("p", { class: "soft" }, "What each status word in the records is taken to mean. A version that a later one replaces stays older whatever its word says."),
      toCheck ? el("div", { class: "note warn" }, `${toCheck} readings are marked "check this": they were translated, or follow from how records are laid out. Someone who knows the publisher should confirm them.`) : null,
      general.map((n) => el("div", { class: "small" }, el("span", { class: "pill warn" }, "check this"), " ", el("b", { title: idOf(n.source) }, sourceName(n.source)), `: ${n.meaning}. `, el("span", { class: "soft" }, n.note))),
      remembered("words", `All status words (${rows.length})`, table()));
  }

  // ---------------------------------------------------------------- keeping it fresh
  function fresh() {
    const d = data.data, f = d.fresh;
    const since = [f.added && `${num(f.added)} added`, f.changed && `${num(f.changed)} changed`, f.removed && `${num(f.removed)} removed`].filter(Boolean).join(", ");
    const behind = since || d.notInCatalogue;
    const again = act("Read again", read, { class: behind ? "primary" : "" });
    again.disabled = !!data.running || !data.local;
    const count = data.tokenizer?.found ? act(d.tokens ? "Count tokens again" : "Count tokens", async () => { await post(`${base}/tokens`); toast("Counting started"); await refresh(); }) : null;
    if (count) count.disabled = !!data.running || !data.local;
    return el("section", { class: "panel" }, el("h2", {}, "Keeping it up to date"),
      el("p", { class: "soft" }, `The corpus was read ${when(d.built)}. States are worked out as of ${d.today}.`),
      since ? el("div", { class: "note warn" }, `Since then, files: ${since}. Press Read again.`) : el("p", { class: "soft small" }, `${num(f.files)} files, none changed since.`),
      d.notInCatalogue ? el("div", { class: "note warn" }, `${num(d.notInCatalogue)} documents are listed here that the corpus page has not read yet, so training would leave them out. Press Read again.`) : null,
      d.problems.length ? el("div", { class: "stack tight" }, el("h3", {}, `${d.problems.length} problems with the rules`),
        d.problems.map(([kind, detail]) => el("div", { class: "note warn" }, `${kind}: ${plain(String(detail))}`))) : el("p", { class: "soft small" }, "The rules have no known problems."),
      expert() && d.notes.length ? remembered("notes", `Notes (${d.notes.length})`, d.notes.map((n) => el("div", { class: "soft small" }, plain(String(n))))) : null,
      expert() && d.nearPairs ? el("p", { class: "soft small" }, `${num(d.nearPairs)} pairs of different works have nearly the same wording. They are listed for information and nothing is done with them.`) : null,
      d.tokens ? el("p", { class: "soft small" }, `Tokens counted ${when(d.tokens.date)} with ${d.tokens.tokenizer}.`) : el("p", { class: "soft small" }, data.tokenizer?.found ? "Tokens have not been counted yet." : data.tokenizer?.missing || ""),
      el("div", { class: "row" }, again, count));
  }

  // ---------------------------------------------------------------- the documents behind a number
  const pill = (state) => el("span", { class: `pill ${TONE[state] || ""}` }, NAME[state] || state);
  const dates = (r) => (r.valid_from && r.valid_to ? `${r.valid_from} to ${r.valid_to}` : r.valid_from ? `from ${r.valid_from}` : r.valid_to ? `until ${r.valid_to}` : "");

  function documents({ title, q = "", ...filters }) {
    const box = modal(title, { wide: true });
    const words = el("input", { type: "search", value: q, placeholder: "Words in the title", "aria-label": "Words in the title" });
    const pick = el("select", { "aria-label": "State", style: "width:auto" }, el("option", { value: "" }, "Any state"), STATES.map((s) => el("option", { value: s }, NAME[s])));
    pick.value = filters.state || "";
    const list = el("div", { class: "stack" });
    let offset = 0;
    async function load() {
      set(list, el("p", { class: "soft" }, "Looking..."));
      try {
        const body = { ...filters, q: words.value, state: pick.value, offset };
        if (filters.set) body.select = working();
        const r = await post(`${base}/list`, body);
        const last = Math.min(r.total, offset + r.rows.length);
        set(list,
          el("p", { class: "soft small" }, r.total ? `${num(offset + 1)} to ${num(last)} of ${num(r.total)}` : "No documents."),
          r.rows.length ? el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Title"), el("th", {}, "State"), el("th", {}, "Dates"), el("th", { class: "num" }, "Characters"))),
            el("tbody", {}, r.rows.map((row) => el("tr", {},
              el("td", {}, el("button", { type: "button", class: "cell wrap", onclick: () => versions(row) }, row.title || row.key),
                el("div", { class: "faint small", title: idOf(row.source) }, [sourceName(row.source) || "no source rule", row.ver_label].filter(Boolean).join(", "), row.left ? `. Left out: ${reason(row.left)}` : "")),
              el("td", {}, pill(row.state), row.stated ? el("div", { class: "faint small" }, "stated fact") : row.basis === "silence" ? el("div", { class: "faint small" }, "by silence") : null),
              el("td", { class: "small" }, dates(row)),
              el("td", { class: "num" }, num(row.chars))))))) : null,
          el("div", { class: "row end" },
            offset ? el("button", { type: "button", onclick: () => { offset -= 50; load(); } }, "Previous 50") : null,
            last < r.total ? el("button", { type: "button", onclick: () => { offset += 50; load(); } }, "Next 50") : null));
      } catch (e) { set(list, el("div", { class: "note bad" }, e.message)); }
    }
    const again = () => { offset = 0; load(); };
    words.addEventListener("keydown", (e) => { if (e.key === "Enter") again(); });
    pick.addEventListener("change", again);
    box.show(el("div", { class: "row" }, el("div", { class: "grow" }, words), pick, el("button", { type: "button", onclick: again }, "Find")), list);
    load();
  }

  // ---------------------------------------------------------------- one document and its other versions
  function versions(row) {
    const box = modal(row.title || row.key, { wide: true });
    const K = encodeURIComponent(row.key);
    async function load() {
      box.show(el("p", { class: "soft" }, "Looking..."));
      try { show(await api(`${base}/work?key=${K}`)); } catch (e) { box.show(el("div", { class: "note bad" }, e.message)); }
    }
    function show(w) {
      const passages = el("div", { class: "stack" });
      const answer = el("div");
      const reader = el("div", { class: "stack" });
      const compare = async (a, b) => {
        set(passages, el("p", { class: "soft" }, "Comparing..."));
        const r = await api(`${base}/diff?a=${encodeURIComponent(a.key)}&b=${encodeURIComponent(b.key)}`);
        set(passages, el("h3", {}, `What changed from ${a.ver_label || "the earlier one"} to ${b.ver_label || "the later one"}`),
          r.changes.length ? r.changes.map((c) => el("div", { class: "pair" },
            el("div", { class: "note" }, el("div", { class: "faint small" }, "Before"), c.before || "(nothing)"),
            el("div", { class: "note blue" }, el("div", { class: "faint small" }, "After"), c.after || "(taken out)")))
            : el("p", { class: "soft" }, "The wording is the same."),
          r.passages > r.changes.length ? el("p", { class: "soft small" }, `${num(r.passages - r.changes.length)} more changed passages are not shown.`) : null);
        passages.scrollIntoView({ block: "nearest" });
      };
      const text = async (v) => {
        set(reader, el("p", { class: "soft" }, "Reading..."));
        const r = await api(`/api/corpora/${corpus.id}/show?key=${encodeURIComponent(v.key)}`);
        set(reader, el("h3", {}, `The start of ${v.ver_label || "the text"}`), el("pre", { class: "log" }, r.text));
        reader.scrollIntoView({ block: "nearest" });
      };
      const date = el("input", { type: "date", "aria-label": "Date", style: "width:auto" });
      const asAt = async () => {
        if (!date.value) { toast("Choose a date", true); return; }
        const r = await api(`${base}/asat?key=${K}&date=${date.value}`);
        set(answer, el("div", { class: `note ${r.inForce === true ? "blue" : "warn"}` },
          el("b", {}, r.version ? `${r.version.ver_label || r.version.title}${r.inForce === false ? " (not in force)" : r.inForce === null ? " (whether it was in force is not certain)" : " was in force"}` : r.inForce === false ? "Nothing of it was in force" : "The records do not allow an answer"),
          el("div", {}, `${r.how.charAt(0).toUpperCase()}${r.how.slice(1)}.`)));
      };
      const table = el("div", { class: "scroll" }, el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "Version"), el("th", {}, "State"), el("th", {}, "Dates"), el("th", {}, "Wording"), el("th", {}, ""))),
        el("tbody", {}, w.versions.map((v, i) => el("tr", { class: v.key === row.key ? "here" : "" },
          el("td", {}, v.ver_label || "only one", v.key === row.key ? el("div", { class: "faint small" }, "the one you opened") : null),
          el("td", {}, pill(v.state), el("div", { class: "faint small" }, v.why), v.stated ? el("div", { class: "faint small" }, `Stated: ${v.stated.note} (from: ${v.stated.source})`) : null),
          el("td", { class: "small" }, dates(v)),
          el("td", { class: "small" }, v.changed === null ? "first held" : v.changed ? `changed, ${v.changedChars === null ? "amount not measured" : `${num(v.changedChars)} characters`}` : "not changed", el("div", { class: "faint" }, `${num(v.chars)} characters`)),
          el("td", {}, el("div", { class: "row" },
            i ? act("Compare", () => compare(w.versions[i - 1], v), { class: "ghost" }) : null,
            act("Read", () => text(v), { class: "ghost" }))))))));
      const facts = () => {
        const validTo = el("input", { type: "date" }), by = el("input", { type: "text" }), note = el("input", { type: "text" }), from = el("input", { type: "text" });
        const field = (label, input) => el("label", { class: "field" }, label, input);
        return el("details", {}, el("summary", {}, "State that this has ended"),
          el("div", { class: "stack" },
            el("p", { class: "soft small" }, `For when the records do not say it. It applies to ${w.source ? "every version of this work that has not already ended or been replaced" : "this document"}. The text is not changed.`),
            el("div", { class: "pair" }, field("Last day in force", validTo), field("Replaced by (if anything)", by)),
            el("div", { class: "pair" }, field("Why", note), field("Where the fact comes from", from)),
            el("div", { class: "row end" }, act("Save this fact", async () => {
              await reading({ add: { source: w.source, work: w.work, key: row.key, valid_to: validTo.value, replaced_by: by.value, note: note.value, from: from.value } }, "facts");
              toast("Saved");
              await load();
            }, { class: "primary" }))));
      };
      box.show(
        el("p", { class: "soft small", title: idOf(w.source) }, `${sourceName(w.source) || "No source rule"}. ${w.versions.length === 1 ? "The corpus holds one version of this." : `${w.versions.length} versions, oldest first.`}`),
        table,
        el("div", { class: "row" }, el("span", {}, "In force on"), date, act("Ask", asAt)),
        answer, passages, reader,
        data.local && expert() && !data.running ? facts() : null);
    }
    load();
  }

  return { node, refresh };
}
