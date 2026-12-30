// "What is in it": one corpus looked at before anything is trained on it. The figures come from corpus/insights.py
// (or, for a paper set, corpus/tools/prepare.py); app/insights.mjs serves them. #/insights/<corpus id>
// Another part of the program may add a tab here: a file web/versions.js exporting versionsPanel(corpus).
import { el, sv, set, api, post, toast, fail, act, icon, segmented, num, short, when, fileName, prose } from "/ui.js";

const NIGHT = 10, WEEK = 7 * 24, MONTH = 30 * 24; // hours of training
const long = (hours) => (hours < 1 ? "under an hour" : hours < 48 ? `${hours < 10 ? hours.toFixed(1) : Math.round(hours)} hours` : hours < 24 * 90 ? `${Math.round(hours / 24)} days` : hours < 24 * 730 ? `${Math.round(hours / 24 / 30)} months` : `${(hours / 24 / 365).toFixed(1)} years`);
const countries = new Intl.DisplayNames(["en"], { type: "region", fallback: "code" });
// "uk" -> "United Kingdom"; a folder name that is not a country code stays as it is
const country = (code) => { try { return /^[a-z]{2}$/.test(code) ? countries.of(code.toUpperCase()) : code; } catch { return code; } };
const pct = (x) => (x >= 100 ? "all of it" : x >= 10 ? `${Math.round(x)}%` : x >= 0.1 ? `${x.toFixed(1)}%` : "less than 0.1%");

export default async function insightsView({ root, arg, every, alive }) {
  const id = arg.split("/")[0];
  const { corpus } = await api(`/api/corpora/${id}`);
  const papers = corpus.kind === "papers";
  const noun = papers ? "full papers" : "documents";
  const body = el("div", { class: "stack wide" });
  const tabs = el("div");
  const other = el("div", { class: "stack wide", hidden: true });
  const state = { scope: (corpus.cats || []).length ? "ml" : "all", speed: "4bit", data: null, models: null };
  let drawn = "";

  root.append(
    el("a", { href: `#/corpora/${id}`, class: "row small" }, icon("back", 15), corpus.name),
    el("div", { class: "head" }, el("div", {}, el("h1", {}, `What is in ${corpus.name}`), el("p", {}, "Look at your material before you spend hours training on it."))),
    tabs, body, other);

  // the advice panel keeps what is typed in it while the figures are refreshed
  const advice = advicePanel(corpus, () => state.data);

  async function draw(force) {
    const d = await api(`/api/insights/${id}`);
    state.data = d;
    const key = JSON.stringify([d.insights?.made, d.blocked, d.failed, d.running, d.advice?.at, state.scope, state.speed]);
    if (key === drawn && !force) return;
    drawn = key;
    const ins = d.insights;
    const again = act(ins ? "Measure again" : "Measure it now", async () => { await post(`/api/insights/${id}/make`); await draw(); }, { class: ins ? "" : "primary big" });
    again.disabled = !!(d.running || d.blocked);
    const status = [
      d.running ? el("div", { class: "note blue" }, `Measuring: counting and reading a sample${d.running.progress ? `, ${d.running.progress}% done` : ""}. You can leave this page. `, el("a", { href: `#/runs/${d.running.id}` }, "Watch it")) : null,
      d.blocked ? el("div", { class: "note warn" }, d.blocked) : null,
      d.failed ? el("div", { class: "note bad" }, `The last attempt did not finish: ${d.failed}`) : null,
    ];
    if (!ins) {
      set(body, status, el("section", { class: "panel" }, el("h2", {}, "Not measured yet"),
        el("p", { class: "soft" }, "Measuring counts the documents by source, year and licence, and reads a sample to see how clean the text is. Nothing is changed or trained."),
        el("div", { class: "row" }, again)));
      return;
    }
    const topic = state.scope === "ml" ? (ins.topics || []).find((t) => t.id === "ml") : null;
    set(body,
      status,
      ins.topics?.length ? el("div", { class: "row" }, segmented([["all", "Everything"], ["ml", "Machine learning papers"]], state.scope, (v) => { state.scope = v; draw(true).catch(fail); }, "Which part of the set")) : null,
      figures(ins, topic),
      cardSize(ins, topic),
      topic && !(corpus.cats || []).length ? narrow(topic) : null,
      yearChart(topic ? topic.by_year : ins.by_year, noun),
      verdict(ins),
      sources(ins, topic),
      sample(ins),
      setAside(ins),
      advice.node,
      el("div", { class: "row" }, again, el("span", { class: "soft small" }, `Measured ${when(ins.made)}.`)));
    advice.update(d);
  }

  function figures(ins, topic) {
    const t = ins.totals;
    const items = topic
      ? [[topic.papers, "full papers"], [topic.tokens_estimate, "tokens, about"], [topic.median_chars, "characters in a middle-sized paper"], [topic.held_back, "kept for testing"]]
      : [[t.full_papers, noun], [t.full_paper_tokens_estimate, "tokens, about"], [t.records_kept - t.full_papers > 0 ? t.records_kept - t.full_papers : null, "books and abstracts besides"], [t.held_back_full_papers, "kept for testing"]];
    return el("section", { class: "panel" }, el("div", { class: "bignums" }, items.filter(([v]) => v !== null && v !== undefined).map(([v, label]) => el("div", {}, el("b", { title: num(v) }, short(v)), el("span", {}, label)))),
      topic ? el("p", { class: "soft small" }, topic.how) : (corpus.cats || []).length ? el("p", { class: "soft small" }, "These figures are for the whole paper set this corpus reads from. Choose Machine learning papers above for your part of it.") : null);
  }

  // the whole set as one line, and how much of it the card gets through in a night, a week and a month
  function cardSize(ins, topic) {
    const tt = ins.training_time;
    if (!tt) return null;
    const ref = tt.speed_reference;
    const rate = ref[`chars_per_hour_${state.speed}`];
    const chars = topic ? topic.chars : ins.totals.full_paper_chars;
    const docs = topic ? topic.papers : ins.totals.full_papers;
    const average = chars / Math.max(1, docs);
    const hours = chars / rate;
    const marks = [["A night", NIGHT], ["A week", WEEK], ["A month", MONTH]].map(([label, h], i) => ({ label, h, share: Math.min(100, (100 * h) / hours), docs: Math.min(docs, Math.round((rate * h) / average)), tone: ["#9ecbff", "#3987e5", "#1d4f8f"][i] }));
    const card = state.data.card?.name?.replace(/NVIDIA GeForce /, "");
    return el("section", { class: "panel" },
      el("div", { class: "row between" }, el("h2", {}, `All of it takes ${long(hours)} of training`),
        segmented([["4bit", "Fast way"], ["16bit", "Exact 16-bit"]], state.speed, (v) => { state.speed = v; draw(true).catch(fail); }, "Training speed")),
      el("div", { class: "reach", role: "img", "aria-label": marks.map((m) => `${m.label} covers ${pct(m.share)}`).join(", ") },
        [...marks].reverse().map((m) => el("i", { style: `width:${m.share}%;min-width:${m.share > 0 ? 3 : 0}px;background:${m.tone}` }))),
      el("div", { class: "reach-key" }, marks.map((m) => el("div", {}, el("span", { class: "soft small" }, el("i", { style: `background:${m.tone}` }), `${m.label} (${m.h === NIGHT ? "10 hours" : `${m.h / 24} days`})`),
        el("b", {}, short(m.docs)), el("span", { class: "soft small" }, `${noun}, ${pct(m.share)}`)))),
      el("p", { class: "soft small" }, `Worked out from a speed measured on ${ref.card} with ${ref.model}${card && !ref.card.includes(card) ? `. This PC has ${card}, so its hours will differ` : ""}.`,
        state.speed === "4bit" ? " The fast way was timed over a full run, and the finished model scored the same as with 16-bit experts." : ""));
  }

  function narrow(topic) {
    return el("section", { class: "panel" }, el("h2", {}, "Train on the machine learning papers only"),
      el("p", { class: "soft" }, `Makes a second corpus that reads the same folder and takes only these ${short(topic.papers)} papers. Nothing is copied.`),
      el("div", { class: "row" }, act("Make the machine learning corpus", async () => {
        const made = await post("/api/corpora", { name: `${corpus.name}: machine learning`, kind: "papers", path: corpus.path, baseModel: corpus.baseModel || "", method: corpus.method, watchHours: 0, icon: "spark",
          cats: ["cs.LG", "stat.ML", "cs.AI", "cs.CL", "cs.CV", "cs.NE"] });
        toast(`Made ${made.corpus.name}`);
        location.hash = `#/corpora/${made.corpus.id}`;
      }, { class: "primary" })));
  }

  // the grouped years, short enough to sit under a bar
  const YEAR_LABEL = { "before 1990": "older", "1990-1999": "1990s", "2000-2009": "2000s", "2010-2014": "2010-14" };

  function yearChart(rows, what) {
    const dated = (rows || []).filter((r) => r.year !== "no date" && r.year !== "impossible date");
    const undated = (rows || []).filter((r) => r.year === "no date" || r.year === "impossible date").reduce((n, r) => n + r.papers, 0);
    const known = dated.reduce((n, r) => n + r.papers, 0);
    // a chart of the few that carry a date would mislead about the rest
    if (known < 0.2 * (known + undated)) {
      return el("section", { class: "panel" }, el("h2", {}, "When it was written"),
        el("p", { class: "soft" }, `Only ${num(known)} of ${num(known + undated)} ${what} carry a date in the corpus list, too few to draw.`));
    }
    if (!dated.length) return null;
    const order = (y) => (y === "before 1990" ? 0 : parseInt(y, 10));
    dated.sort((a, b) => order(a.year) - order(b.year));
    const W = 1000, H = 230, base = 200, top = Math.max(...dated.map((r) => r.papers));
    const step = W / dated.length, width = Math.max(4, Math.min(64, step - 8));
    const tip = el("div", { class: "tip", hidden: true });
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${what} by year` }, sv("line", { x1: 0, x2: W, y1: base, y2: base, stroke: "var(--line-2)" }));
    dated.forEach((r, i) => {
      const x = i * step + (step - width) / 2, h = Math.max(2, (170 * r.papers) / top), y = base - h, radius = Math.min(4, h);
      svg.append(sv("path", { d: `M${x} ${base}V${y + radius}q0 ${-radius} ${radius} ${-radius}h${width - 2 * radius}q${radius} 0 ${radius} ${radius}V${base}z`, fill: "var(--s1)" }),
        sv("text", { x: x + width / 2, y: base + 20, "text-anchor": "middle" }, YEAR_LABEL[r.year] || r.year));
      if (r.papers === top) svg.append(sv("text", { x: x + width / 2, y: y - 7, "text-anchor": "middle" }, short(r.papers)));
      const hit = sv("rect", { x: i * step, y: 0, width: step, height: base, fill: "transparent", tabindex: "0", "aria-label": `${r.year}: ${num(r.papers)} ${what}` });
      const show = () => { tip.textContent = `${r.year}: ${num(r.papers)} ${what}`; tip.hidden = false; tip.style.left = `${Math.min(80, (100 * i) / dated.length)}%`; tip.style.top = "0"; };
      for (const [on, fn] of [["pointerenter", show], ["focus", show], ["pointerleave", () => { tip.hidden = true; }], ["blur", () => { tip.hidden = true; }]]) hit.addEventListener(on, fn);
      svg.append(hit);
    });
    return el("section", { class: "panel" }, el("h2", {}, "When it was written"), el("div", { class: "chart" }, svg, tip),
      undated ? el("p", { class: "soft small" }, `${num(undated)} ${what} carry no usable date and are not in the chart.`) : null);
  }

  function verdict(ins) {
    const list = (title, items, sign, tone) => el("section", { class: "panel" }, el("h2", {}, title),
      items?.length ? el("ul", { class: "findings" }, items.map((x) => el("li", {}, el("span", { class: tone }, icon(sign, 16)), el("span", {}, x)))) : el("p", { class: "soft" }, "Nothing to report."));
    const pair = el("div", { class: "pair" }, list("What is good", ins.good, "check", "good"), list("What is flawed", ins.flaws, "x", "warn"));
    if (!ins.notes?.length) return pair; // things to know that are not faults
    return el("div", { class: "stack" }, pair, el("section", { class: "panel" }, el("h2", {}, "Worth knowing"), el("ul", {}, ins.notes.map((x) => el("li", {}, x)))));
  }

  function bars(rows, total) {
    const top = Math.max(1, ...rows.map((r) => r[1]));
    return el("div", { class: "bars" }, rows.map(([name, n, note]) => el("div", { class: "bar-row" }, el("span", { title: name }, name),
      el("div", { class: "track" }, el("i", { style: `width:${Math.max(1, (100 * n) / top)}%;background:var(--s1)` })),
      el("span", { class: "soft" }, `${short(n)}${total ? `, ${pct((100 * n) / total)}` : ""}`, note ? el("span", { class: `pill ${note[0]}`, style: "margin-left:8px" }, note[1]) : null))));
  }

  function sources(ins, topic) {
    const all = ins.totals.full_papers, licences = topic ? topic.by_licence : ins.by_licence;
    const lic = licences.slice(0, 8).map((l) => {
      const open = ["cc0", "cc-by", "cc-by-sa"].includes(l.licence) || l.may_be_reused_in_a_sold_model;
      return [l.licence || "(none stated)", l.papers, open ? ["good", "can be reused"] : ["warn", "check first"]];
    });
    const panel = (title, rows, total) => (rows.length ? el("section", { class: "panel" }, el("h2", {}, title), bars(rows, total)) : null);
    return el("div", { class: "stack wide" },
      topic ? panel("Where the text came from", topic.by_form.map((f) => [f.form, f.papers]), topic.papers)
        : panel(`By ${(ins.field_name || "field").toLowerCase()}, by amount of text in characters`, [...ins.by_field].sort((a, b) => b.chars - a.chars).slice(0, 14).map((f) => [ins.field_name === "Country" ? country(f.field) : f.field, f.chars]), ins.totals.full_paper_chars),
      topic ? null : panel("By source", ins.by_source.slice(0, 14).map((s) => [`${s.source}${s.kind && s.kind !== "full" ? ` (${s.kind})` : ""}`, s.kept])),
      panel("Licences", lic, topic ? topic.papers : all),
      topic ? null : panel("Languages", (ins.by_language || []).slice(0, 10).map((l) => [l.language, l.papers]), all),
      !topic && ins.by_length ? panel("How long the documents are, in characters", ins.by_length.map((l) => [l.chars, l.papers]), all) : null);
  }

  function sample(ins) {
    const rows = ins.text_check?.by_source?.filter((r) => !r.error) || [];
    if (!rows.length) return null;
    const columns = [["source", "Source"], ["sampled", "Read"], ["median_chars", "Middle length"], ["very_short_lines_pct", "Very short lines %"], ["mostly_symbol_lines_pct", "Symbol lines %"],
      ["email_near_top_left_pct", "E-mail near top %"], ["hyphen_breaks_left_per_10k_chars", "Split words per 10k"], ["reference_list_left_pct", "Reference list left %"], ["damaged_characters_per_10k_chars", "Damaged per 10k"]]
      .filter(([k]) => rows.some((r) => r[k] !== undefined));
    return el("section", { class: "panel" }, el("h2", {}, "A sample of the text, read as training would read it"),
      el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, columns.map(([k, label]) => el("th", { class: k === "source" ? "" : "num" }, label)))),
        el("tbody", {}, rows.map((r) => el("tr", {}, columns.map(([k]) => el("td", { class: k === "source" ? "" : "num" }, k === "source" ? r[k] : num(r[k])))))))));
  }

  function setAside(ins) {
    const rows = ins.set_aside || [];
    if (!rows.length) return null;
    return el("section", { class: "panel" }, el("h2", {}, "Left out of training"),
      el("div", { class: "scroll" }, el("table", {}, el("tbody", {}, rows.map((r) => el("tr", {}, el("td", {}, r.meaning || r.why.replaceAll("_", " ")), el("td", { class: "num" }, num(r.papers))))))));
  }

  // another tab, when the part that provides it is there
  import("/versions.js").then(async (m) => {
    if (!m.versionsPanel || !alive()) return;
    const panel = await m.versionsPanel(corpus);
    if (!panel?.node || !alive()) return;
    other.append(panel.node);
    set(tabs, segmented([["overview", "Overview"], ["versions", "Versions and selection"]], "overview", (v) => {
      body.hidden = v !== "overview";
      other.hidden = v !== "versions";
      if (v === "versions") panel.refresh?.()?.catch?.(fail);
    }, "What to look at"));
  }).catch(() => { /* not part of this copy */ });

  await every(async () => { if (!document.querySelector("dialog[open]")) await draw(); }, 3000);
}

// ---------------------------------------------------------------- advice from a local model
function advicePanel(corpus, data) {
  const pick = el("select", { "aria-label": "Which model to ask" });
  const question = el("textarea", { rows: 2, placeholder: "Leave empty for general advice, or ask: how much of this should I train on first?", "aria-label": "Your question" });
  const address = el("input", { type: "text", placeholder: "http://192.168.1.20:8080/v1", "aria-label": "Address of another model" });
  const note = el("div");
  const answer = el("div", { class: "stack" });
  const ask = act("Ask for advice", async () => {
    const [server, model] = JSON.parse(pick.value);
    set(note, el("div", { class: "note blue" }, "The model is reading the figures. This can take a few minutes."));
    try {
      const r = await post(`/api/insights/${corpus.id}/advice`, { server, model, question: question.value });
      data().advice = r.advice;
      set(note);
      show(r.advice);
    } catch (e) { set(note, el("div", { class: "note bad" }, e.message)); }
  }, { class: "primary" });
  const asking = el("div", { class: "row" }, el("div", { class: "grow" }, pick), ask);
  // a model on this PC is not asked while the card is busy: the button says so by being off
  let cardBusy = false;
  const gate = () => { ask.disabled = cardBusy && !!pick.value && /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])[:/]/.test(JSON.parse(pick.value)[0]); };
  pick.addEventListener("change", gate);

  function fill(found) {
    const options = found.servers.flatMap((s) => s.models.map((m) => el("option", { value: JSON.stringify([s.url, m]) }, `${s.label}: ${fileName(m)}`)));
    set(pick, options);
    cardBusy = !!found.busy;
    gate();
    asking.hidden = question.hidden = !options.length;
    address.value = found.address || "";
    set(note, found.busy ? el("div", { class: "note warn" }, `${found.busy} A model on this PC is not asked until it is free.`)
      : options.length ? null : el("p", { class: "soft" }, "No model is answering. Start the studio's chat, LM Studio or Ollama, or give the address of one on another machine. Everything above works without it."));
  }
  const look = async () => fill(await api("/api/insights/models"));

  function show(a) {
    if (!a) return set(answer);
    set(answer, prose(a.text),
      el("p", { class: "soft small" }, `${fileName(a.model)}, ${when(a.at)}${a.question ? `. You asked: ${a.question}` : ""}. A model can be wrong: the figures above are what was measured.`),
      a.settings?.length ? el("div", { class: "stack tight" }, el("h3", {}, "Settings it suggests"),
        el("table", {}, el("tbody", {}, a.settings.map((s) => el("tr", {}, el("td", {}, s.label), el("td", { class: "num soft" }, `now ${s.was}`), el("td", { class: "num" }, `suggested ${s.value}`))))),
        el("div", { class: "row" }, act("Save these for this corpus", async () => {
          const now = (await api(`/api/corpora/${corpus.id}`)).corpus;
          const finetune = { ...now.training?.finetune, ...Object.fromEntries(a.settings.map((s) => [s.key, s.value])) };
          await api(`/api/corpora/${corpus.id}`, { method: "PUT", body: { training: { ...now.training, finetune } } });
          toast("Saved. The Train page starts from these.");
        }))) : null);
  }

  const node = el("section", { class: "panel" }, el("h2", {}, "Ask a model about it"),
    el("p", { class: "soft" }, "It is given the figures on this page, never your documents."),
    question, asking, note, answer,
    el("details", {}, el("summary", {}, "Use a model somewhere else"),
      el("div", { class: "row" }, el("div", { class: "grow" }, address), act("Use this address", async () => fill(await post("/api/insights/models", { url: address.value }))), act("Look again", look))));
  let started = false, shownAt = null;
  return {
    node,
    update(d) {
      if (!started) { started = true; look().catch(fail); }
      if ((d.advice?.at || null) !== shownAt) { shownAt = d.advice?.at || null; show(d.advice); }
    },
  };
}
