// Preparing a corpus: PDFs and pictures of pages become clean text, and the train-ready file comes out of it.
// One panel on the corpus page, and a viewer that shows a page beside the words read from it.
import { el, set, api, post, toast, fail, act, modal, icon, browse, num, short, expert, when } from "/ui.js";

const METHOD = { text: ["read from the file", "good"], surya: ["read by Surya OCR", "blue"], tesseract: ["read by Tesseract OCR", "blue"], "left out": ["left out", "bad"], waiting: ["not read yet", "warn"] };
const saved = () => JSON.parse(localStorage.getItem("ft.prep") || "{}");
const remember = (patch) => localStorage.setItem("ft.prep", JSON.stringify({ ...saved(), ...patch }));

export const prepStatus = (id) => api(`/api/corpora/${id}/prep`);

export function prepPanel(c, { onAdd, onDone }) {
  const node = el("section", { class: "panel prep" });
  let status = null, drawn = "", showAll = false, wasRunning = false, asking = false;

  const options = () => ({ mode: "auto", engine: status?.engines?.surya.ok ? "surya" : "tesseract", device: "card", headers: true, pageNumbers: true, joinWords: true, joinLines: true, dpi: 192, languages: "eng", minConfidence: 0, ...saved() });

  async function start(again) {
    const o = { ...options(), again };
    if (!status.engines[o.engine]?.ok) o.engine = status.engines.surya.ok ? "surya" : "tesseract";
    const { runId } = await post(`/api/corpora/${c.id}/prep`, o);
    toast("Preparing started");
    drawn = "";
    await refresh();
    return runId;
  }

  function choices() {
    const o = options();
    const pick = (label, key, list, help) => el("label", { class: "field" }, label,
      el("select", { onchange: (e) => { remember({ [key]: e.target.value }); drawn = ""; draw(); } }, list.map(([v, t, off]) => el("option", { value: v, selected: o[key] === v, disabled: !!off }, t))), help ? el("span", { class: "help" }, help) : null);
    const tick = (label, key) => el("label", { class: "check" }, el("input", { type: "checkbox", checked: o[key], onchange: (e) => remember({ [key]: e.target.checked }) }), label);
    const eng = status.engines;
    const engines = [["surya", eng.surya.ok ? "Surya (best quality)" : "Surya (not set up here)", !eng.surya.ok], ["tesseract", eng.tesseract.ok ? "Tesseract (lighter, rougher)" : "Tesseract (not set up here)", !eng.tesseract.ok]];
    const main = el("div", { class: "grid" },
      pick("How to read the pages", "mode", [["auto", "Automatic: OCR only the scans"], ["ocr", "OCR every page"], ["text", "No OCR: only text already in the file"]], "Automatic keeps a PDF's own text when it is sound."),
      pick("OCR program", "engine", engines),
      o.engine === "surya" ? pick("Where Surya runs", "device", [["card", "Graphics card (fast)"], ["processor", "Processor (far too slow for real work)"]]) : null);
    if (!expert()) return main;
    const number = (label, key, attrs, help) => el("label", { class: "field" }, label, el("input", { type: "number", value: o[key], ...attrs, onchange: (e) => remember({ [key]: Number(e.target.value) }) }), help ? el("span", { class: "help" }, help) : null);
    return el("div", { class: "stack" }, main,
      el("div", { class: "grid" },
        number("Sharpness of page pictures (dots per inch)", "dpi", { min: 96, max: 400, step: 8 }),
        number("Leave out OCR pages less sure than", "minConfidence", { min: 0, max: 1, step: 0.05 }, "0 keeps every readable page. 0.7 is strict."),
        el("label", { class: "field" }, "Tesseract languages", el("input", { type: "text", value: o.languages, onchange: (e) => remember({ languages: e.target.value }) }), el("span", { class: "help" }, `Installed: ${eng.tesseract.languages?.join(", ") || "none"}`))),
      el("div", { class: "row", style: "gap:18px" }, tick("Take off repeated headers and footers", "headers"), tick("Take off page numbers", "pageNumbers"), tick("Mend words split at line ends", "joinWords"), tick("Join lines broken mid-sentence", "joinLines")));
  }

  function flow() {
    const s = status;
    const steps = [["file", num(s.files), "PDFs and scans"], ["check", num(s.prepared), "turned into text"], ["search", num(s.ocrPages), "pages read by OCR"], ["x", num(s.leftOutPages), "pages left out"], ["download", s.file ? short(s.file.documents) : "–", "in the train-ready file"]];
    return el("div", { class: "flow" }, steps.map(([sign, figure, label], i) => el("div", { class: `flow-step${i === 4 && s.file ? " lit" : ""}` }, icon(sign, 18), el("b", {}, figure), el("span", {}, label))));
  }

  function docCard(d, i) {
    const chips = d.state === "waiting" ? [el("span", { class: "pill warn" }, "Not prepared yet")]
      : Object.entries(d.methods || {}).map(([m, n]) => el("span", { class: `pill ${METHOD[m]?.[1] || ""}` }, `${num(n)} ${METHOD[m]?.[0] || m}`));
    const open = () => viewer(c, d);
    return el("div", { class: "doc", role: "button", tabindex: "0", "aria-label": d.file, onclick: open, onkeydown: (e) => { if (e.key === "Enter") open(); } },
      el("div", { class: "doc-page" }, i < 24 ? el("img", { src: `/api/corpora/${c.id}/prep/page?id=${d.id}&n=0`, alt: "", loading: "lazy", onerror: (e) => e.target.replaceWith(icon("file", 34)) }) : icon("file", 34)),
      el("div", { class: "doc-meta" }, el("div", { class: "doc-name", title: d.file }, d.file),
        el("div", { class: "soft small" }, [d.pages ? `${num(d.pages)} page${d.pages === 1 ? "" : "s"}` : "", d.chars ? `${short(d.chars)} characters` : ""].filter(Boolean).join(", ")),
        el("div", { class: "row", style: "gap:5px" }, chips, d.check ? el("span", { class: "pill warn" }, `${d.check} to check`) : null),
        d.problem ? el("div", { class: "small", style: "color:var(--red)" }, d.problem) : null));
  }

  function output() {
    const f = status.file;
    if (!f) return null;
    return el("div", { class: "note blue ready" },
      el("div", { class: "grow" }, el("b", {}, `Train-ready file: ${num(f.documents)} documents`), el("div", { class: "small" }, `${short(f.chars)} characters, made ${when(f.made)}. ${num(f.test)} more are kept aside for testing.`), expert() ? el("div", { class: "mono", style: "overflow-wrap:anywhere" }, f.file) : null),
      el("a", { class: "btn", href: `/api/corpora/${c.id}/prep/file`, download: "" }, icon("download", 16), "Download"),
      act([icon("folder", 16), "Save a copy to…"], async () => {
        const to = await browse({ title: "Save the train-ready file into", want: "folder", pick: "folder", confirm: "Save here" });
        if (to) toast(`Saved to ${(await post(`/api/corpora/${c.id}/prep/save`, { to })).saved}`);
      }));
  }

  function draw() {
    const s = status;
    if (!s || !s.applies) { node.hidden = true; return; }
    node.hidden = false;
    const key = JSON.stringify([s, showAll, expert()]);
    if (key === drawn) return;
    drawn = key;
    if (!s.files) {
      // nothing that needs preparing: word, web and text files are read as they are
      set(node, el("div", { class: "row between" }, el("div", {}, el("h2", {}, "Have PDFs or scans?"), el("p", { class: "soft small" }, "Add them and they are turned into clean text here, ready to train on. Word, web and text files need no preparing.")),
        c.kind === "papers" ? null : el("button", { type: "button", class: "primary", onclick: onAdd }, icon("clip", 16), "Add PDFs or scans")));
      return;
    }
    const running = s.run;
    const eng = s.engines;
    const none = !eng.surya.ok && !eng.tesseract.ok;
    set(node,
      el("div", { class: "row between" }, el("h2", {}, "Prepare documents"), s.waiting && !running ? el("span", { class: "pill warn" }, `${num(s.waiting)} waiting`) : !running ? el("span", { class: "pill good" }, "All prepared") : null),
      el("p", { class: "soft small" }, "PDFs and scanned pages are turned into clean text before training. Pages that cannot be read properly are left out, never guessed."),
      flow(),
      running ? el("a", { class: "note blue", href: `#/runs/${running.id}` },
        el("div", {}, `${running.progress?.stage === "ocr" ? "Reading scans" : running.progress?.stage || running.status}${running.progress?.of ? `: ${num(running.progress.step)} of ${num(running.progress.of)}` : ""}. Open to watch or stop it.`),
        el("div", { class: "meter", style: "margin-top:8px" }, el("i", { style: `width:${Math.max(3, running.progress?.percent || 0)}%` })))
        : el("div", { class: "stack" },
          none ? el("div", { class: "note warn" }, "No OCR program is set up, so only PDFs with text in them can be read. See This PC.") : null,
          el("div", { class: "row" },
            s.waiting ? act([icon("play", 16), `Prepare ${num(s.waiting)} file${s.waiting === 1 ? "" : "s"}`], () => start(false), { class: "primary big" }) : act("Prepare everything again", () => start(true)),
            c.kind === "papers" ? null : el("button", { type: "button", onclick: onAdd }, icon("clip", 16), "Add more")),
          el("details", { open: expert() }, el("summary", {}, "How the pages are read"), choices())),
      output(),
      el("div", { class: "docs" }, s.documents.slice(0, showAll ? 400 : 8).map(docCard)),
      s.documents.length > 8 ? el("button", { type: "button", class: "ghost", onclick: () => { showAll = !showAll; drawn = ""; draw(); } }, showAll ? "Show fewer" : `Show all ${num(s.files)}`) : null);
  }

  async function refresh() {
    if (asking) return;
    asking = true;
    try {
      status = await prepStatus(c.id);
      const running = !!status.run;
      draw();
      if (wasRunning && !running) onDone?.();
      wasRunning = running;
    } catch (e) { set(node, el("div", { class: "note bad" }, `The preparing stage: ${e.message}`)); drawn = ""; }
    finally { asking = false; }
  }

  return { node, refresh, get running() { return wasRunning; } };
}

// one document: the page as it looks, beside what was read from it
export async function viewer(c, d) {
  const m = modal(d.file, { wide: true });
  m.dlg.classList.add("viewer");
  let pages = null, at = 0, removed = null;
  const picture = el("div", { class: "view-page" }), words = el("div", { class: "view-text" }), bar = el("div", { class: "row between" });
  m.show(bar, el("div", { class: "view" }, picture, words));
  try {
    const r = await api(`/api/corpora/${c.id}/prep/doc?id=${d.id}`);
    pages = r.pages; removed = r.removed;
  } catch { pages = null; }
  const count = pages?.length || 1;
  function draw() {
    const p = pages?.[at];
    set(picture, el("img", { src: `/api/corpora/${c.id}/prep/page?id=${d.id}&n=${p ? p.n : 0}`, alt: `Page ${at + 1} of ${d.file}` }));
    set(words, p ? [
      el("div", { class: "row" }, el("span", { class: `pill ${METHOD[p.method]?.[1] || ""}` }, METHOD[p.method]?.[0] || p.method), p.confidence !== null && p.confidence !== undefined ? el("span", { class: "pill" }, `${Math.round(p.confidence * 100)}% sure`) : null, p.check ? el("span", { class: "pill warn" }, "worth a look") : null),
      p.why && p.method === "left out" ? el("div", { class: "note bad" }, `Not used for training: ${p.why}.`) : null,
      el("pre", {}, p.text || "(no words)"),
      removed?.lines?.length ? el("p", { class: "soft small" }, `Taken off the pages before training: ${removed.lines.map((x) => `“${x}”`).join(", ")}${removed.pageNumbers ? " and the page numbers" : ""}.`) : null,
    ] : el("p", { class: "soft" }, "Not prepared yet. Press Prepare to see the words."));
    set(bar,
      el("div", { class: "row" },
        el("button", { type: "button", class: "icon", "aria-label": "Page before", disabled: at === 0, onclick: () => { at--; draw(); } }, icon("back", 16)),
        el("span", {}, `Page ${at + 1} of ${count}`),
        el("button", { type: "button", class: "icon", "aria-label": "Next page", disabled: at >= count - 1, onclick: () => { at++; draw(); } }, icon("next", 16))),
      p ? act("Copy this page's text", async () => { await navigator.clipboard.writeText(p.text); toast("Copied"); }, { class: "ghost" }) : null);
  }
  try { draw(); } catch (e) { fail(e); }
}
