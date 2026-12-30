// The Help button's window. app/help.mjs decides who answers; this only shows the conversation.
import { el, set, api, post, modal, prose, icon } from "/ui.js";

const talk = []; // { question, answer?, error?, by } kept while the page is open
let waiting = false;

const EXAMPLES = ["How do I add my documents?", "What does this page tell me?", "How long would training take, and what should I start with?", "Why can a model not be taught?"];

export function openHelp() {
  const m = modal("Help", { wide: true });
  const who = el("div"), log = el("div", { class: "stack" });
  const box = el("textarea", { rows: 2, placeholder: "Ask about the program or about what is on this page", "aria-label": "Your question" });
  const send = el("button", { type: "button", class: "primary", onclick: () => ask(box.value) }, "Ask");
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(box.value); } });
  let can = false;

  function draw() {
    set(log, talk.map((t) => el("div", { class: "stack tight" }, el("div", { class: "asked" }, t.question),
      t.answer ? el("div", { class: "stack tight" }, prose(t.answer), el("span", { class: "faint small" }, t.by))
        : t.error ? el("div", { class: "note bad" }, t.error)
          : el("div", { class: "note blue" }, `${t.by || "The model"} is answering. This can take a few minutes; you can close this and come back.`))),
      talk.length ? null : el("div", { class: "row" }, EXAMPLES.map((q) => el("button", { type: "button", disabled: !can, onclick: () => ask(q) }, q))));
    send.disabled = waiting || !can;
    log.lastElementChild?.scrollIntoView({ block: "nearest" });
  }

  async function ask(question) {
    const q = String(question || "").trim();
    if (!q || waiting || !can) return;
    const turn = { question: q };
    talk.push(turn);
    box.value = "";
    waiting = true;
    draw();
    try {
      const { id, by } = await post("/api/help/ask", { question: q, page: location.hash });
      turn.by = by;
      draw();
      for (;;) {
        await new Promise((r) => setTimeout(r, 2000));
        const r = await api(`/api/help/ask/${id}`);
        if (!r.done) continue;
        if (r.error) turn.error = r.error; else turn.answer = r.answer;
        break;
      }
    } catch (e) { turn.error = e.message; }
    waiting = false;
    draw();
    lastDraw?.();
  }
  lastDraw = draw;

  m.show(who, log, el("div", { class: "row top" }, el("div", { class: "grow" }, box), send));
  draw();
  api("/api/help").then((h) => {
    can = h.mode !== "nothing";
    set(who, h.by ? el("p", { class: "soft small row" }, icon("chat", 15), `${h.by} answers. It can read this program's guide and figures, not your documents, and it changes nothing.`,
      h.studio ? el("a", { href: h.studio, target: "_blank", rel: "noreferrer" }, "Open the studio to have it do things") : null) : null,
    h.note ? el("div", { class: h.mode === "agent" ? "soft small" : "note warn" }, h.note) : null);
    draw();
    box.focus();
  }).catch((e) => set(who, el("div", { class: "note bad" }, e.message)));
}
let lastDraw = null; // the open window's redraw, for an answer that arrives after it was closed and opened again
