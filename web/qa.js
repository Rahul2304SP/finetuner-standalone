// The questions and answers of a corpus: have some written, read them, approve, change or reject them. Only approved
// pairs are ever trained on.
import { el, set, api, post, toast, fail, act, modal, icon, num, segmented, pathField } from "/ui.js";

const WORDS = [["pending", "Waiting for you"], ["approved", "Approved"], ["rejected", "Rejected"]];

// the line about pairs on a corpus page
export function qaPanel(c, open) {
  const line = el("p", { class: "soft" }, "Looking…");
  api(`/api/corpora/${c.id}/qa`).then(({ counts, fewest }) => {
    set(line, counts.total ? [el("b", {}, num(counts.approved)), " approved, ", el("b", {}, num(counts.pending)), " waiting for you to check, ", `${num(counts.rejected)} rejected. `, counts.approved < fewest ? `Teaching answers needs at least ${fewest} approved.` : ""]
      : "None yet. They are what the Questions and answers way of training learns from. Nothing is trained on until you approve it.");
  }).catch((e) => set(line, e.message));
  return el("section", { class: "panel" }, el("h2", {}, "Questions and answers"), line,
    el("div", { class: "row" }, el("button", { type: "button", onclick: open }, icon("chat", 16), "Open them")));
}

export function qaDialog(c, after = () => {}) {
  const m = modal(`Questions and answers of ${c.name}`, { wide: true, onClose: after });
  let status = "pending", from = 0, writers = null, chosen = "";
  const make = el("div"), list = el("div", { class: "stack" });

  const folder = pathField("Model folder", { value: c.baseModel && !/\.gguf$/i.test(c.baseModel) ? c.baseModel : "", want: "model", pick: "folder", placeholder: "a chat model's folder" });
  const passages = el("input", { type: "number", value: 40, min: 1, max: 500 });
  const per = el("input", { type: "number", value: 3, min: 1, max: 6 });

  const prompts = el("textarea", { rows:5, placeholder:"One question per line. Use at least eight distinct questions." });
  function makeBox() {
    const who = el("select", { "aria-label": "Who writes them" }, writers.map((w) => el("option", { value: `${w.server} ${w.model}`, selected: chosen === `${w.server} ${w.model}` }, w.label)), el("option", { value: "folder", selected: chosen === "folder" }, "A model folder on this PC"));
    chosen = who.value;
    folder.node.hidden = chosen !== "folder";
    who.onchange = () => { chosen = who.value; folder.node.hidden = chosen !== "folder"; };
    set(make, el("div", { class: "panel flat stack" }, el("h3", {}, "Have them written from your documents"),
      el("p", { class: "soft small" }, "A chat model on this PC reads passages of your documents and writes questions about them. If your corpus already holds questions and answers, those are taken instead. Documents kept back for testing are never read."),
      el("div", { class: "grid" }, el("label", { class: "field" }, "Who writes them", who), el("label", { class: "field" }, "Passages to read", passages), el("label", { class: "field" }, "Questions from each", per)),
      folder.node,
      el("details", {}, el("summary", {}, "Knowledge distillation from a local teacher"),
        el("p", {class:"soft small"}, "Choose a teacher above. Its replies wait for approval. Then select a smaller student on Train and use Questions and answers. Keep benchmark prompts separate."),
        prompts, act("Collect teacher answers", async () => {
          if (!prompts.value.trim()) throw Error("Enter teacher prompts first.");
          const teacher = chosen === "folder" ? { writer:folder.value } : { server:chosen.split(" ")[0], model:chosen.slice(chosen.indexOf(" ")+1) };
          const r = await post(`/api/corpora/${c.id}/qa`, {action:"make", ...teacher, prompts:prompts.value});
          m.close(); location.hash = "#/runs/" + r.run.id;
        })),
      el("div", { class: "row" }, act([icon("spark", 15), "Write them"], async () => {
        const body = chosen === "folder" ? { writer: folder.value } : { server: chosen.split(" ")[0], model: chosen.slice(chosen.indexOf(" ") + 1) };
        const r = await post(`/api/corpora/${c.id}/qa`, { action: "make", passages: passages.value, per: per.value, ...body });
        m.close(); location.hash = `#/runs/${r.run.id}`;
      }, { class: "primary" }), el("button", { type: "button", class: "ghost", onclick: own }, "Write one yourself"))));
  }

  function own() {
    const q = el("textarea", { rows: 2, placeholder: "The question" }), a = el("textarea", { rows: 4, placeholder: "The answer" });
    set(make, el("div", { class: "panel flat stack" }, el("h3", {}, "Your own question and answer"), el("label", { class: "field" }, "Question", q), el("label", { class: "field" }, "Answer", a),
      el("div", { class: "row" }, act("Add it", async () => { await post(`/api/corpora/${c.id}/qa`, { action: "add", question: q.value, answer: a.value }); toast("Added"); q.value = ""; a.value = ""; await draw(); }, { class: "primary" }),
        el("button", { type: "button", class: "ghost", onclick: makeBox }, "Done"))));
  }

  const change = async (body) => { await post(`/api/corpora/${c.id}/qa`, body); await draw(); };

  function card(p) {
    const box = el("div", { class: "panel flat stack tight" });
    const view = () => set(box,
      p.messages ? p.messages.map((t) => el("p", {}, el("b", {}, `${t.role}: `), t.content)) : [el("p", {}, el("b", {}, p.question)), el("p", { style: "white-space:pre-wrap" }, p.answer)],
      el("p", { class: "soft small" }, p.teacher ? "Teacher · " + p.teacher : p.by === "model" ? "Written by a model" : p.by === "corpus" ? "Already in your corpus" : "Written by you", p.licensed ? ", from a licence-needed folder" : ""),
      p.passage ? el("details", {}, el("summary", {}, "The passage it was written from"), el("pre", { class: "log", style: "white-space:pre-wrap" }, p.passage)) : null,
      el("div", { class: "row" },
        p.status === "approved" ? null : act([icon("check", 14), "Approve"], () => change({ pair: p.id, status: "approved" }), { class: "primary" }),
        p.status === "rejected" ? null : act("Reject", () => change({ pair: p.id, status: "rejected" })),
        p.messages ? null : el("button", { type: "button", class: "ghost", onclick: edit }, "Change the words")));
    const edit = () => {
      const q = el("textarea", { rows: 2 }, p.question), a = el("textarea", { rows: 5 }, p.answer);
      set(box, el("label", { class: "field" }, "Question", q), el("label", { class: "field" }, "Answer", a),
        el("div", { class: "row" }, act("Save and approve", () => change({ pair: p.id, question: q.value, answer: a.value, status: "approved" }), { class: "primary" }), el("button", { type: "button", class: "ghost", onclick: view }, "Cancel")));
    };
    view();
    return box;
  }

  async function draw() {
    const d = await api(`/api/corpora/${c.id}/qa?status=${status}&from=${from}${writers ? "" : "&writers=1"}`);
    if (!d.pairs.length && from) { from = Math.max(0, from - 20); return draw(); }
    if (!writers) { writers = d.writers; makeBox(); }
    set(list,
      segmented(WORDS.map(([k, w]) => [k, `${w} (${num(d.counts[k])})`]), status, (v) => { status = v; from = 0; draw().catch(fail); }, "Which pairs"),
      d.pairs.length ? d.pairs.map(card) : el("p", { class: "soft" }, status === "pending" ? "Nothing is waiting for you." : "None."),
      el("div", { class: "row" },
        status === "pending" && d.pairs.length ? act(`Approve these ${d.pairs.length}`, async () => { for (const p of d.pairs) await post(`/api/corpora/${c.id}/qa`, { pair: p.id, status: "approved" }); await draw(); }) : null,
        el("span", { class: "grow" }),
        from ? el("button", { type: "button", onclick: () => { from -= 20; draw().catch(fail); } }, "Previous") : null,
        d.more ? el("button", { type: "button", onclick: () => { from += 20; draw().catch(fail); } }, "Next") : null));
  }

  m.show(make, list);
  draw().catch(fail);
}
