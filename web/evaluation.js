// Run reports and conversational tests.
import { el, set, api, post, act, modal, bytes, toast } from "/ui.js";
const link = id => el("a", { href: "#/runs/" + id }, id);
function compare(run) {
  const m = modal("Compare answers");
  const prompt = el("textarea", { rows: 4, placeholder: "One user turn per line" });
  const required = el("input", { placeholder: "Expected facts, separated by commas" });
  const forbidden = el("input", { placeholder: "Known false claims, separated by commas" });
  const save = el("input", { type:"checkbox" });
  const start = async all => {
    if (!all && !prompt.value.trim()) throw Error("Enter a question.");
    const result = await post("/api/runs/" + run.id + "/compare", all ? {} :
      {prompt:prompt.value, required:required.value, forbidden:forbidden.value, save:save.checked});
    m.close();
    location.hash = "#/runs/" + result.run.id;
  };
  m.show(el("div", { class:"stack" },
    el("p", {}, "Both models run locally, one at a time. The last reply is checked for exact phrases. Review the replies for meaning and other factual errors."),
    ...[["Conversation",prompt],["Required phrases",required],["Forbidden phrases",forbidden]].map(([label,input]) => el("label",{class:"field"},label,input)),
    el("label",{class:"check"},save,"Keep this test in the corpus benchmark"),
    el("div", {class:"row"}, act("Compare",()=>start(false),{class:"primary"}), act("Run saved benchmark",()=>start(true)))));
}

export function checkpointPanel(run) {
  if (!["done","failed","stopped"].includes(run.status) || !["finetune","scratch"].includes(run.type)) return null;
  const route = "/api/runs/" + run.id + "/checkpoints";
  return el("div",{class:"row"},act("Checkpoints and exports", async () => {
    const {items,to} = await api(route);
    modal("Checkpoints and exports").show(el("div",{class:"stack"},
      el("p",{},items.length ? "Save a separate copy in " + to : "No local checkpoints or exports found."),
      run.status !== "done" ? el("p",{class:"note warn"},"Files from an interrupted run may be incomplete.") : null,
      items.map(({name,bytes:size}) => el("div",{class:"row between"},
        el("b",{},name), bytes(size), act("Save a copy",async () => {
          const {saved} = await post(route,{name});
          toast("Saved in " + saved);
        })))));
  }));
}

export function evaluationPanel(run) {
  if (run.status !== "done" || !["finetune","scratch","compare"].includes(run.type)) return null;
  const panel = el("section", { class:"panel stack" }, el("h2", {}, "Evaluation report"));
  api("/api/runs/" + run.id + "/report").then(({report:r}) => {
    if (!r) return;
    if (r.rows) {
      const t = r.totals;
      panel.append(el("p", {}, "Training run ", link(run.info.source)),
        el("b", {}, `${t.scored} scored · ${t.before} passed before · ${t.after} after · ${t.regressions} regressions`),
        ...r.rows.map(row => el("div", { class:"grid" }, ["before","after"].map(k => {
          const a = row[k];
          return el("div", {class:"panel flat"}, el("h3", {}, k === "before" ? "Before" : "After"),
            a.history.map(m => el("p", {}, el("b", {}, m.role + " "), m.content)),
            a.passed === null ? null : el("div",{class:a.passed ? "note good":"note warn"}, a.passed ? "Passed" :
              [...a.missing.map(x => "Missing " + x), ...a.errors.map(x => "Flagged " + x)].join(" · ")));
        }))));
    } else {
      panel.append(...r.advice.map(s => el("p", {}, s)),
        el("details", {}, el("summary", {}, "Model lineage and dataset fingerprints"),
          r.lineage.map(x => el("p", {style:"overflow-wrap:anywhere"}, link(x.id), " · " + x.technique + " · " + (x.base || "from scratch"),
            el("br"), x.digest || "Snapshot unavailable", x.digest ? ` · ${x.documents} documents · ${x.pairs} pairs` : ""))));
      if (r.selection) panel.append(el("p", {}, `Recommended checkpoint · update ${r.selection.best.step}, validation loss ${r.selection.best.loss.toFixed(4)}. Saved under model/best. The final model is scored separately.${r.selection.stopped ? " Training stopped early." : ""}`));
      if (r.trials) panel.append(el("details", {}, el("summary", {}, "Automatic tuning results"), el("pre", { class:"log" }, JSON.stringify(r.trials,null,2))));
      if (run.info.family === "dense") panel.append(el("div",{class:"row"},act("Compare answers",()=>compare(run))));
    }
    panel.append(el("a",{href:"data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(r,null,2)), download:run.id+".json"},"Download report"));
  }).catch(e=>set(panel,e.message));
  return panel;
}
