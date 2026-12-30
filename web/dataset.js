// Corpus audit and source-level diagnostics.
import { el, api, post, act, modal, num, pathField } from "/ui.js";
function bars(title, buckets) {
  const max = Math.max(1, ...Object.values(buckets));
  return el("div", { class: "panel flat" }, el("h3", {}, title),
    Object.entries(buckets).map(([label, n]) => el("div", { class: "stack tight" },
      el("div", { class: "row between small" }, label, el("b", {}, num(n))),
      el("div", { class: "meter" }, el("i", { style: "width:" + 100 * n / max + "%" })))));
}

export function datasetPanel(c) {
  const endpoint = "/api/corpora/" + c.id + "/quality";
  return el("section", { class: "panel" }, el("h2", {}, "Dataset quality"),
    el("p", { class: "soft" }, "Check document quality and similar passages. Set filters and balance groups in Expert training settings."),
    act("Inspect dataset", async () => {
      const { report: r } = await api(endpoint);
      const d = modal("Dataset quality", { wide: true });
      const encoder = pathField("Local encoder folder for semantic matching (optional)");
      const tokenizer = pathField("Local tokenizer folder for token counts (optional)");
      d.show(el("div", { class: "stack" },
        r ? [el("h3", {}, num(r.documents) + " documents · " + num(r.tokens) + (r.exact ? " tokens" : " estimated tokens")),
          el("div", { class: "tiles" }, bars("Quality scores", r.scores), bars("Documents by token count", r.sizes),
            bars("Tokens by subject or source", r.subjects), bars("Review flags", r.flags)),
          el("details", {}, el("summary", {}, "Review up to 50 flagged documents"),
            r.samples.map(x => el("p", {}, act(x.key, async () => {
              const doc = await api("/api/corpora/" + c.id + "/show?key=" + encodeURIComponent(x.key));
              modal(x.key).show(el("pre", { class: "log" }, doc.text));
            }), " · " + x.score + "/100 · " + x.flags.join(", ") + (x.duplicate ? " · " + Math.round(100*x.similarity) + "% match with " + x.duplicate : "")))),
          el("p", { class: "small soft" }, r.semantic ? "Matched by local embeddings." : "Matched by word pairs. Supply an encoder to compare meaning.")] : null,
        encoder.node, tokenizer.node,
        el("p", { class: "small soft" }, "Runs locally on the CPU. Similarity checks sample the start of each document. Without a tokenizer, each four characters count as one token. Scores are heuristics. No originals are changed."),
        act("Run audit", async () => {
          const { run } = await post(endpoint, { encoder: encoder.value, tokenizer: tokenizer.value });
          d.close(); location.hash = "#/runs/" + run.id;
        }, { class: "primary" })));
    }));
}
