// Runs: every job, its loss chart, its steps and its result. Expert adds the log, commands and comparing runs.
import { dashboard } from "/dashboard.js";
import { checkpointPanel, evaluationPanel } from "/evaluation.js";
import { el, sv, set, api, post, toast, fail, act, ask, icon, num, short, when, duration, expert } from "/ui.js";

const NAMES = { queued: "Waiting", running: "Running", stopping: "Stopping", done: "Done", failed: "Failed", stopped: "Stopped", preparing: "Preparing", training: "Training", installing: "Installing", cancelled: "Cancelled", planned: "Planned", writing: "Running", quiet: "Quiet" };
const COLOURS = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"];

const ticks = (lo, hi, n) => {
  const span = hi - lo || 1, step = [1, 2, 5, 10].map((m) => m * 10 ** Math.floor(Math.log10(span / n))).find((m) => span / m <= n) || span / n;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step / 1e6; v += step) out.push(Math.round(v * 1e6) / 1e6);
  return out;
};
// series: [{ name, color, data: [{step, loss}], dots }]
export function chart(series) {
  series = series.filter((x) => x.data.length).map((x) => ({ ...x, data: [...new Map(x.data.map((p) => [p.step, p])).values()].sort((a, b) => a.step - b.step) }));
  if (!series.length) return el("p", { class: "soft" }, "No loss figures yet. They appear when training starts.");
  const W = 900, H = 300, L = 46, R = 14, T = 10, B = 26;
  const xs = series.flatMap((x) => x.data.map((p) => p.step)), ys = series.flatMap((x) => x.data.map((p) => p.loss));
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = (y1 - y0) * 0.08 || 0.1; y0 = Math.max(0, y0 - pad); y1 += pad;
  const X = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": series.map((x) => `${x.name}, last ${x.data.at(-1).loss.toFixed(3)}`).join("; ") });
  for (const v of ticks(y0, y1, 5)) svg.append(sv("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1 }), sv("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, String(v)));
  for (const v of ticks(x0, x1, 8)) if (Number.isInteger(v)) svg.append(sv("text", { x: X(v), y: H - 8, "text-anchor": "middle" }, num(v)));
  for (const x of series) {
    svg.append(sv("path", { d: x.data.map((p, i) => `${i ? "L" : "M"}${X(p.step).toFixed(1)} ${Y(p.loss).toFixed(1)}`).join(""), fill: "none", stroke: x.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (x.dots || x.data.length === 1) for (const p of x.data) svg.append(sv("circle", { cx: X(p.step), cy: Y(p.loss), r: 4, fill: x.color, stroke: "var(--panel)", "stroke-width": 2 }));
  }
  const cross = sv("line", { y1: T, y2: H - B, stroke: "var(--soft)", "stroke-width": 1, visibility: "hidden" });
  svg.append(cross);
  const tip = el("div", { class: "tip", hidden: true });
  svg.addEventListener("pointermove", (e) => {
    const r = svg.getBoundingClientRect(), at = x0 + (((e.clientX - r.left) / r.width) * W - L) / (W - L - R) * (x1 - x0);
    const near = series.map((x) => ({ x, p: x.data.reduce((a, b) => (Math.abs(b.step - at) < Math.abs(a.step - at) ? b : a)) }));
    const step = near[0].p.step;
    cross.setAttribute("x1", X(step)); cross.setAttribute("x2", X(step)); cross.setAttribute("visibility", "visible");
    set(tip, el("div", { class: "soft" }, `Update ${num(step)}`), near.map((n) => el("div", {}, `${n.x.name}: ${n.p.loss.toFixed(4)}${n.p.step !== step ? ` (at ${num(n.p.step)})` : ""}`)));
    tip.hidden = false;
    const left = (X(step) / W) * r.width;
    tip.style.left = `${left > r.width - 240 ? Math.max(0, left - tip.offsetWidth - 10) : left + 10}px`;
    tip.style.top = "8px";
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
  const table = () => el("details", {}, el("summary", {}, "The figures as a table"), el("div", { class: "scroll", style: "max-height:240px" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", { class: "num" }, "Update"), series.map((x) => el("th", { class: "num" }, x.name)))),
    el("tbody", {}, [...new Set(series.flatMap((x) => x.data.map((p) => p.step)))].sort((a, b) => b - a).slice(0, 200).map((step) => el("tr", {}, el("td", { class: "num" }, num(step)), series.map((x) => el("td", { class: "num" }, x.data.find((p) => p.step === step)?.loss.toFixed(4) ?? ""))))))));
  return el("div", { class: "stack tight" },
    el("div", { class: "legend" }, series.map((x) => el("span", {}, el("i", { style: `background:${x.color}` }), x.name))),
    el("div", { class: "chart" }, svg, tip), table());
}
const seriesOf = (points) => [
  { name: "Training loss", color: COLOURS[0], data: points.filter((p) => p.kind === "loss" && p.step != null) },
  { name: "Held-back loss", color: COLOURS[1], data: points.filter((p) => p.kind === "held" && p.step != null), dots: true },
];

// a LoRA taught on a rented machine: where it was put
function mediaBlock(run) {
  const files = run.type === "media-rent" && run.status === "done" && run.steps.find((s) => s.name === "check")?.result?.files;
  if (!files) return null;
  return el("section", { class: "panel stack" }, el("h2", {}, "Your LoRA"), el("p", { class: "mono" }, files.join("\n")),
    el("p", { class: "soft small" }, `Load it with the model it was taught from, in whatever you make pictures or video with. Use words from your captions to call it up${run.info?.trigger ? `, or "${run.info.trigger}" for files that had no caption` : ""}.`));
}

// a search model: how often it finds the right passage first, before and after
function searchBlock(run) {
  const scores = run.type === "search" && run.status === "done" && (run.steps.find((s) => s.name === "train")?.result?.scores || run.steps.find(s => s.remote)?.results?.train?.scores);
  if (!scores) return null;
  const share = (x) => (x ? `${Math.round(100 * x.picked_first)}%` : "none");
  return el("section", { class: "panel stack" }, el("h2", {}, "Finding the right passage"),
    el("div", { class: "tiles" }, [["Your material (held back)", "held"], ["Ordinary text", "ordinary"]].filter(([, k]) => scores.after[k]).map(([name, k]) => el("div", { class: "tile" }, el("div", { class: "soft small" }, name),
      el("div", { class: "figure" }, `${share(scores.before[k])} to ${share(scores.after[k])}`), el("div", { class: "soft small" }, `picked first. Loss ${scores.before[k].loss.toFixed(3)} to ${scores.after[k].loss.toFixed(3)} (lower is better).`)))),
    el("p", { class: "soft small" }, "The taught model is now in your models. Pick it to use it or to teach it further."));
}
function verdictBlock(run, v, reload) {
  if (!v) return null;
  const f = (n) => (n === null || n === undefined ? "–" : n.toFixed(3));
  const tiles = [["Your material (held back)", v.scores.held], ["Ordinary text", v.scores.ordinary]].map(([name, x]) => {
    const known = x.before != null && x.after != null, better = known && x.after <= x.before;
    return el("div", { class: "panel flat grow" }, el("span", { class: "soft small" }, name),
      el("div", { class: "figure" }, known ? `${better ? "Better" : "Worse"} by ${Math.abs(((x.after - x.before) / x.before) * 100).toFixed(1)}%` : "–"),
      el("span", { class: `small ${known ? (better ? "good" : "bad") : "soft"}` }, `${f(x.before)} before, ${f(x.after)} after`));
  });
  return el("section", { class: "panel" }, el("h2", {}, "The result"), el("div", { class: "row top" }, tiles),
    el("p", { class: "soft small" }, `Scores are ${v.scores.unit}. Lower is better.`),
    v.inUse ? el("div", { class: "row" }, el("span", { class: "pill good" }, "This model is in use")) : v.ok
      ? el("div", { class: "row" }, act([icon("check", 16), "Use this one"], async () => { await post(`/api/runs/${run.id}/use`); toast("In use now"); await reload(); }, { class: "primary big" }), el("span", { class: "soft small" }, "It scores no worse than the one in use. It takes over only if you press this."))
      : el("div", { class: "note bad" }, el("p", {}, "Not offered for use:"), v.reasons.map((r) => el("p", {}, r))));
}

export default async function runsView({ root, arg, every, alive }) {
  const list = el("div", { class: "runlist" }), detail = el("div", { class: "stack" });
  const compare = new Set(JSON.parse(sessionStorage.getItem("ft.compare") || "[]"));
  const overview = el("section", {class:"panel stack"});
  root.append(el("div", { class: "head" }, el("div", {}, el("h1", {}, "Runs"), el("p", {}, "Watch training as it happens. This page can stay open, and it updates itself."))), overview, el("div", { class: "split" }, list, detail));

  let listKey = "", shown = "", parts = null, others = [], mine = [];
  async function loadList() {
    const d = await api("/api/runs");
    dashboard(overview,d,loadList);
    others = d.others; mine = d.runs;
    const all = [...d.runs.map((r) => ({ id: r.id, title: r.title, status: r.status, at: r.createdAt })), ...d.others.map((r) => ({ id: r.id, title: r.title, status: r.status, at: r.at, source: r.source }))];
    if (!arg && all.length) { location.replace(`#/runs/${encodeURIComponent((all.find((r) => ["running", "training", "writing"].includes(r.status)) || all[0]).id)}`); return; }
    const key = JSON.stringify(all);
    if (key === listKey) return;
    listKey = key;
    set(list, all.length ? all.map((r) => el("a", { href: `#/runs/${encodeURIComponent(r.id)}`, "aria-current": r.id === arg ? "true" : null }, el("span", { class: `dot ${r.status}` }),
      el("div", { style: "min-width:0" }, el("div", { style: "overflow-wrap:anywhere;font-weight:500" }, r.title), el("div", { class: "soft small" }, `${NAMES[r.status] || r.status}, ${when(r.at)}`), r.source ? el("div", { class: "faint small" }, r.source) : null)))
      : el("div", { class: "empty" }, "No runs yet.", el("a", { class: "btn primary", href: "#/train" }, "Start training")));
  }

  async function compareBlock(host) {
    const choices = mine.filter((r) => (r.type === "finetune" || r.type === "scratch") && r.id !== arg).slice(0, 12);
    if (!choices.length) return;
    const out = el("div");
    const draw = async () => {
      const ids = [arg, ...compare].filter((x, i, a) => a.indexOf(x) === i && mine.some((r) => r.id === x)).slice(0, 4);
      const all = await Promise.all(ids.map(async (id) => ({ name: id === arg ? "This run" : mine.find((r) => r.id === id).title, points: (await api(`/api/runs/${id}/metrics`)).points })));
      set(out, ids.length > 1 ? chart(all.map((a, i) => ({ name: a.name, color: COLOURS[i], data: a.points.filter((p) => p.kind === "loss" && p.step != null) }))) : el("p", { class: "soft small" }, "Tick up to three runs to lay their loss curves over this one."));
    };
    set(host, el("h2", {}, "Compare runs"), el("div", { class: "stack tight" }, choices.map((r) => el("label", { class: "check small" }, el("input", { type: "checkbox", checked: compare.has(r.id), onchange: (e) => { e.target.checked ? compare.add(r.id) : compare.delete(r.id); sessionStorage.setItem("ft.compare", JSON.stringify([...compare].slice(-3))); draw().catch(fail); } }), `${r.title}, ${when(r.createdAt)}`))), out);
    await draw();
  }

  async function loadDetail() {
    if (!arg) return;
    if (arg.startsWith("job:") || arg.startsWith("watch:")) return loadOther();
    const [{ run, verdict }, { points }] = await Promise.all([api(`/api/runs/${arg}`), api(`/api/runs/${arg}/metrics`)]);
    if (!alive()) return;
    if (shown !== arg) {
      shown = arg;
      parts = { head: el("section", { class: "panel" }), chart: el("section", { class: "panel" }), verdict: el("div"), log: el("pre", { class: "log" }), compare: el("section", { class: "panel" }), keys: {} };
      set(detail, parts.head, parts.verdict, parts.chart,
        expert() ? parts.compare : null,
        el("section", { class: "panel" }, el("details", { open: expert() }, el("summary", {}, "What the program is printing"), parts.log, el("p", { class: "soft small" }, `Everything about this run is kept in ${run.folder}`)),
          expert() ? el("details", {}, el("summary", {}, "The exact commands"), el("pre", { class: "log" }, run.steps.filter((s) => s.argv).map((s) => s.argv.join(" ")).join("\n\n"))) : null,
          expert() ? el("details", {}, el("summary", {}, "The settings used"), el("pre", { class: "log" }, JSON.stringify(run.params, null, 2))) : null));
      if (expert() && (run.type === "finetune" || run.type === "scratch")) compareBlock(parts.compare).catch(fail); else parts.compare.hidden = true;
    }
    const p = run.progress || {};
    const headKey = JSON.stringify([run.status, p, run.steps.map((x) => x.status), run.notes.length, run.error]);
    if (parts.keys.head !== headKey) {
      parts.keys.head = headKey;
      const active = ["queued", "running", "stopping"].includes(run.status);
      const validation = points.filter(x=>x.kind==="held").slice(-3);
      const rising = validation.length === 3 && validation[2].loss > validation[1].loss && validation[1].loss > validation[0].loss;
      const saved = run.steps.find((s) => s.name === "save")?.result?.saved;
      set(parts.head,
        el("div", { class: "row between" }, el("h2", {}, run.title), el("span", { class: `pill ${run.status === "done" ? "good" : run.status === "failed" ? "bad" : active ? "blue" : "warn"}` }, NAMES[run.status] || run.status)),
        active ? el("div", { class: "bignums" },
          el("div", {}, el("b", {}, p.percent != null ? `${Math.min(100, p.percent)}%` : "…"), el("span", {}, p.stage || "starting")),
          p.of ? el("div", {}, el("b", {}, short(p.step)), el("span", {}, `of ${num(p.of)} ${run.type === "prepare" ? "pages" : "updates"}`)) : null,
          p.loss != null ? el("div", {}, el("b", {}, Number(p.loss).toFixed(3)), el("span", {}, "loss")) : null,
          p.tokensPerSecond ? el("div",{},el("b",{},num(Math.round(p.tokensPerSecond))),el("span",{},"tokens/s")) : null,
          p.etaSeconds ? el("div", {}, el("b", {}, duration(p.etaSeconds)), el("span", {}, "left")) : null) : null,
        active ? el("div", { class: "meter", style: "height:10px" }, el("i", { style: `width:${Math.max(2, Math.min(100, p.percent || 0))}%` })) : null,
        rising ? el("div",{class:"note warn"},"Validation loss rose twice in a row. Check for overfitting and compare the best checkpoint.") : null,
        run.error ? el("div", { class: "note bad" }, run.error, el("p", {}, run.diagnosis || "")) : null,
        run.info?.remote ? el("div", { class: "note warn" }, `This runs on rented machine ${run.info.remote.instanceId}, which keeps billing until you destroy it${run.status === "done" ? ". The result is back, so you can destroy it now" : ""}. `, el("a", { href: "#/rent" }, "Your machines")) : null,
        saved ? el("div", { class: "note blue" }, `A copy of the model was saved to ${saved}`) : null,
        el("div", { class: "timeline" }, run.steps.map((x) => el("div", {}, el("span", { class: `dot ${x.status === "todo" ? "" : x.status}` }), el("span", { class: x.status === "todo" ? "faint" : "" }, x.label)))),
        run.notes.length ? el("details", {}, el("summary", {}, "Notes"), el("div", { class: "stack tight small" }, run.notes.slice(-20).map((n) => el("div", {}, `${when(n.at)}: ${n.text}`)))) : null,
        el("div", { class: "row" },
          active && run.type !== "media-rent" ? act([icon("stop", 15), "Save and stop"], async () => { const r = await post(`/api/runs/${run.id}/stop`); toast(r.note || "Stopping"); await loadDetail(); }) : null,
          active ? act("Stop now", async () => { if (await ask("Stop at once?", "Work since the last save is lost.", "Stop now", { danger: true })) { await post(`/api/runs/${run.id}/stop`, { now: true }); await loadDetail(); } }, { class: "danger" }) : null,
          ["failed", "stopped"].includes(run.status) ? act([icon("play", 15), "Continue"], async () => { await post(`/api/runs/${run.id}/continue`); await loadDetail(); }, { class: "primary" }) : null));
    }
    const chartKey = `${points.length}`;
    if (run.type === "finetune" || run.type === "scratch" || run.type === "search" || run.type === "media-rent") {
      parts.chart.hidden = false;
      if (parts.keys.chart !== chartKey && !parts.chart.matches(":hover")) { parts.keys.chart = chartKey; set(parts.chart, el("h2", {}, "Loss"), el("p", { class: "soft small" }, "How wrong the model still is. Falling is good."), chart(seriesOf(points))); }
    } else parts.chart.hidden = true;
    const vKey = JSON.stringify([verdict, run.status]);
    if (parts.keys.verdict !== vKey) { parts.keys.verdict = vKey; set(parts.verdict, checkpointPanel(run), evaluationPanel(run), searchBlock(run) || mediaBlock(run) || verdictBlock(run, verdict, async () => { parts.keys.verdict = ""; await loadDetail(); })); }
    const text = run.log.join("\n");
    if (parts.log.textContent !== text) { const atEnd = parts.log.scrollTop + parts.log.clientHeight >= parts.log.scrollHeight - 30; parts.log.textContent = text; if (atEnd) parts.log.scrollTop = parts.log.scrollHeight; }
  }

  // a job of the Finetuner (pictures, video, sound), or a run made outside this program
  async function loadOther() {
    let job = null, d;
    if (arg.startsWith("job:")) {
      job = (await api(`/api/finetune/jobs/${arg.slice(4)}`)).job;
      d = await api(`/api/other?id=${encodeURIComponent(arg)}`);
    } else {
      const found = others.find((o) => o.id === arg);
      if (!found) return;
      d = await api(`/api/other?id=${encodeURIComponent(found.key)}`);
    }
    if (!alive()) return;
    const key = JSON.stringify([arg, d.points.length, d.log.slice(-1), job?.state, job?.progress]);
    if (shown === key) return;
    shown = key;
    const running = job && ["preparing", "queued", "training", "installing"].includes(job.state);
    set(detail,
      el("section", { class: "panel" }, el("div", { class: "row between" }, el("h2", {}, d.title), job ? el("span", { class: `pill ${job.state === "done" ? "good" : job.state === "failed" ? "bad" : "blue"}` }, NAMES[job.state] || job.state) : null),
        job ? [el("p", { class: "soft" }, job.progress?.stage || ""), running ? el("div", { class: "meter", style: "height:10px" }, el("i", { style: `width:${Math.max(2, job.progress?.pct || 0)}%` })) : null,
          job.error ? el("div", { class: "note bad" }, job.error) : null,
          job.state === "done" && job.result ? el("div", { class: "note blue" }, el("p", {}, job.result.howToUse), el("p", { class: "mono" }, (job.result.files || []).join("\n"))) : null,
          running ? el("div", { class: "row" }, act("Cancel this job", async () => { if (await ask("Cancel this job?", "What was saved so far stays in its work folder.", "Cancel the job", { danger: true })) await post(`/api/finetune/jobs/${job.id}/cancel`); }, { class: "danger" })) : null]
          : el("p", { class: "soft" }, `Made outside this program and shown from its log files in ${d.folder}. It cannot be stopped from here.`)),
      el("section", { class: "panel" }, el("h2", {}, "Loss"), chart(seriesOf(d.points))),
      el("section", { class: "panel" }, el("details", { open: expert() }, el("summary", {}, "Latest lines"), el("pre", { class: "log" }, d.log.join("\n")))));
  }

  await every(async () => { await loadList(); await loadDetail(); }, 3000);
}
