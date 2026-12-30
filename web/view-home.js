// Home: start something, see your corpora, and what is happening now.
import { el, sv, set, api, icon, num, when, duration, expert } from "/ui.js";
import { load, book, corpusDialog } from "/corpus.js";

// soft light behind the headline
const aurora = () => sv("svg", { class: "aurora", viewBox: "0 0 800 320", preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true" },
  sv("defs", {}, ...[["a1", "#0a84ff"], ["a2", "#bf5af2"], ["a3", "#19b6a3"]].map(([id, c]) => sv("radialGradient", { id }, sv("stop", { offset: 0, "stop-color": c, "stop-opacity": 0.75 }), sv("stop", { offset: 1, "stop-color": c, "stop-opacity": 0 })))),
  sv("ellipse", { cx: 640, cy: 40, rx: 300, ry: 220, fill: "url(#a1)" }), sv("ellipse", { cx: 760, cy: 300, rx: 260, ry: 190, fill: "url(#a2)", opacity: 0.8 }), sv("ellipse", { cx: 430, cy: 340, rx: 260, ry: 150, fill: "url(#a3)", opacity: 0.55 }),
  ...Array.from({ length: 6 }, (_, i) => sv("ellipse", { cx: 640, cy: 150, rx: 60 + i * 42, ry: 24 + i * 17, fill: "none", stroke: "#fff", "stroke-opacity": 0.2 - i * 0.028, transform: `rotate(${-24 + i * 7} 640 150)` })));

export default async function homeView({ root, every }) {
  const now = el("div", { class: "stack" }), shelf = el("div", { class: "covers" });
  root.append(
    el("section", { class: "hero" }, aurora(), el("h1", {}, "Teach your models your own material."), el("p", {}, "Put documents in a corpus, pick a model, press start. It all runs on this PC."),
      el("div", { class: "row" }, el("a", { class: "btn primary big", href: "#/train" }, icon("play", 17), "Start training"), el("a", { class: "btn big", href: "#/corpora" }, icon("layers", 17), "Look at your corpora"))),
    now,
    el("section", { class: "stack" }, el("h2", {}, "Your corpora"), shelf));
  if (!expert()) root.append(el("section", { class: "stack" }, el("h2", {}, "How it works"), el("div", { class: "how" }, [["clip", "1. Make a corpus", "Attach your documents, or point at a folder. Damaged ones are set aside for you."], ["play", "2. Train", "Choose the model and the corpus. The program explains each step."], ["check", "3. Use it if it is better", "The result is scored against the old one. You decide whether it takes over."]].map(([sign, title, text]) =>
      el("div", {}, el("div", { class: "glyph", style: "--hue:#0a84ff;--hue-2:#0a3f8f" }, icon(sign, 22)), el("h3", {}, title), el("p", { class: "soft small" }, text))))));

  root.append(el("footer", {class:"small soft"}, "Finetuner Standalone · Created by Rahul Parmeshwar · ",
    el("a", {href:"https://github.com/Rahul2304SP/finetuner-standalone", target:"_blank", rel:"noopener noreferrer"}, "Source and contributions")));
  let drawn = "", drawnNow = "";
  await every(async () => {
    const [data, runs] = await Promise.all([load(), api("/api/runs")]);
    const key = JSON.stringify(data.corpora);
    if (key !== drawn) {
      drawn = key;
      set(shelf, data.corpora.map((c) => book(c, { onpick: () => { location.hash = `#/corpora/${c.id}`; } })),
        el("button", { type: "button", class: "tile add", onclick: () => corpusDialog(data, null, { onDone: (c) => { location.hash = `#/corpora/${c.id}`; } }) }, icon("plus", 30), el("b", {}, "New corpus")));
    }
    const going = runs.runs.filter((r) => ["running", "queued", "stopping"].includes(r.status));
    const latest = going.length ? going : runs.runs.filter((r) => r.type === "finetune" || r.type === "scratch").slice(0, 1);
    const nowKey = JSON.stringify(latest.map((r) => [r.id, r.status, r.progress]));
    if (nowKey === drawnNow) return;
    drawnNow = nowKey;
    set(now, latest.length ? el("section", { class: "panel" }, el("h2", {}, going.length ? "Happening now" : "The last training"),
      latest.map((r) => el("a", { href: `#/runs/${r.id}`, class: "stack tight", style: "color:inherit;text-decoration:none" },
        el("div", { class: "row between" }, el("span", { class: "row" }, el("span", { class: `dot ${r.status}` }), el("b", {}, r.title)),
          el("span", { class: "soft small" }, going.length ? [r.progress?.stage || r.status, r.progress?.of ? ` ${num(r.progress.step)} of ${num(r.progress.of)}` : "", r.progress?.etaSeconds ? `, about ${duration(r.progress.etaSeconds)} left` : ""] : `${r.status}, ${when(r.createdAt)}`)),
        going.length ? el("div", { class: "meter" }, el("i", { style: `width:${Math.min(100, r.progress?.percent || 2)}%` })) : null))) : null);
  }, 5000);
}
