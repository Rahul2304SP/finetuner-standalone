// The one page: a side bar, and a view chosen by the address (#/train, #/corpora/<id>, #/runs/<id> ...).
// Each view is its own file and gets { root, arg, every, alive }. "every" is a timer that ends when you leave the view.
import { $, el, set, api, fail, icon, segmented, mode, setMode, modelList } from "/ui.js";
import { openHelp } from "/help.js";
import home from "/view-home.js";
import train from "/view-train.js";
import corpora from "/view-corpora.js";
import runs from "/view-runs.js";
import library from "/view-library.js";
import rent from "/view-rent.js";
import pc from "/view-pc.js";
import insights from "/view-insights.js";

const VIEWS = {
  home: ["Home", "home", home], train: ["Train", "play", train], corpora: ["Corpora", "layers", corpora], runs: ["Runs", "chart", runs],
  library: ["Library", "box", library], rent: ["Rented GPU", "cloud", rent], pc: ["This PC", "chip", pc],
};
// reached from a corpus, not from the side bar
const INNER = { insights: ["What is in the corpus", "layers", insights, "corpora"] };
const root = $("#main"), side = $("#side");
let leave = [], turn = 0;

function sidebar() {
  const links = Object.entries(VIEWS).map(([key, [label, sign]]) => el("a", { href: `#/${key}`, "data-view": key }, icon(sign, 19), label, key === "runs" ? el("span", { class: "count", id: "running", hidden: true }) : null));
  set(side,
    el("div", { class: "brand" }, el("img", { src: "/finetuner-icon.svg", alt: "" }), "Finetuner"),
    el("nav", { "aria-label": "Pages" }, links),
    el("div", { class: "foot" },
      el("button", { type: "button", onclick: openHelp }, icon("chat", 17), "Help"),
      el("div", { class: "gpu", id: "gpu" }, el("span", { class: "soft" }, "Looking for the graphics card…")),
      el("div", { class: "modes" }, segmented([["beginner", "Beginner"], ["expert", "Expert"]], mode(), setMode, "How much to show"),
        el("span", { class: "faint small", id: "modeHelp" }))));
}

async function status() {
  try {
    const d = await api("/api/runs");
    const card = d.gpu.card;
    const used = card ? Math.round((100 * card.usedMiB) / card.totalMiB) : 0;
    set($("#gpu"), card
      ? [el("div", { class: "row between" }, el("b", {}, card.name.replace(/NVIDIA GeForce /, "")), el("span", { class: "soft" }, `${(card.freeMiB / 1024).toFixed(0)} GB free`)),
        el("div", { class: "meter", title: `${used}% of the card's memory is in use` }, el("i", { style: `width:${used}%` }))]
      : el("span", { class: "soft" }, "No NVIDIA card seen on this PC"));
    const going = d.runs.filter((r) => ["running", "queued", "stopping"].includes(r.status)).length + d.others.filter((r) => ["training", "preparing", "installing", "queued"].includes(r.status)).length;
    const badge = $("#running");
    badge.hidden = !going;
    badge.textContent = going;
  } catch (e) { set($("#gpu"), el("span", { class: "bad" }, e.message)); }
}

async function route() {
  const [, key = "home", ...rest] = location.hash.split("/");
  const view = VIEWS[key] || INNER[key] || VIEWS.home;
  const tab = VIEWS[key] ? key : INNER[key]?.[3] || "home";
  const mine = ++turn;
  for (const stop of leave) stop();
  leave = [];
  for (const d of document.querySelectorAll("dialog")) d.close();
  for (const a of side.querySelectorAll("nav a")) a.toggleAttribute("aria-current", false), a.dataset.view === tab && a.setAttribute("aria-current", "page");
  $("#modeHelp").textContent = mode() === "expert" ? "Every setting, command and log." : "One step at a time, safe choices.";
  document.title = `${view[0]} · Finetuner`;
  const page = el("div", { class: "page enter" });
  set(root, page);
  window.scrollTo(0, 0);
  const every = (fn, ms) => {
    let busy = false;
    const go = async () => {
      if (busy || document.hidden || mine !== turn) return;
      busy = true;
      try { await fn(); } catch (e) { fail(e); } finally { busy = false; }
    };
    const timer = setInterval(go, ms);
    leave.push(() => clearInterval(timer));
    return go();
  };
  try { await view[2]({ root: page, arg: rest.map(decodeURIComponent).join("/"), every, alive: () => mine === turn }); }
  catch (e) { if (mine === turn) page.append(el("div", { class: "note bad" }, e.message)); }
}

sidebar();
addEventListener("hashchange", route);
addEventListener("ft:mode", () => { sidebar(); status(); route(); });
status();
modelList().catch(() => {}); // look through the model folders now, so the pages that need the list have it
setInterval(() => { if (!document.hidden) status(); }, 5000);
route();
