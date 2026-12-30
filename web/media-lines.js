// The picture, video and sound models on the Train page: one line each with the same two buttons as the writing models.
import { el, act, icon, expert } from "/ui.js";
import { RENTABLE_MEDIA, NEEDS_MORE } from "/rentable.js";

const FLUX = "black-forest-labs/FLUX.2-dev";

// models: the Finetuner's list; kind: "image" | "video" | "audio"; flux2: what /api/media/flux2 said.
// Each row: { key, family, name, detail, ready, pull, rent } -- ready/pull are entries of the list, rent a RENTABLE_MEDIA row
export function mediaRows(models, kind, flux2) {
  const rows = new Map();
  const add = (key, family, name) => rows.get(key) || rows.set(key, { key, family, name, gb: 0, ready: null, pull: null, why: "", rent: RENTABLE_MEDIA[family] || null }).get(key);
  for (const m of models.filter((x) => x.kind === kind && x.family !== "unknown")) {
    const own = kind !== "video" && m.status === "ready"; // two picture models of one family are two models; video files of one family train the same one
    const row = add(own ? m.id : m.family, m.family, own ? m.name : m.familyLabel || m.name);
    if (m.status === "ready" && !row.ready) Object.assign(row, { ready: m, gb: m.gb });
    else if (m.status === "on-hetzner" && m.pull && m.recipe && !row.pull) Object.assign(row, { pull: { key: m.pull.key, gb: m.pull.gb, no: m.pullCheck && !m.pullCheck.ok ? m.pullCheck.reason : "" }, gb: row.gb || m.gb });
    else if (!row.why) row.why = m.reason || m.why || "";
  }
  // models that can be rented, also when no copy of them is on this PC
  for (const [family, spec] of Object.entries(RENTABLE_MEDIA)) if (spec.kind === kind && ![...rows.values()].some((r) => r.family === family)) add(family, family, spec.name);
  for (const row of rows.values()) {
    if (row.family !== "flux2" || !flux2) continue;
    row.name = RENTABLE_MEDIA.flux2.name;
    if (!flux2.trainer) row.why = "musubi-tuner with FLUX.2 is not installed here";
    else if (flux2.model) row.ready = { id: "flux2", name: row.name, direct: "flux2" };
    else row.pull = { key: FLUX, gb: RENTABLE_MEDIA.flux2.gb, no: "" };
  }
  return [...rows.values()].sort((a, b) => Number(!!b.ready) - Number(!!a.ready) || Number(!!b.rent) - Number(!!a.rent) || a.name.localeCompare(b.name));
}

// -> [text, tone] for the line under the name
export function mediaStatus(row, coming) {
  if (row.ready) return ["Ready here", "good"];
  if (coming) return [`Coming back ${coming.pct || 0}%`, "busy"];
  if (row.pull) return row.pull.no ? [row.pull.no, "bad"] : [`In your backup, ${row.pull.gb} GB`, ""];
  if (row.rent) return ["Rented GPU only", ""];
  if (NEEDS_MORE[row.family]) return [`Captions are not enough: it ${NEEDS_MORE[row.family]}`, "off"];
  return ["No trainer for this one is set up", "off"];
}

// on: the key of the chosen line, at: "pc" | "rent"
export function mediaList({ models, kind, flux2, on, at, arriving, choose, bringBack }) {
  const rows = mediaRows(models, kind, flux2);
  const shown = rows.filter((r) => r.ready || r.pull || r.rent || expert());
  const hidden = rows.length - shown.length;
  return el("div", { class: "stack tight" }, el("div", { class: "models" }, shown.map((row) => {
    const coming = row.pull && arriving(row.pull.key);
    const [text, tone] = mediaStatus(row, coming), picked = on === row.key;
    const button = (place, label, run, off) => {
      const b = act(label, async () => run(), { "aria-pressed": String(picked && at === place), disabled: off });
      b.setAttribute("aria-label", `${label}: ${row.name}`);
      return b;
    };
    const here = () => (row.ready
      ? choose({ id: row.ready.id, name: row.name, kind, family: row.family, format: row.ready.format, note: row.ready.note || "", task: row.ready.task, direct: row.ready.direct }, "pc", row.key)
      : bringBack(row.pull.key, row.name, row.pull.gb));
    return el("div", { class: `mrow${picked ? " picked" : ""}` },
      el("div", { class: "mname" }, el("b", { title: row.ready?.path || "" }, row.name), el("span", { class: `mstate ${tone}` }, text)),
      el("span", { class: "msize" }, row.gb ? `${Math.round(row.gb)} GB` : ""),
      button("pc", "This PC", here, !row.ready && (!row.pull || !!row.pull.no || !!coming)),
      // said on the button that is off, so that it is not a puzzle
      Object.assign(button("rent", "Rented GPU", () => choose({ id: `rent:${row.family}`, name: row.rent.name, kind, family: row.family, direct: "rent" }, "rent", row.key), !row.rent), { title: row.rent ? "" : "Renting is not set up for this one" }),
      el("span", { class: "mmore" }));
  })), hidden ? el("p", { class: "soft small" }, `${hidden} more cannot be taught from a folder of files and captions. Expert shows them and why.`) : null);
}
