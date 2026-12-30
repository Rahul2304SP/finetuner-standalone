// Renting from inside the Train steps. The price is shown and typed back before anything is rented; training starts by
// itself once the machine is up. Billing runs until the owner presses Destroy, and the page keeps saying so.
import { el, set, api, post, toast, act, modal, icon, num } from "/ui.js";

const money = (n) => (n === null || n === undefined ? "?" : `$${Number(n).toFixed(2)}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// what a rented card needs for this model. gb: the size of its 16-bit weights
export function rentNeeds({ gb = 0, moe = false, fullGB = 0 } = {}) {
  if (fullGB) { // training every weight: the whole of it, with its gradients, on one card. 0 when no card holds it
    return { card: [24, 32, 48, 80, 96, 141, 180].find((c) => c * 1.07 >= fullGB) || 0, bits: "16", disk: Math.max(150, Math.ceil(gb * 7 + 60)) };
  }
  const disk = Math.max(120, Math.ceil(gb * 1.2 + 60));
  if (moe) return { card: 48, bits: "16", disk };
  const card = [24, 32, 48, 80, 96].find((c) => c >= Math.ceil(gb + 14));
  return { card: card || 48, bits: card ? "16" : "4", disk };
}

// a machine rented from here that is not training yet: kept outside the page so that moving around does not lose it
let pending = null;
const watchers = new Set();
const say = (text, bad = false) => { if (pending) { pending.text = text; pending.bad = bad; } for (const w of watchers) w(); };

async function waitThenTrain(id, start) {
  pending = { id, text: `Machine ${id} is rented and starting. Billing has begun.`, bad: false };
  say(pending.text);
  for (let n = 0; n < 120; n++) {
    await sleep(10_000);
    try {
      const m = (await api("/api/vast/machines")).machines.find((x) => String(x.id) === String(id));
      if (!m || m.status !== "running" || !m.ssh) { say(`Machine ${id} is ${m?.status || "starting"}. Billing has begun.`); continue; }
      say(`Machine ${id} is up. Sending your files.`);
      await sleep(20_000); // its sign-in service needs a moment after "running"
      const run = await start(id);
      pending = null;
      say("");
      location.hash = `#/runs/${run.id}`;
      return;
    } catch (e) {
      if (!/not ready/i.test(e.message)) { say(`Machine ${id} is rented, but training did not start: ${e.message}. It keeps billing until you destroy it on the Rented GPU page.`, true); toast(e.message, true); return; }
    }
  }
  say(`Machine ${id} did not come up in 20 minutes. It keeps billing until you destroy it on the Rented GPU page.`, true);
}

// need: rentNeeds(). repo: the model's name on Hugging Face ("" for a model built from nothing, null to hide the field).
// start(instanceId, { repo, sendLicenceNeeded }) -> the run
export function rentPanel({ need, repo, start, check = () => {}, estimateHours = () => null }) {
  const box = el("div", { class: "stack" });
  const status = el("div"), offers = el("div", { class: "tiles" }), keyLine = el("div"), machines = el("div", { class: "row" });
  const repoInput = repo === null ? null : el("input", { type: "text", value: repo || "", placeholder: "for example Qwen/Qwen4-35B-A3B" });
  const max = el("input", { type: "number", value: (need.card > 48 ? 4 : 2.5) * (need.cards || 1), min: 0.1, step: 0.1 });
  const licence = el("input", { type: "checkbox" });
  const options = () => {
    check(); // anything still missing is asked for before a machine is paid for
    const name = repoInput ? repoInput.value.trim() : "";
    if (repoInput && !/^[\w.-]+\/[\w.-]+$/.test(name)) throw new Error("give the model's Hugging Face name (maker/name): the rented machine downloads it from there");
    return { repo: name, sendLicenceNeeded: licence.checked };
  };
  const show = () => {
    if (!box.isConnected) return watchers.delete(show);
    set(status, pending ? el("p", { class: `note ${pending.bad ? "bad" : "blue"}`, role: "status" }, pending.text, " ", el("a", { href: "#/rent" }, "Your machines")) : null);
  };

  async function key() {
    const info = await api("/api/vast");
    const input = el("input", { type: "password", autocomplete: "off", placeholder: "Paste a Vast API key" });
    const change = el("div", { class: "row", hidden: info.hasKey }, el("div", { class: "grow" }, input), act("Save the key", async () => { await post("/api/vast/key", { key: input.value }); toast("Saved"); await key(); }, { class: "primary" }));
    set(keyLine, el("div", { class: "row" },
      el("span", { class: `pill ${info.hasKey ? "good" : "warn"}` }, info.keySource === "vastai" ? "Using the Vast key already on this PC" : info.hasKey ? "Using the key you saved here" : "No Vast key yet"),
      info.hasKey ? el("button", { type: "button", class: "ghost", onclick: () => { change.hidden = !change.hidden; } }, "Use a different key") : null), change);
    if (info.hasKey) await rented();
  }
  // a machine already rented is offered first, so that nobody pays for two
  async function rented() {
    const d = await api("/api/vast/machines").catch(() => null);
    const live = (d?.machines || []).filter((m) => !m.destroyedAt && !m.notMine && m.status !== "gone");
    set(machines, live.map((m) => act(`Train on machine ${m.id} you already rent (${m.offer?.gpu || ""})`, async () => { const run = await start(m.id, options()); location.hash = `#/runs/${run.id}`; })));
  }
  async function confirm(o) {
    const chosen = options(); // before anything is billed
    const { quote } = await post("/api/vast/quote", { offerId: o.id });
    const typed = el("input", { type: "text", inputmode: "decimal", placeholder: String(quote.perHour) });
    const d = modal(`Rent ${o.cards > 1 ? `${o.cards} × ` : ""}${o.gpu} at $${quote.perHour} per hour?`);
    const hours = estimateHours();
    d.show(hours ? el("p", {}, `At your reference speed, training alone would cost about ${money(hours * quote.perHour)}. Rental hardware, setup, transfers and idle time change the total.`) : null, el("p", {}, `That is $${quote.perDay} a day. Your Vast credit is ${money(quote.balance)}.`), el("p", { class: "soft small" }, quote.note, " Training starts by itself when the machine is up; keep this window open until then."),
      el("label", { class: "field" }, `To say yes, type the price per hour: ${quote.perHour}`, typed),
      el("div", { class: "row end" }, el("button", { type: "button", onclick: d.close }, "No"), act("Rent and start training", async () => {
        const r = await post("/api/vast/rent", { ticket: quote.ticket, typedPrice: typed.value });
        d.close();
        if (r.keyNote) toast(r.keyNote, true);
        void waitThenTrain(r.instanceId, (id) => start(id, chosen));
      }, { class: "primary" })));
  }
  async function search() {
    if (pending && !pending.bad) throw new Error("a machine you just rented is still starting");
    // left out: mining cards, which are very slow at training, and machines in China, which cannot reach Hugging Face
    const found = (await post("/api/vast/search", { gpuRamGB: need.card, gpus: need.cards || 1, ramGB: need.ram || 64, diskGB: need.disk, maxPerHour: max.value, downMbit: 500 })).offers
      .filter((o) => !/^CMP\b/i.test(o.gpu) && !/\bCN\b/.test(o.where));
    set(offers, found.length ? found.slice(0, 6).map((o) => el("button", { type: "button", class: "tile", onclick: () => confirm(o).catch((e) => toast(e.message, true)) },
      el("div", { class: "figure" }, `$${o.perHour}`), el("div", { class: "name" }, `${o.cards > 1 ? `${o.cards} × ` : ""}${o.gpu}, ${o.cardGB} GB${o.cards > 1 ? " each" : ""}`),
      el("div", { class: "soft small" }, `per hour, ${o.where || "location not given"}, ${o.downMbit} Mbit/s, reliability ${o.reliability}`)))
      : el("p", { class: "soft" }, "No machine at that price right now. Raise the limit and look again."));
  }

  set(box, keyLine,
    repoInput ? el("label", { class: "field", style: "max-width:520px" }, "The model on Hugging Face", repoInput, el("span", { class: "help" }, "The rented machine downloads it from there, which is far quicker than sending it from your PC.")) : null,
    el("div", { class: "row" }, el("span", {}, `Needs ${need.cards > 1 ? `a machine with ${need.cards} cards of at least ${need.card} GB each` : `a card with at least ${need.card} GB`} and ${num(need.disk)} GB of disk.`), el("label", { class: "row", style: "flex-wrap:nowrap" }, "Most per hour ($)", el("span", { style: "width:100px" }, max)),
      act([icon("search", 15), "Show prices"], search, { class: "primary" })),
    machines, offers, status,
    el("label", { class: "check small" }, licence, "Also send documents from licence-needed folders (normally never sent)"),
    el("p", { class: "soft small" }, "Looking at prices costs nothing. Mining cards and machines that cannot reach Hugging Face are left out. Once rented, the machine bills until you press Destroy on the Rented GPU page, also after training has finished."));
  watchers.add(show);
  queueMicrotask(() => { show(); key().catch((e) => toast(e.message, true)); });
  return box;
}
