// Rented GPU (Vast.ai): the key, your machines, finding one, and training on it. Every rental shows its price and
// waits for that price typed back.
import { el, set, api, post, toast, act, modal, icon, num } from "/ui.js";

const money = (n) => (n === null || n === undefined ? "–" : `$${Number(n).toFixed(2)}`);
const field = (label, input, help) => el("label", { class: "field" }, label, input, help ? el("span", { class: "help" }, help) : null);

export default async function rentView({ root, arg, every, alive }) {
  const keyBox = el("section", { class: "panel" }), machinesBox = el("section", { class: "panel" }), findBox = el("section", { class: "panel" }), trainBox = el("section", { class: "panel" });
  root.append(el("div", { class: "head" }, el("div", {}, el("h1", {}, "Rented GPU"), el("p", {}, "Borrow a bigger card from Vast.ai for the large jobs. Nothing is rented without your yes to the exact price."))), keyBox, machinesBox, findBox, trainBox);
  let info = await api("/api/vast");
  const corpora = (await api("/api/corpora")).corpora.filter((c) => c.kind !== "media");
  let machines = [];

  function keyCard() {
    const input = el("input", { type: "password", autocomplete: "off", placeholder: info.hasKey ? "Paste a different key to use instead" : "Paste your Vast API key" });
    set(keyBox, el("div", { class: "row between" }, el("h2", {}, "Your Vast key"), el("span", { class: `pill ${info.hasKey ? "good" : "warn"}` }, info.keySource === "vastai" ? "Using the one already on this PC" : info.hasKey ? "Saved" : "Not set")),
      el("p", { class: "soft small" }, `A key you save here is kept in one file on this PC and used first. It is never shown again, logged or put in a corpus.${info.keySource === "vastai" ? ` Just now the key in ${info.keyFile} is used.` : ""}`),
      el("div", { class: "row" }, el("div", { class: "grow" }, input),
        act("Save the key", async () => { await post("/api/vast/key", { key: input.value }); toast("Saved"); info = await api("/api/vast"); keyCard(); await machinesCard(); }, { class: "primary" }),
        info.keySource === "own" ? act("Forget it", async () => { await api("/api/vast/key", { method: "DELETE" }); info = await api("/api/vast"); keyCard(); await machinesCard(); }, { class: "danger" }) : null));
  }
  async function machinesCard() {
    if (!info.hasKey) { set(machinesBox, el("h2", {}, "Your machines"), el("p", { class: "soft" }, "Save a key first.")); trainCard(); return; }
    const d = await api("/api/vast/machines");
    if (!alive()) return;
    machines = d.machines;
    const live = d.machines.filter((m) => !m.destroyedAt && m.status !== "gone");
    set(machinesBox, el("div", { class: "row between" }, el("h2", {}, "Your machines"), el("span", { class: "pill blue" }, `Credit left ${money(d.balance)}`)),
      live.length ? el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Machine"), el("th", {}, "Card"), el("th", {}, "State"), el("th", { class: "num" }, "Per hour"), el("th", { class: "num" }, "So far"), el("th", {}))),
        el("tbody", {}, live.map((m) => el("tr", {}, el("td", {}, String(m.id), el("div", { class: "soft small" }, m.notMine ? `${m.label || ""} (not rented by this program)` : m.label)), el("td", {}, m.offer?.gpu || ""), el("td", {}, m.status, m.message ? el("div", { class: "soft small" }, m.message) : null),
          el("td", { class: "num" }, money(m.perHour)), el("td", { class: "num" }, m.costSoFar != null ? money(m.costSoFar) : "–"),
          el("td", {}, m.notMine ? null : el("div", { class: "row end" }, act("Add sign-in key", async () => { await post("/api/vast/addkey", { id: m.id }); toast("Added"); }), act("Destroy", () => destroy(m), { class: "danger" })))))))) : el("p", { class: "soft" }, "No machine is running, so nothing is being billed by this program."),
      el("div", { class: "row" }, act("Refresh", machinesCard)));
    trainCard();
  }
  function destroy(m) {
    const d = modal(`Destroy machine ${m.id}?`);
    d.show(el("p", {}, "Billing stops. Everything on the machine is deleted for good, including any trained model you have not brought back."),
      el("div", { class: "row end" }, el("button", { type: "button", onclick: d.close }, "Keep it"), act("Destroy it", async () => { await post("/api/vast/destroy", { id: m.id, confirm: String(m.id) }); d.close(); toast("Destroyed"); await machinesCard(); }, { class: "danger" })));
  }
  function findCard() {
    const f = {
      gpuRamGB: el("input", { type: "number", value: 24, min: 0 }), ramGB: el("input", { type: "number", value: 64, min: 0 }), diskGB: el("input", { type: "number", value: 200, min: 16 }),
      maxPerHour: el("input", { type: "number", value: 1.5, step: 0.05, min: 0 }), downMbit: el("input", { type: "number", value: 500, min: 0 }), gpuName: el("input", { type: "text", placeholder: "any, or for example RTX 5090" }),
    };
    const out = el("div");
    set(findBox, el("h2", {}, "Find a machine"),
      el("div", { class: "grid" }, field("Card memory at least (GB)", f.gpuRamGB), field("RAM at least (GB)", f.ramGB), field("Disk to rent (GB)", f.diskGB), field("Price per hour at most ($)", f.maxPerHour), field("Download speed at least (Mbit/s)", f.downMbit), field("Card model", f.gpuName)),
      el("div", { class: "row" }, act([icon("search", 15), "Search"], async () => {
        if (!info.hasKey) throw new Error("save your Vast key first");
        const { offers } = await post("/api/vast/search", Object.fromEntries(Object.entries(f).map(([k, i]) => [k, i.value])));
        set(out, offers.length ? el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ["Card", "Card GB", "RAM GB", "Disk GB", "Mbit/s", "Reliability", "Where", "Per hour", ""].map((h, i) => el("th", { class: i && i < 6 || i === 7 ? "num" : "" }, h)))),
          el("tbody", {}, offers.map((o) => el("tr", {}, el("td", {}, `${o.cards > 1 ? `${o.cards} × ` : ""}${o.gpu}`), el("td", { class: "num" }, o.cardGB), el("td", { class: "num" }, o.ramGB), el("td", { class: "num" }, num(o.diskGB)), el("td", { class: "num" }, num(o.downMbit)), el("td", { class: "num" }, o.reliability), el("td", {}, o.where), el("td", { class: "num" }, `$${o.perHour}`), el("td", {}, act("Rent", () => rent(o))))))))
          : el("p", { class: "soft" }, "No machine matches. Loosen one of the limits."));
      }, { class: "primary" })), out);
  }
  async function rent(o) {
    const { quote } = await post("/api/vast/quote", { offerId: o.id });
    const typed = el("input", { type: "text", inputmode: "decimal", placeholder: String(quote.perHour) });
    const d = modal(`Rent ${o.gpu} at $${quote.perHour} per hour?`);
    d.show(el("p", {}, `That is $${quote.perDay} a day. Your credit is ${money(quote.balance)}.`), el("p", { class: "soft small" }, quote.note), field(`To say yes, type the price per hour: ${quote.perHour}`, typed),
      el("div", { class: "row end" }, el("button", { type: "button", onclick: d.close }, "No"), act("Rent it", async () => {
        const r = await post("/api/vast/rent", { ticket: quote.ticket, typedPrice: typed.value });
        d.close(); toast(r.keyNote || `Rented: machine ${r.instanceId}`, !!r.keyNote); await machinesCard();
      }, { class: "primary" })));
  }
  function trainCard() {
    if (trainBox.contains(document.activeElement)) return;
    const live = machines.filter((m) => !m.destroyedAt && !m.notMine && m.status !== "gone");
    const machine = el("select", {}, live.map((m) => el("option", { value: m.id }, `${m.id} (${m.offer?.gpu || ""}, ${m.status})`)));
    const corpus = el("select", {}, corpora.map((c) => el("option", { value: c.id, selected: c.id === arg }, c.name)));
    const method = el("select", {}, el("option", { value: "finetune" }, "Fine-tune"), el("option", { value: "scratch" }, "From scratch"));
    const repo = el("input", { type: "text", placeholder: "for example Qwen/Qwen3.5-9B" });
    const licence = el("input", { type: "checkbox" });
    const sync = () => { const c = corpora.find((x) => x.id === corpus.value); method.value = c?.method || "finetune"; repo.value = c?.baseModelRepo || ""; };
    corpus.addEventListener("change", sync); sync();
    set(trainBox, el("h2", {}, "Train on a rented machine"),
      el("p", { class: "soft small" }, "The documents are cut on this PC, sent to the machine over an encrypted connection, trained there with the corpus's saved settings, and the result is brought back under Runs. The machine keeps billing until you destroy it."),
      live.length && corpora.length ? el("div", { class: "stack" },
        el("div", { class: "grid" }, field("Machine", machine), field("Corpus", corpus), field("How", method), field("Base model's Hugging Face name", repo, "For fine-tuning: the machine downloads it.")),
        el("label", { class: "check small" }, licence, "Also send documents from licence-needed folders (normally never sent)"),
        el("div", { class: "row" }, act([icon("cloud", 16), "Send and train"], async () => {
          const r = await post("/api/vast/train", { instanceId: Number(machine.value), corpusId: corpus.value, method: method.value, baseRepo: repo.value, sendLicenceNeeded: licence.checked });
          location.hash = `#/runs/${r.run.id}`;
        }, { class: "primary" }))) : el("p", { class: "soft" }, "Rent a machine first."));
  }
  keyCard(); findCard(); trainCard();
  await every(async () => { if (!document.querySelector("dialog[open]") && !machinesBox.contains(document.activeElement)) await machinesCard(); }, 30000);
}
