// Renting a graphics card on Vast.ai.
// The rule the owner set: every rental shows its price first and needs a fresh yes. Nothing here rents on its own,
// and no run rents a machine. A machine is never destroyed because something failed: it is destroyed only when the
// owner presses Destroy. The API key is kept in one per-user file (never in the program folder or a corpus, never
// logged, never sent back to the page).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { execFile } from "node:child_process";
import { createVastClient } from "../lib/vast/client.mjs";
import { readJsonFile, writeJsonFile } from "./settings.mjs";

export const DEFAULT_IMAGE = "pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime";
const QUOTE_MINUTES = 5;
const round = (n, d = 3) => Math.round(Number(n) * 10 ** d) / 10 ** d;

export function searchFilter({ gpuRamGB = 24, ramGB = 64, diskGB = 200, maxPerHour = 2, downMbit = 500, gpuName = "", gpus = 1, limit = 40 } = {}) {
  const n = (v, what) => { const x = Number(v); if (!Number.isFinite(x) || x < 0) throw new Error(`${what} must be a number`); return x; };
  const q = {
    verified: { eq: true }, rentable: { eq: true }, rented: { eq: false }, num_gpus: { eq: Math.max(1, Math.round(n(gpus, "cards"))) },
    gpu_ram: { gte: Math.round(n(gpuRamGB, "card memory") * 1000) }, cpu_ram: { gte: Math.round(n(ramGB, "RAM") * 1000) }, disk_space: { gte: n(diskGB, "disk") },
    inet_down: { gte: n(downMbit, "download speed") }, reliability2: { gte: 0.98 }, dph_total: { lte: n(maxPerHour, "price per hour") }, cuda_max_good: { gte: 12.8 },
    cpu_arch: { eq: "amd64" }, type: "on-demand", order: [["dph_total", "asc"]], limit, allocated_storage: n(diskGB, "disk"),
  };
  if (gpuName) q.gpu_name = { eq: String(gpuName).replace(/_/g, " ") };
  return q;
}

export const offerView = (o) => ({
  id: o.id, gpu: o.gpu_name, cards: o.num_gpus || 1, cardGB: Math.round((o.gpu_ram || 0) / 1024), ramGB: Math.round((o.cpu_ram || 0) / 1024), cores: o.cpu_cores_effective ?? null,
  diskGB: Math.round(o.disk_space || 0), perHour: round(o.dph_total), downMbit: Math.round(o.inet_down || 0), reliability: round(o.reliability2 || 0), where: o.geolocation || "",
  downloadPerTB: o.inet_down_cost != null ? round(o.inet_down_cost * 1000, 2) : null, machine: o.machine_id ?? null,
});

export function createVast({ settings, client = null, now = () => Date.now(), sshKeygen = execFile, log = () => {} }) {
  const keyFile = settings.vast.keyFile;
  const listFile = path.join(settings.dataDir, "vast", "instances.json");
  // the key typed into this program wins; without one, the key the vastai tool already keeps on this PC is used
  const spare = settings.vast.fallbackKeyFile || "";
  const holds = (f) => { try { return !!f && fs.readFileSync(f, "utf8").trim().length > 0; } catch { return false; } };
  const keySource = () => (holds(keyFile) ? "own" : holds(spare) ? "vastai" : null);
  const hasKey = () => keySource() !== null;
  const readKey = () => {
    const from = keySource();
    if (!from) throw new Error("no Vast API key is saved yet");
    return fs.readFileSync(from === "own" ? keyFile : spare, "utf8").trim();
  };
  const api = client || createVastClient({ key: readKey, onWait: (w) => log(`vast: ${w.why} waiting ${w.seconds} s`) });
  const offers = new Map(), quotes = new Map();

  function saveKey(key) {
    const k = String(key || "").trim();
    if (!/^[A-Za-z0-9_-]{16,200}$/.test(k)) throw new Error("that does not look like a Vast API key");
    fs.mkdirSync(path.dirname(keyFile), { recursive: true });
    fs.writeFileSync(keyFile, k + "\n", { mode: 0o600 });
  }
  const removeKey = () => fs.rmSync(keyFile, { force: true });
  const local = () => readJsonFile(listFile, { instances: [] });
  const remember = (rec) => {
    const d = local(), i = d.instances.findIndex((x) => String(x.id) === String(rec.id));
    if (i >= 0) d.instances[i] = { ...d.instances[i], ...rec }; else d.instances.push(rec);
    writeJsonFile(listFile, d);
  };

  async function account() { const u = await api.user(); return { balance: u.balance }; }

  async function search(filters) {
    const list = (await api.searchOffers(searchFilter(filters))).map(offerView);
    offers.clear();
    for (const o of list) offers.set(String(o.id), { ...o, diskAsked: Number(filters?.diskGB) || 200 });
    return list;
  }

  // step 1 of renting: the price, the balance and a short-lived ticket. Nothing is rented.
  async function quote(offerId) {
    const offer = offers.get(String(offerId));
    if (!offer) throw new Error("search again: that offer is not in the list any more");
    const { balance } = await account();
    const ticket = crypto.randomBytes(16).toString("hex");
    quotes.set(ticket, { offer, at: now() });
    return { ticket, offer, perHour: offer.perHour, perDay: round(offer.perHour * 24, 2), balance, validMinutes: QUOTE_MINUTES,
      note: "Billing starts when the machine is made and runs until you press Destroy, also while nothing is training. Disk is billed too." };
  }

  async function sshPublicKey() {
    const file = settings.vast.sshKey;
    if (!fs.existsSync(`${file}.pub`)) {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      await new Promise((resolve, reject) => sshKeygen("ssh-keygen", ["-t", "ed25519", "-N", "", "-C", "finetuner", "-f", file], { windowsHide: true }, (err, _o, stderr) => (err ? reject(new Error(`ssh-keygen failed: ${stderr || err.message}`)) : resolve())));
    }
    return fs.readFileSync(`${file}.pub`, "utf8").trim();
  }

  // step 2: the owner types the price shown. The ticket works once.
  async function rent({ ticket, typedPrice, image = DEFAULT_IMAGE }) {
    const q = quotes.get(String(ticket));
    if (!q || now() - q.at > QUOTE_MINUTES * 60_000) throw new Error("that price is no longer fresh: search and press Rent again");
    if (Number(String(typedPrice).replace("$", "").trim()) !== q.offer.perHour) throw new Error(`to rent, type the price per hour exactly: ${q.offer.perHour}`);
    const publicKey = await sshPublicKey(); // before anything is billed
    quotes.delete(String(ticket));
    const label = `finetuner-${new Date(now()).toISOString().slice(0, 19).replace(/[-:T]/g, "")}`;
    let instanceId;
    try { ({ instanceId } = await api.createInstance(q.offer.id, { image, disk: q.offer.diskAsked, label, runtype: "ssh_direct" })); }
    catch (e) {
      if (e.code === "create-unknown") throw new Error(`${e.message} Look at the list of machines (and on vast.ai) before renting again; its label would be ${label}.`);
      throw e;
    }
    remember({ id: instanceId, label, offer: q.offer, perHour: q.offer.perHour, image, createdAt: new Date(now()).toISOString(), destroyedAt: null });
    let keyNote = null;
    try { await api.attachSshKey(instanceId, publicKey); } catch (e) { keyNote = `the machine was rented, but the sign-in key could not be added (${e.message}). Press "Add sign-in key".`; }
    return { instanceId, label, keyNote };
  }

  async function addKey(id) { await api.attachSshKey(id, await sshPublicKey()); }

  async function machines() {
    const mine = local().instances;
    if (!hasKey()) return { machines: mine, fromVast: false };
    const live = await api.instances();
    const byId = new Map(live.map((i) => [String(i.id), i]));
    const out = mine.map((m) => {
      const v = byId.get(String(m.id));
      byId.delete(String(m.id));
      const hours = (Date.parse(m.destroyedAt || new Date(now()).toISOString()) - Date.parse(m.createdAt)) / 3_600_000;
      return { ...m, status: v ? v.actual_status || v.cur_state || "starting" : "gone", message: v?.status_msg || "", perHour: v?.dph_total != null ? round(v.dph_total) : m.perHour, costSoFar: round(hours * m.perHour, 2), ssh: v ? targetOf(v) : null };
    });
    for (const v of byId.values()) out.push({ id: v.id, label: v.label, status: v.actual_status, perHour: round(v.dph_total), notMine: true, offer: { gpu: v.gpu_name }, ssh: targetOf(v) });
    return { machines: out, fromVast: true };
  }

  function targetOf(v) {
    const direct = v.ports?.["22/tcp"]?.[0]?.HostPort;
    if (v.public_ipaddr && direct) return { host: String(v.public_ipaddr).trim(), port: Number(direct) };
    return v.ssh_host && v.ssh_port ? { host: v.ssh_host, port: Number(v.ssh_port) } : null;
  }
  async function target(id) {
    const v = await api.instance(id);
    if (!v) throw new Error("Vast does not know that machine");
    const t = targetOf(v);
    if (!t || (v.actual_status && v.actual_status !== "running")) throw new Error(`that machine is not ready yet (${v.actual_status || "starting"}${v.status_msg ? `: ${v.status_msg}` : ""})`);
    return t;
  }

  async function destroy(id, { confirm } = {}) {
    if (String(confirm) !== String(id)) throw new Error("to destroy, confirm the machine's number");
    await api.destroy(id);
    remember({ id, destroyedAt: new Date(now()).toISOString() });
    return { destroyed: id };
  }

  function usage() {
    return local().instances.filter(m => !m.destroyedAt).map(m => ({ id: m.id, cost: round(Math.max(0, now() - Date.parse(m.createdAt)) / 3600000 * m.perHour, 2) }));
  }
  return { usage, hasKey, keySource, fallbackKeyFile: spare, saveKey, removeKey, account, search, quote, rent, addKey, machines, target, destroy, keyFile };
}
