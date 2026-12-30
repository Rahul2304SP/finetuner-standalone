// TASK-316 part A: the Vast client. One queue, so calls go out one after the other with the pauses Vast needs (measured on this account in November: calls sent close together are refused).
// Every path is in PATHS and every field name the documentation is unsure about is in FIELDS: a recorded real answer corrects them in this one file. Nothing is logged here; the key is
// read from key() on every request and is never kept on the object; every error text passes the caller's scrub (and the key of this request is removed again here, as a second line).
// Waits and retries have no count limit: a 429 or a failed network call is tried again until it works or the caller's signal is aborted. A create that got no answer is NOT tried again: the machine may exist.

export class VastError extends Error {
  constructor(status, code, message) { super(message); this.name = "VastError"; this.status = status; this.code = code; }
}

// Method and path of every call. {id} is the instance (or the offer) the call is about.
export const PATHS = Object.freeze({
  user: Object.freeze({ method: "GET", path: "/api/v0/users/current/" }),
  searchOffers: Object.freeze({ method: "POST", path: "/api/v0/bundles/" }),
  createInstance: Object.freeze({ method: "PUT", path: "/api/v0/asks/{id}/" }),
  instance: Object.freeze({ method: "GET", path: "/api/v0/instances/{id}/" }),
  instances: Object.freeze({ method: "GET", path: "/api/v1/instances/" }),
  attachSshKey: Object.freeze({ method: "POST", path: "/api/v0/instances/{id}/ssh/" }),
  setState: Object.freeze({ method: "PUT", path: "/api/v0/instances/{id}/" }),
  setLabel: Object.freeze({ method: "PUT", path: "/api/v0/instances/{id}/" }),
  destroy: Object.freeze({ method: "DELETE", path: "/api/v0/instances/{id}/" }),
  charges: Object.freeze({ method: "GET", path: "/api/v0/charges/" }),
});

// Every name of a body field, a query field or an answer field that the documentation does not settle. A value that is a list is a list of names to try, the first one present wins.
export const FIELDS = Object.freeze({
  // the create call's body
  clientId: "client_id", clientIdValue: "me", image: "image", disk: "disk", label: "label", runtype: "runtype", targetState: "target_state", targetStateValue: "running", cancelUnavail: "cancel_unavail",
  newContract: "new_contract", // the answer of a create: the new instance's id
  sshKey: "ssh_key", state: "state",
  // queries
  owner: "owner", ownerValue: "me", limit: "limit", afterToken: "after_token", nextToken: "next_token", selectFilters: "select_filters", day: "day",
  // answers
  offers: "offers", instances: "instances", userId: "id", userBalance: ["credit", "balance"], chargeRows: ["results", "charges", "invoices"],
  errorText: ["msg", "error"], success: "success", noSuchAsk: "no_such_ask", searchQuota: "search_quota_exceeded",
  // the search filter (lib/vast/match.mjs builds the object with these names)
  filterType: "type", machineId: "machine_id" /* MEASURED 15-Dec-2026: the search takes machine_id: { eq: N } and answers with that machine's offers (the filter id: { eq: N } answers with nothing and is not used) */, verified: "verified", rentable: "rentable", rented: "rented", reliability: "reliability", gpuTotalRam: "gpu_total_ram", numGpus: "num_gpus", diskSpace: "disk_space", inetDown: "inet_down",
  cpuRam: "cpu_ram", cpuArch: "cpu_arch" /* MEASURED 16-Dec-2026: "amd64" or "arm64" (every GB10); the search takes a filter on cpu_arch */, gpuArch: "gpu_arch" /* MEASURED 16-Dec-2026: "nvidia"; the search takes a filter on gpu_arch */, directPortCount: "direct_port_count",allocatedStorage: "allocated_storage", order: "order", orderDph: "dph_total", searchLimit: "limit",
  // one instance as Vast answers it
  actualStatus: "actual_status", intendedStatus: "intended_status", curState: "cur_state", statusMsg: "status_msg", endDate: "end_date", instanceLabel: "label", instanceDph: "dph_total", instanceId: "id",
});

export const SPACING_MS = Object.freeze({ any: 1200, create: 4500, destroy: 3000 }); // the least pause before a call: any, a create, a destroy
export const BACKOFF_FIRST_S = 2; // a 429 or a failed network call: wait 2 s, then 3, then 4.5 and so on (times 1.5) ...
export const BACKOFF_STEP = 1.5;
export const BACKOFF_CEILING_S = 60; // ... never more than 60 s between two tries (the wait between tries, not a limit on how many tries)

const INSTANCE_CALLS = new Set(["instance", "attachSshKey", "setState", "setLabel", "destroy"]); // a 404 on one of these means the machine is gone
const firstOf = (obj, names) => { for (const n of Array.isArray(names) ? names : [names]) if (obj && obj[n] !== undefined && obj[n] !== null) return obj[n]; return undefined; };
const sentence = (text) => (String(text ?? "").trim() ? ` Vast said: "${String(text).trim()}"` : "");

export function createVastClient({ fetch: fetchImpl = globalThis.fetch, key, baseUrl = "https://console.vast.ai", sleep = (ms) => new Promise((r) => setTimeout(r, ms)), now = () => Date.now(), scrub = (t) => String(t), onWait = () => {}, signal } = {}) {
  let tail = Promise.resolve();
  let lastEndedAt = null; // when the last call ended: the next one waits from there
  const enqueue = (job) => { const run = tail.then(job, job); tail = run.catch(() => {}); return run; };

  async function space(kind) {
    if (lastEndedAt === null) return;
    const wait = lastEndedAt + Math.max(SPACING_MS.any, kind === "create" ? SPACING_MS.create : kind === "destroy" ? SPACING_MS.destroy : 0) - now();
    if (wait > 0) await sleep(wait);
  }
  const aborted = () => new VastError(0, "aborted", "The call to Vast was cancelled before it finished.");

  // One call: waits its turn, sends, and tries again after a 429 or a failed network call (not a create). Resolves the parsed JSON answer.
  function request(kind, name, { id, query, body } = {}) {
    const { method, path } = PATHS[name];
    const route = path.split("{id}").join(encodeURIComponent(String(id ?? "")));
    const url = baseUrl + route + (query ? `?${new URLSearchParams(query).toString()}` : "");
    return enqueue(async () => {
      let waitS = BACKOFF_FIRST_S;
      const pause = async (why, clean) => {
        try { onWait({ why: clean(why), seconds: waitS }); } catch { /* the listener's own trouble */ }
        await sleep(waitS * 1000);
        waitS = Math.min(BACKOFF_CEILING_S, waitS * BACKOFF_STEP);
      };
      for (;;) {
        if (signal?.aborted) throw aborted();
        await space(kind);
        const k = String(await key());
        const clean = (t) => { const s = scrub(t); return k.length >= 8 ? s.split(k).join("[key]") : s; };
        const headers = { Authorization: `Bearer ${k}`, Accept: "application/json", "User-Agent": "agentic-studio" };
        if (body !== undefined) headers["Content-Type"] = "application/json";
        let res;
        try {
          res = await fetchImpl(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal });
        } catch (e) {
          lastEndedAt = now();
          if (signal?.aborted) throw aborted();
          if (name === "createInstance") throw new VastError(0, "create-unknown", clean(`The create call got no answer (${e?.message ?? e}), so it is not known whether Vast made the machine.`));
          await pause(`The network call to Vast failed (${e?.message ?? e}).`, clean);
          continue;
        }
        lastEndedAt = now();
        let text = "";
        try { text = String(await res.text()); } catch { text = ""; }
        let json = null;
        try { json = text.trim() ? JSON.parse(text) : {}; } catch { json = null; }
        const status = Number(res.status);
        if (status === 429) {
          if (text.includes(FIELDS.searchQuota)) throw new VastError(429, "quota", clean(`Vast refuses searching until midnight UTC (the day's searches are used up).${sentence(textOf(json, text))}`));
          await pause("Vast asked for a pause (too many calls).", clean);
          continue;
        }
        const said = clean(textOf(json, text));
        if (status >= 200 && status < 300 && json !== null && json?.[FIELDS.success] !== false) return json;
        if (status >= 200 && status < 300 && json === null) throw new VastError(status, `vast-${status}`, clean(`Vast's answer to ${name} was not JSON (HTTP ${status}).${sentence(text)}`));
        const asked = text.includes(FIELDS.noSuchAsk);
        if (name === "createInstance" && asked && (status === 404 || status === 410 || (status >= 200 && status < 300))) throw new VastError(status, "taken", clean(`That machine is no longer on offer (someone else rented it, or its host withdrew it).${sentence(said)}`));
        if (status === 401 || status === 403) throw new VastError(status, "refused-key", clean(`Vast refused the key (HTTP ${status}).${sentence(said)}`));
        if (status === 404 && INSTANCE_CALLS.has(name)) throw new VastError(status, "gone", clean(`Vast does not know that machine (HTTP 404).${sentence(said)}`));
        throw new VastError(status, `vast-${status}`, clean(`Vast refused the call ${name} (HTTP ${status}).${sentence(said)}`));
      }
    });
  }
  // Vast's own words for a failure, whole: the msg and the error fields when the answer is JSON that holds them, else the text as it came.
  function textOf(json, text) {
    if (json && typeof json === "object") {
      const parts = (Array.isArray(FIELDS.errorText) ? FIELDS.errorText : [FIELDS.errorText]).map((n) => json[n]).filter((v) => typeof v === "string" && v.trim()).map((v) => v.trim());
      if (parts.length) return [...new Set(parts)].join(" | ");
    }
    return String(text ?? "").trim();
  }

  // The pages of a list: next_token until there is none.
  async function pages(kind, name, query, rowsOf) {
    const out = [];
    let after = null;
    for (;;) {
      const json = await request(kind, name, { query: after ? { ...query, [FIELDS.afterToken]: after } : query });
      out.push(...rowsOf(json));
      const next = json?.[FIELDS.nextToken];
      if (!next || next === after) return out;
      after = String(next);
    }
  }

  return {
    async user() {
      const j = await request("any", "user");
      const balance = Number(firstOf(j, FIELDS.userBalance));
      return { id: j?.[FIELDS.userId] ?? null, balance: Number.isFinite(balance) ? balance : null };
    },
    async searchOffers(filters) {
      const j = await request("any", "searchOffers", { body: filters });
      if (!Array.isArray(j?.[FIELDS.offers])) throw new VastError(200, "bad-offers", "Vast returned no offer list. Retry the search.");
      return j[FIELDS.offers];
    },
    async createInstance(offerId, { image, disk, label, runtype }) {
      const j = await request("create", "createInstance", {
        id: offerId,
        body: { [FIELDS.clientId]: FIELDS.clientIdValue, [FIELDS.image]: image, [FIELDS.disk]: disk, [FIELDS.label]: label, [FIELDS.runtype]: runtype, [FIELDS.targetState]: FIELDS.targetStateValue, [FIELDS.cancelUnavail]: true },
      });
      const instanceId = j?.[FIELDS.newContract];
      if (instanceId === undefined || instanceId === null) throw new VastError(200, "create-unknown", scrub(`Vast's answer to the create call holds no machine id (${JSON.stringify(j)}), so it is not known whether the machine was made.`));
      return { instanceId };
    },
    async instance(id) {
      const j = await request("any", "instance", { id, query: { [FIELDS.owner]: FIELDS.ownerValue } });
      const v = j?.[FIELDS.instances];
      return Array.isArray(v) ? (v[0] ?? null) : (v ?? null);
    },
    instances: () => pages("any", "instances", { [FIELDS.limit]: 25 }, (j) => (Array.isArray(j?.[FIELDS.instances]) ? j[FIELDS.instances] : [])),
    async attachSshKey(id, publicKey) { await request("any", "attachSshKey", { id, body: { [FIELDS.sshKey]: publicKey } }); },
    async setState(id, state) { await request("any", "setState", { id, body: { [FIELDS.state]: state } }); },
    async setLabel(id, label) { await request("any", "setLabel", { id, body: { [FIELDS.label]: label } }); },
    async destroy(id) { await request("destroy", "destroy", { id }); },
    charges: ({ fromUnix, toUnix }) => pages("any", "charges", { [FIELDS.selectFilters]: JSON.stringify({ [FIELDS.day]: { gte: fromUnix, lte: toUnix } }), [FIELDS.limit]: 100 }, (j) => { const rows = firstOf(j, FIELDS.chargeRows); return Array.isArray(rows) ? rows : []; }),
  };
}
