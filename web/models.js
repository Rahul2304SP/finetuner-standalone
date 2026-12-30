// One list of text models out of two: what the program found on this PC (/api/models), and what the Finetuner knows
// about original weights that were moved to the cloud backup (/api/finetune/models).
const key = (p) => String(p || "").toLowerCase();
const leaf = (p) => String(p || "").split(/[\\/]/).filter(Boolean).at(-1) || "";

// -> { ready, gguf, search, unpack, backup, no }
export function textModels({ found = [], mine = [], registry = [] } = {}) {
  const added = new Set(mine.map((m) => key(m.path)));
  const here = found.filter((m) => !added.has(key(m.path)));
  const ready = here.filter((m) => m.group === "ready");
  const names = new Set([...ready, ...mine.filter((m) => m.ok)].map((m) => key(m.name)));
  // originals that are away: one entry each, however many run-only copies point at it
  const away = new Map(), stands = new Set();
  for (const m of registry) {
    if (m.kind !== "llm" || m.status !== "on-hetzner" || !m.pull?.key) continue;
    const name = leaf(m.trainWith?.path) || leaf(m.pull.key);
    if (names.has(key(name))) continue; // the original is here after all
    stands.add(key(m.path));
    const one = away.get(m.pull.key) || { key: m.pull.key, name, gb: m.pull.gb, check: m.pullCheck, path: m.trainWith?.path || "", copies: [] };
    if (leaf(m.path) !== name) one.copies.push(m.name);
    away.set(m.pull.key, one);
  }
  return {
    ready,
    gguf: here.filter((m) => m.group === "gguf"),
    backup: [...away.values()].sort((a, b) => a.name.localeCompare(b.name)),
    search: here.filter((m) => m.group === "search"),
    unpack: here.filter((m) => m.group === "no" && m.unpack),
    no: here.filter((m) => m.group === "no" && !m.unpack && !stands.has(key(m.path))),
  };
}

// ---------------------------------------------------------------- one row per model, for the Train page
// Every file of the same model (its original, packed copies, changed copies, the copy in the backup) is one group.
// Each entry answers the same two questions: what "This PC" would do, and what "Rented GPU" would download.
const QUANT = /[-_.](?:i1-)?(?:UD-)?(I?Q\d\w*|F16|BF16|F32|FP8)$/i;
const bare = (n) => String(n || "").replace(/\.gguf$/i, "").replace(/-\d{5}-of-\d{5}$/, "").replace(QUANT, "");
export const familyName = (n) => { const s = bare(n); return /^(.*?\d+(?:\.\d+)?[bBmM](?:-A\d+[bB])?)(?=$|[-_.])/.exec(s)?.[1] || s; };
export const isSearch = (name) => /rerank|embed|(^|[-_])bge([-_]|$)/i.test(name);

// what sets this file apart from the model itself, in a few words. "" means it is the model itself
function changes(name, family) {
  const s = bare(name), at = s.toLowerCase().indexOf(family.toLowerCase());
  const rest = at < 0 ? s : `${s.slice(0, at)} ${s.slice(at + family.length)}`;
  return rest.replace(/[-_.:]+/g, " ").replace(/\b(instruct|it|chat|hf|a\d+b|unquantized)\b/gi, "").replace(/\s+/g, " ").trim();
}
const packing = (m) => {
  if (m.source === "Ollama") return "Ollama copy";
  if (m.format === "gguf") return /(I?Q\d+|F16|BF16|F32)[_A-Z0-9]*?(?=(-\d{5}-of-\d{5})?(\.gguf)?$)/i.exec(String(m.path || m.name).replace(/.*[\\/]/, ""))?.[1].toUpperCase() || "GGUF";
  return /fp8/i.test(m.name) ? "FP8" : "16-bit";
};

// -> [{ key, name, kind: "write" | "search", size, paramsB, entries: [entry] }], and the files that are not writing models
// Most mixture-of-experts models keep their experts in one block that 4-bit packing cannot shrink, so only full size
// counts for them. Qwen 4 and Qwen 3.5/3.6 are the exception that fits anyway: their experts take turns on the card.
const TAKE_TURNS = /qwen4_?moe|qwen3_5_?moe|qwen(3\.[56]|4)-\d+b-a\d+b/i;
const WHOLE_EXPERTS = /gpt[-_]?oss|glm[-_]?4(\.\d+-flash|_?moe)|mixtral|qwen[23]_?moe|qwen3-(coder-)?\d+b-a\d+b/i;
const OWN_CODE = /nemotron.*omni/i; // its maker ships the program code it needs, which training here does not run
export const wholeExperts = (arch, name) => !TAKE_TURNS.test(arch || "") && WHOLE_EXPERTS.test(`${arch || ""} ${name || ""}`);

export function modelRows({ found = [], mine = [], registry = [], backup = {}, cardMiB = 0 } = {}) {
  const all = textModels({ found, mine, registry });
  const room = cardMiB ? ((cardMiB * 1048576) / 1e9) * 0.82 : Infinity;
  const fits = (m) => TAKE_TURNS.test(m.arch || "") || !m.paramsB || m.paramsB * 2 <= room || (m.format !== "gguf" && !wholeExperts(m.arch, m.name) && m.paramsB * 0.62 <= room);
  const groups = new Map(), other = [];
  const onPc = [...mine, ...found].filter((m) => m.ok && m.format === "folder");
  const put = (family, e) => {
    const key = family.toLowerCase();
    const g = groups.get(key) || { key, name: family, entries: [] };
    if (!groups.has(key)) groups.set(key, g);
    g.entries.push(e);
  };
  const file = (m, extra = {}) => {
    const o = m.original || null;
    const family = familyName(o?.name || m.name);
    const what = m.source === "Ollama" || (o?.same === true) ? "" : changes(m.name, family); // these two are the model itself, packed
    const isCopy = !!o && !!o.repo && m.path !== o.path;
    // a changed copy (abliterated, merged...) is not the same model as the one it was made from
    const changed = isCopy && !(o.same || bare(m.name).toLowerCase() === String(o.name).toLowerCase() || !what);
    const repo = isCopy ? o.repo : m.repo || o?.repo || "";
    let here;
    if (m.ok) here = fits(m) ? { type: "use", m } : { type: "none", why: "Too big for this card" };
    else if (m.unpack) here = fits({ ...m, format: "folder" }) ? { type: "unpack", m, gb: m.unpack.gb } : { type: "none", why: "Too big for this card" };
    else {
      const there = o?.onPc && o.path !== m.path && onPc.find((f) => f.path === o.path);
      here = there ? { type: "original", m: there, name: o.name } : { type: "none", why: "This copy cannot be taught" };
    }
    put(family, { id: m.path, path: m.path, what, packing: packing(m), paramsB: m.paramsB || 0, gb: m.gb || 0, main: !what && m.format === "folder" && m.ok,
      mine: !!m.mine, copy: isCopy, here, rent: { repo, changed, original: o?.name || "" }, ...extra });
  };
  for (const m of mine) file({ ...m, ok: m.ok !== false }, {});
  for (const m of [...all.ready, ...all.gguf, ...all.search, ...all.unpack]) file({ ...m, ok: m.group !== "no" });
  for (const m of all.no) {
    if (m.original) file({ ...m, ok: false, unpack: undefined });
    else other.push(m);
  }
  // models that are not on this PC: in the cloud backup, or only on Hugging Face
  const have = new Set([...groups.values()].flatMap((g) => g.entries.filter((e) => e.main).map((e) => `${g.key}|${e.rent.repo.toLowerCase()}`)));
  const haveName = new Set(onPc.map((m) => String(m.name).toLowerCase()));
  const away = new Map();
  for (const b of all.backup) away.set(b.name.toLowerCase(), { name: b.name, repo: backup[b.key]?.repo || "", gb: b.gb, pull: { key: b.key, check: b.check } });
  for (const [k, b] of Object.entries(backup)) {
    const name = b.repo.split("/")[1];
    if (!away.has(name.toLowerCase()) && !haveName.has(name.toLowerCase()) && ![...away.values()].some((a) => a.repo === b.repo)) away.set(name.toLowerCase(), { name, repo: b.repo, gb: b.gb, pull: b.inBackup ? { key: k, check: null } : null });
  }
  for (const a of away.values()) {
    const family = familyName(a.name), what = changes(a.name, family);
    if (a.repo && have.has(`${family.toLowerCase()}|${a.repo.toLowerCase()}`)) continue;
    const small = /bnb.?4bit/i.test(a.name), ownCode = OWN_CODE.test(a.name), guess = (a.gb || 0) / 2; // billions, from the size of its 16-bit files
    const why = small ? "A 4-bit copy cannot be taught" : ownCode ? "Needs its maker's own code, not built yet"
      : !fits({ paramsB: guess, name: a.name, arch: "", format: "folder" }) ? "Too big for this card" : a.pull ? "" : "Not on this PC";
    put(family, { id: a.repo || a.name, path: "", what, packing: small ? "4-bit" : "16-bit", paramsB: 0, gb: a.gb || 0, main: !what && !small,
      mine: false, copy: false, here: why ? { type: "none", why } : { type: "pull", key: a.pull.key, gb: a.gb, check: a.pull.check, name: a.name },
      rent: { repo: a.repo, changed: false, original: "", ...(ownCode ? { no: why } : {}) } });
  }
  for (const g of groups.values()) { // a rented card teaches the full-size model, never a 4-bit copy of it
    const full = g.entries.find((x) => x.packing === "16-bit" && x.rent.repo && !x.what);
    for (const e of g.entries) if (full && !e.path && e.packing === "4-bit") e.rent = full.rent;
  }
  // the entry a group shows first: the model itself (not a changed copy), whichever of its files is easiest to teach here
  const rank = (e) => (e.what ? 100 : 0) + ({ use: 0, original: 10, pull: 20, unpack: 30, none: 40 })[e.here.type] /* bringing the 16-bit original back beats unpacking a packed copy */ - (e.main ? 2 : 0) - (e.mine ? 1 : 0);
  const out = [...groups.values()].map((g) => {
    g.entries.sort((a, b) => rank(a) - rank(b) || a.what.length - b.what.length || a.what.localeCompare(b.what) || a.gb - b.gb);
    const paramsB = Math.max(0, ...g.entries.map((e) => e.paramsB));
    const named = /(\d+(?:\.\d+)?)[bBmM](?:-A\d+[bB])?$/.exec(g.name);
    const gb = Math.max(0, ...g.entries.map((e) => e.gb));
    for (const e of g.entries) { // two copies that would read the same get their full packing name
      if (g.entries.some((x) => x !== e && x.what === e.what && x.packing === e.packing) && /\.gguf$/i.test(e.path)) e.full = /(I?Q\d[_A-Z0-9]*?)(?=(-\d{5}-of-\d{5})?\.gguf$)/i.exec(e.path)?.[1] || "";
    }
    for (const e of g.entries) if (e.full) e.packing = e.full.toUpperCase();
    const size = named ? `${named[1]}B` : paramsB ? `${paramsB}B` : gb ? `${gb} GB` : "";
    return { ...g, paramsB: paramsB || (named ? Number(named[1]) : gb / 2), size, kind: isSearch(g.name) ? "search" : "write" };
  });
  return { groups: sortRows(out, "name"), other };
}

// "name": by maker, newest first, then biggest first. "size": biggest first.
export function sortRows(groups, by) {
  const MAKERS = [/deepseek/i, /qwen/i, /gemma/i, /gpt-?oss/i, /llama|mistral|weird|seed|nemotron/i];
  const ORDER = [3, 0, 1, 2, 4];
  const maker = (n) => { const i = MAKERS.findIndex((r) => r.test(n)); return i < 0 ? 5 : ORDER[i]; };
  const version = (n) => Number(/(?:qwen|gemma)-?(\d+(?:\.\d+)?)/i.exec(n)?.[1] || 0);
  return [...groups].sort(by === "size"
    ? (a, b) => b.paramsB - a.paramsB || a.name.localeCompare(b.name)
    : (a, b) => maker(a.name) - maker(b.name) || version(b.name) - version(a.name) || b.paramsB - a.paramsB || a.name.localeCompare(b.name));
}
