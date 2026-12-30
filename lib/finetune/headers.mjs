// TASK-271 (Finetuner portal v1): header-only readers. Never reads tensor data.
//   safetensors: 8-byte little-endian header length, then a JSON header. A header over 100 MB is refused.
//   GGUF v2/v3: the key/value block only, and of that only `general.*`, `*.block_count` and `*.expert_count` are kept.
// `fsx` is an fs/promises-like object (open, stat); tests pass the real one on fixture files, so nothing here is faked but the files.
import nodeFs from "node:fs/promises";

export const MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024;

const readAt = async (fh, pos, len) => {
  const buf = Buffer.alloc(len);
  const { bytesRead } = await fh.read(buf, 0, len, pos);
  if (bytesRead < len) throw new Error("the file ended inside its header");
  return buf;
};

// { tensors, params, dtypes: { F16: numel, ... }, dominant, keys: [names], shapes: { <embedding weight>: shape }, meta, headerBytes }
export async function readSafetensorsHeader(file, { fsx = nodeFs, maxHeader = MAX_SAFETENSORS_HEADER } = {}) {
  const fh = await fsx.open(file, "r");
  try {
    const n = Number((await readAt(fh, 0, 8)).readBigUInt64LE(0));
    if (!Number.isFinite(n) || n < 2) throw new Error("not a safetensors header");
    if (n > maxHeader) throw new Error(`the safetensors header is ${n} bytes (limit ${maxHeader}): refused`);
    const head = JSON.parse((await readAt(fh, 8, n)).toString("utf8"));
    const meta = head.__metadata__ && typeof head.__metadata__ === "object" ? head.__metadata__ : {};
    const dtypes = {};
    let params = 0, tensors = 0;
    const keys = [], shapes = {};
    for (const [k, v] of Object.entries(head)) {
      if (k === "__metadata__" || !v || typeof v !== "object") continue;
      let numel = 1;
      for (const d of Array.isArray(v.shape) ? v.shape : []) numel *= Number(d) || 0;
      dtypes[v.dtype || "?"] = (dtypes[v.dtype || "?"] || 0) + numel;
      params += numel; tensors++; keys.push(k);
      if (/(^|\.)(patch_embedding|img_in|x_embedder)\.weight$/.test(k)) shapes[k] = v.shape;
    }
    const dominant = Object.entries(dtypes).sort((a, b) => b[1] - a[1])[0]?.[0] || "?";
    return { tensors, params, dtypes, dominant, keys, shapes, meta, headerBytes: n };
  } finally { await fh.close(); }
}

const GGUF_NUM = { 0: [1, "readUInt8"], 1: [1, "readInt8"], 2: [2, "readUInt16LE"], 3: [2, "readInt16LE"], 4: [4, "readUInt32LE"], 5: [4, "readInt32LE"], 6: [4, "readFloatLE"], 7: [1, "readUInt8"], 10: [8, "readBigUInt64LE"], 11: [8, "readBigInt64LE"], 12: [8, "readDoubleLE"] };

// { version, tensorCount, kv: { "general.architecture": "qwen35", ... } }
export async function readGgufHeader(file, { fsx = nodeFs } = {}) {
  const fh = await fsx.open(file, "r");
  try {
    let buf = Buffer.alloc(0), start = 0, pos = 0;
    const get = async (n) => {
      if (pos < start || pos + n > start + buf.length) {
        const len = Math.max(n, 1 << 18);
        const b = Buffer.alloc(len);
        const { bytesRead } = await fh.read(b, 0, len, pos);
        buf = b.subarray(0, bytesRead); start = pos;
        if (bytesRead < n) throw new Error("the GGUF file ended inside its header");
      }
      const out = buf.subarray(pos - start, pos - start + n); pos += n; return out;
    };
    const u32 = async () => (await get(4)).readUInt32LE(0);
    const u64 = async () => Number((await get(8)).readBigUInt64LE(0));
    const str = async () => { const n = await u64(); if (n > 64 * 1024 * 1024) throw new Error("a GGUF string is too long"); return (await get(n)).toString("utf8"); };
    if ((await get(4)).toString("latin1") !== "GGUF") throw new Error("not a GGUF file");
    const version = await u32();
    if (version < 2 || version > 3) throw new Error(`GGUF version ${version} is not read`);
    const tensorCount = await u64(), kvCount = await u64();
    const value = async (t, keep) => {
      if (t === 8) { const s = await str(); return keep ? s : null; }
      if (t === 9) {
        const at = await u32(), len = await u64();
        if (at === 8) { for (let i = 0; i < len; i++) { const n = await u64(); pos += n; } return null; }
        if (at === 9) throw new Error("nested GGUF arrays are not read");
        pos += (GGUF_NUM[at]?.[0] ?? 0) * len; return null;
      }
      const spec = GGUF_NUM[t];
      if (!spec) throw new Error(`unknown GGUF value type ${t}`);
      const v = (await get(spec[0]))[spec[1]](0);
      return keep ? (typeof v === "bigint" ? Number(v) : t === 7 ? Boolean(v) : v) : null;
    };
    const kv = {};
    for (let i = 0; i < kvCount; i++) {
      const key = await str(), t = await u32();
      // the tokenizer block (large string arrays) comes after everything wanted: stop once the architecture and its block count are known
      if (key.startsWith("tokenizer.") && kv["general.architecture"] !== undefined && Object.keys(kv).some((k) => k.endsWith(".block_count"))) break;
      const keep = key.startsWith("general.") || key.endsWith(".block_count") || key.endsWith(".expert_count");
      const v = await value(t, keep);
      if (keep) kv[key] = v;
    }
    return { version, tensorCount, kv };
  } finally { await fh.close(); }
}
