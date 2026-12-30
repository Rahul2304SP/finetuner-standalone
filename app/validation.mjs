// Inspect configuration and every weight shard without loading the model.
import fs from "node:fs";
import path from "node:path";
import { readJsonFile } from "./settings.mjs";

function tensors(file) {
  const fd = fs.openSync(file, "r");
  try {
    const size = fs.fstatSync(fd).size;
    const prefix = Buffer.alloc(8);
    if (fs.readSync(fd, prefix) !== 8) throw Error("missing header");
    const n = Number(prefix.readBigUInt64LE());
    if (n < 2 || n > 100 * 1024 ** 2 || n + 8 >= size) throw Error("invalid header length");
    const raw = Buffer.alloc(n);
    if (fs.readSync(fd, raw) !== n) throw Error("short header");
    const header = JSON.parse(raw.toString("utf8"));
    delete header.__metadata__;
    let end = 0;
    for (const t of Object.values(header).sort((a,b) => a.data_offsets[0] - b.data_offsets[0])) {
      const [start, stop] = t.data_offsets;
      const width = { F64:8, I64:8, F32:4, I32:4, BF16:2, F16:2, I16:2, U8:1, I8:1, BOOL:1 }[t.dtype];
      if (start !== end || !Number.isSafeInteger(stop) || stop < start || !Array.isArray(t.shape) ||
          !t.shape.every(x => Number.isSafeInteger(x) && x >= 0) ||
          (width && t.shape.reduce((a,b) => a*b, width) !== stop-start)) throw Error("inconsistent tensor offsets");
      end = stop;
    }
    if (end + 8 + n !== size) throw Error("truncated or incomplete weights");
    return header;
  } finally { fs.closeSync(fd); }
}

export function validateModel(folder, adapter = false) {
  try {
    const config = readJsonFile(path.join(folder, adapter ? "adapter_config.json" : "config.json"));
    if (adapter ? !config?.peft_type : !config?.model_type) throw Error("missing model configuration");
    const stem = adapter ? "adapter_model" : "model";
    const index = readJsonFile(path.join(folder, stem + ".safetensors.index.json"));
    if (index) {
      const entries = Object.entries(index.weight_map || {});
      if (!entries.length) throw Error("empty weight index");
      const parts = new Map();
      for (const [name, file] of entries) {
        if (!/^[\w.-]+\.safetensors$/.test(file)) throw Error("invalid shard name");
        if (!parts.has(file)) parts.set(file, tensors(path.join(folder, file)));
        if (!Object.hasOwn(parts.get(file), name)) throw Error("missing tensor " + name);
      }
    } else tensors(path.join(folder, stem + ".safetensors"));
  } catch (e) { throw Error(`Cannot use ${folder}. ${e.message}`); }
}

export function validateEntry(entry) {
  if (!entry) return;
  if (entry.checkpoint || entry.full) validateModel(entry.checkpoint || entry.full);
  if (entry.adapter) validateModel(entry.adapter, true);
  if (!(entry.checkpoint || entry.full || entry.adapter)) throw Error("Missing model files");
  if (entry.manifest && !Array.isArray(readJsonFile(entry.manifest)?.keys)) throw Error("Missing training manifest");
}
