// Seal the final cut after Q&A mixing. Keep the digest in the run, outside the dataset.
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { readJsonFile, writeJsonFile } from "./settings.mjs";

async function fingerprint(file) {
  const hash = createHash("sha256");
  for await (const part of fs.createReadStream(file)) hash.update(part);
  return hash.digest("hex");
}

export async function snapshot({ data }, expected) {
  const file = path.join(data, "manifest.json");
  const manifest = readJsonFile(file);
  if (!manifest) throw new Error("Dataset manifest is missing.");
  const files = {};
  for (const name of fs.readdirSync(data).sort()) {
    if (name === "manifest.json") continue;
    if (!fs.lstatSync(path.join(data, name)).isFile()) throw new Error("Unexpected folder or link in dataset.");
    files[name] = await fingerprint(path.join(data, name));
  }
  if (!Object.keys(files).length) throw new Error("Empty dataset.");
  if (!expected) {
    writeJsonFile(file, { ...manifest, files });
    for (const name of [...Object.keys(files),"manifest.json"]) fs.chmodSync(path.join(data,name),0o444);
  }
  const digest = await fingerprint(file);
  if (expected && (digest !== expected || JSON.stringify(manifest.files) !== JSON.stringify(files)))
    throw new Error("Dataset changed after preparation. Restore this run’s original snapshot before continuing.");
  return { digest, documents: manifest.keys?.length, pairs: manifest.pairs || 0 };
}
