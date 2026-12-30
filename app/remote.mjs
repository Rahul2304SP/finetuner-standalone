// A training run on a rented machine. The documents are cut on this PC, packed with the program's trainers, sent over
// ssh, trained there, and the result is fetched back. The same trainers, the same steps and the same scores as a run on
// this PC; the dashboard shows it the same way.
//
// Folders whose name says "licence-needed" are NOT sent unless the owner ticks the box for this one run.
// The trainer on the machine runs under nohup: if this program is closed, training goes on there, and "Continue"
// picks the log up again. The machine keeps billing until the owner destroys it.
import crypto from "node:crypto";
import { validateModel } from "./validation.mjs";
import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { writeJsonFile, expandPath } from "./settings.mjs";
import { isFull } from "../web/methods.js";

const run = promisify(execFile);
const q = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`; // one shell word
export const PROGRAM_PARTS = ["trainers", "corpus/ordinary.jsonl"];

// each model is downloaded to its own folder, so a machine used again never trains the model of the run before
export const baseDir = (repo) => `../base/${String(repo).replace("/", "--")}`;

// a machine that has trained before: that run is moved aside (its result stays there), and a training still going is left alone
export const unpackCommand = (root) => `mkdir -p ${q(root)} && cd ${q(root)} && if [ -f run/pid ] && kill -0 $(cat run/pid) 2>/dev/null; then echo 'another training is still running on this machine'; exit 9; fi && ` +
  `if [ -d run ]; then mv run "run-before-$(date +%s)"; fi && tar -xf ft-bundle.tar`;

// the shell script that does the work on the machine. steps: [{ name, argv }] already with the machine's paths
export function remoteScript({ root, python, steps, baseRepo, install }) {
  const lines = ["#!/usr/bin/env bash", "set -u", `cd ${q(root)} || exit 9`, "if command -v flock >/dev/null; then exec 9>../training.lock; flock -n 9 || { echo 9 > run/exit; exit 9; }; fi", "export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8", "rm -f run/exit run/model/STOP"];
  if (install) lines.push(`${q(python)} -m pip install -q -r requirements-train.txt || { echo 4 > run/exit; exit 4; }`);
  const base = baseRepo ? baseDir(baseRepo) : "";
  if (baseRepo) lines.push("echo '##STEP base'", `[ -f ${q(`${base}/.complete`)} ] || { ${q(python)} -c ${q("import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])")} ${q(baseRepo)} ${q(base)} && touch ${q(`${base}/.complete`)}; } || { echo 5 > run/exit; exit 5; }`);
  for (const step of steps) {
    const argv = step.argv.map((a) => {
      const from = /^\{(\w+)\.checkpoint\}$/.exec(a); // the newest checkpoint of the training on the machine
      return from ? `"$(ls -d run/model/ckpt-* | sort -V | tail -1)"` : q(a);
    }).join(" ");
    lines.push(`echo '##STEP ${step.name}'`);
    if (step.resume) lines.push(`RESUME=""; ls ${step.resume} >/dev/null 2>&1 && RESUME="--resume"`, `${argv} $RESUME || { echo 6 > run/exit; exit 6; }`);
    else lines.push(`${argv} || { echo 7 > run/exit; exit 7; }`);
    if (step.name === "train") lines.push("[ -f run/model/STOP ] && { echo 10 > run/exit; exit 10; }"); // stopped by the owner: no scores, no fetch
  }
  lines.push("echo 0 > run/exit");
  return lines.join("\n") + "\n";
}

// starts the script once, then follows its log until it ends. Running it again only follows.
export const followCommand = (root) => `cd ${q(root)} && if [ -f run/pid ] && kill -0 $(cat run/pid) 2>/dev/null; then echo '{"stage":"note","message":"the training is still running on the machine: following it"}'; ` +
  `elif [ ! -f run/exit ] || [ "$(cat run/exit)" != "0" ]; then nohup bash run.sh >> run/all.log 2>&1 & echo $! > run/pid; sleep 1; fi; ` +
  `tail -n +1 --pid=$(cat run/pid) -f run/all.log; exit $(cat run/exit 2>/dev/null || echo 8)`;

export function createRemote({ settings, vast, plans, corpora, runs }) {
  const sshExe = () => settings.vast.sshExe || "ssh";
  const scpExe = () => settings.vast.scpExe || "scp";
  const opts = () => ["-i", settings.vast.sshKey, "-o", "StrictHostKeyChecking=accept-new", "-o", `UserKnownHostsFile=${path.join(settings.dataDir, "vast", "known_hosts")}`, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"];
  const sshArgv = (t, command) => [sshExe(), ...opts(), "-p", String(t.port), `root@${t.host}`, command];
  const scpArgv = (t, from, to, { recursive = false } = {}) => [scpExe(), ...opts(), "-P", String(t.port), ...(recursive ? ["-r"] : []), from, to];
  const remotePath = (t, p) => `root@${t.host}:${p}`;

  // input: { instanceId, corpusId, method, settings, baseModel, baseRepo, sendLicenceNeeded, saveTo }
  async function create(input) {
    const corpus = corpora.need(input.corpusId);
    const target = await vast.target(input.instanceId);
    const planned = plans.make(corpus.id, { method: input.method, settings: input.settings, baseModel: input.baseModel, saveTo: input.saveTo });
    const method = planned.type;
    if (planned.params.quant && planned.params.quant !== "off" && !isFull(planned.info.technique))
      throw Error("Quantising an adapter needs the exact local base. Use a local run or full training.");
    // a model trained in full on this PC stands in for the base: it is sent, so the machine downloads nothing
    const own = planned.info.fullFrom;
    const baseRepo = method !== "scratch" && !own ? String(input.baseRepo || corpus.baseModelRepo || "").trim() : ""; // "finetune" or "search"
    if (method !== "scratch" && !own && !/^[\w.-]+\/[\w.-]+$/.test(baseRepo)) throw new Error("give the base model's Hugging Face name (like Qwen/Qwen3.5-9B): the machine downloads it from there");
    const root = path.posix.join(settings.vast.remoteDir || "/workspace/ft", "job-" + crypto.randomUUID());
    const python = settings.vast.remotePython || "python";
    const install = settings.vast.remoteInstall !== false;

    return runs.create({
      ...planned,
      type: method,
      title: `${planned.title} (rented machine ${input.instanceId})`,
      info: { ...planned.info, remote: { instanceId: input.instanceId, isolated: true, root, baseRepo, sendLicenceNeeded: input.sendLicenceNeeded === true } },
      steps: (dir) => {
        const local = planned.steps(dir);
        const cut = local.find((s) => s.name === "cut"), pairs = local.find((s) => s.name === "pairs");
        if (pairs) pairs.args.licenceNeeded = input.sendLicenceNeeded === true; // pairs written from those folders stay here too
        // the documents for the machine are cut with their own definition, so that licence-needed folders cannot slip in
        const def = corpora.resolved(corpus.id).def;
        const defFile = path.join(dir, "corpus-for-remote.json");
        writeJsonFile(defFile, { ...def, licenceNeeded: input.sendLicenceNeeded === true ? def.licenceNeeded : "exclude" });
        if (cut) cut.argv[cut.argv.indexOf("--def") + 1] = defFile;

        const P = path.posix;
        const bundle = path.join(dir, "bundle");
        const here = (p) => path.resolve(p).toLowerCase();
        const map = [[here(path.join(dir, "data")), P.join(root, "run/data")], [here(path.join(dir, "model")), P.join(root, "run/model")], [here(path.join(dir, "tok")), P.join(root, "run/tok")],
          [here(path.join(dir, "packed")), P.join(root, "run/packed")], [here(path.join(dir, "ordinary.txt")), P.join(root, "run/ordinary.txt")], [here(path.join(settings.root, "trainers")), P.join(root, "trainers")],
          [here(path.join(settings.root, "corpus")), P.join(root, "corpus")]];
        const copies = [];
        const carry = (from, name) => { copies.push({ from, to: `run/${name}` }); map.push([here(from), P.join(root, "run", name)]); };
        if (planned.info.from && method === "finetune") carry(planned.info.from, "from");
        if (planned.info.from && method === "scratch") carry(planned.info.from, "old");
        if (planned.info.tokenizer) carry(planned.info.tokenizer, "reuse-tok");
        if (own) carry(own, "full");
        else if (planned.info.base) map.push([here(planned.info.base), P.join(root, baseDir(baseRepo))]);
        // a taught search model is a whole model folder: it is written beside the adapter and moved into place on arrival
        const train = local.find((s) => s.name === "train");
        const merged = method === "search" ? train.argv[train.argv.indexOf("--merged") + 1] : "";
        if (merged) map.push([here(merged), P.join(root, "run/model/merged")]);
        const moved = (a) => {
          const eq = /^(\w+=)(.*)$/.exec(a); // --eval name=path
          const [head, p] = eq ? [eq[1], eq[2]] : ["", a];
          if (!path.isAbsolute(p)) return a;
          const at = here(p);
          for (const [from, to] of map) if (at === from || at.startsWith(from + path.sep)) return head + to + p.slice(from.length).split(path.sep).join("/");
          throw new Error(`this setting points at a file that would not be on the rented machine: ${p}`);
        };
        const steps = [];
        for (const s of local) {
          // the cut and the pairs are laid out here before packing; the other steps this program does itself run here at the end
          if (["gguf","quantise","convert","merge"].includes(s.name) || s.name === "cut" || s.call) continue;
          if (s.write) { copies.push(...s.write.map((w) => ({ text: w, to: P.relative(root, moved(w.path)) }))); continue; }
          const argv = [python, ...s.argv.slice(1).map((a) => (/^\{\w+\.\w+\}$/.test(a) ? a : moved(a)))];
          const resume = s.resumeIf ? P.join("run/model", method === "scratch" ? "ckpt-*" : "checkpoints/checkpoint-*") : null;
          steps.push({ name: s.name, argv, resume });
        }
        const script = remoteScript({ root, python, steps, baseRepo, install });

        const list = [...(cut ? [cut] : []), ...(pairs ? [pairs] : []),
          { name: "bundle", label: "Packing the program and the documents to send", call: "bundle", args: { bundle, copies, script } },
          { name: "prepare-remote", label: "Creating a private run folder", argv: sshArgv(target, `mkdir -p ${q(root)}`) },
          { name: "upload", label: "Sending them to the machine", argv: scpArgv(target, bundle + ".tar", remotePath(target, root + "/ft-bundle.tar")) },
          { name: "unpack", label: "Unpacking on the machine", argv: sshArgv(target, unpackCommand(root)) },
          { name: "train", label: "Training on the rented machine", needsResult: false, argv: sshArgv(target, followCommand(root)), remote: true,
            stopCommand: sshArgv(target, `mkdir -p ${q(P.join(root, "run/model"))} && touch ${q(P.join(root, "run/model/STOP"))}`),
            killCommand: sshArgv(target, `cd ${q(root)} && [ -f run/pid ] && pkill -TERM -P $(cat run/pid); kill $(cat run/pid) 2>/dev/null; true`) },
          // the checkpoints of a full model are several times its size and are of no use once it has finished
          ...(isFull(planned.info.technique) ? [{ name: "tidy", label: "Clearing the finished checkpoints", allowFail: true, argv: sshArgv(target, `rm -rf ${q(P.join(root, "run/model/checkpoints"))}`) }] : []),
          { name: "fetch", label: "Bringing the result back", clear: [path.join(dir, "model")], argv: scpArgv(target, remotePath(target, P.join(root, "run/model")), dir, { recursive: true }) },
          { name: "check", label: "Checking that the result arrived", call: "arrived", args: { dir, method, merged, full: isFull(planned.info.technique) } },
        ];
        const toGguf = local.find((s) => s.name === "gguf"); // done here, with this PC's llama.cpp
        if (toGguf) list.push(toGguf);
        list.push(...local.filter(s => s.name === "quantise"));
        // adding a taught model to the list, saving a copy where the owner chose. The trained model is where "check" found it
        for (const s of local) if (s.call && s !== pairs) list.push({ ...s, args: s.args.from ? { ...s.args, from: s.args.from.map((f) => (f === "{train.checkpoint}" ? "{check.checkpoint}" : f)) } : s.args });
        return list;
      },
    });
  }

  // steps done by this program itself
  const calls = {
    async bundle({ bundle, copies, script }) {
      fs.rmSync(bundle, { recursive: true, force: true });
      fs.mkdirSync(path.join(bundle, "run", "model"), { recursive: true });
      for (const part of PROGRAM_PARTS) fs.cpSync(path.join(settings.root, part), path.join(bundle, part), { recursive: true, filter: (p) => !p.includes("__pycache__") });
      fs.cpSync(path.join(bundle, "..", "data"), path.join(bundle, "run", "data"), { recursive: true });
      for (const c of copies) {
        const to = path.join(bundle, c.to);
        fs.mkdirSync(path.dirname(to), { recursive: true });
        if (c.text) fs.writeFileSync(to, fs.readFileSync(c.text.from, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).text).join("\n\n"), "utf8");
        else fs.cpSync(expandPath(c.from, settings.root), to, { recursive: true });
      }
      fs.copyFileSync(path.join(settings.root, "requirements-train.txt"), path.join(bundle, "requirements-train.txt"));
      fs.writeFileSync(path.join(bundle, "run.sh"), script, "utf8");
      await run("tar", ["-cf", path.basename(bundle) + ".tar", "-C", path.basename(bundle), "."], { cwd: path.dirname(bundle), windowsHide: true, maxBuffer: 1 << 20 });
      return { bytes: fs.statSync(bundle + ".tar").size };
    },
    async arrived({ dir, method, merged, full }) {
      const out = path.join(dir, "model");
      if (method === "search") {
        const from = path.join(out, "merged");
        validateModel(from);
        if (fs.existsSync(path.join(from, "config.json"))) {
          fs.rmSync(merged, { recursive: true, force: true }); // this run's own folder, from an earlier try
          fs.mkdirSync(path.dirname(merged), { recursive: true });
          try { fs.renameSync(from, merged); } catch { fs.cpSync(from, merged, { recursive: true }); } // another drive
        }
        if (!fs.existsSync(path.join(merged, "config.json"))) throw new Error("the taught model did not arrive: the machine is untouched, press Continue to fetch again");
        return { merged, adapter: path.join(out, "adapter") };
      }
      if (method === "finetune") {
        validateModel(path.join(out, full ? "full" : "adapter"), !full);
        for (const when of ["before", "after"]) {
          const score = JSON.parse(fs.readFileSync(path.join(out, "eval-" + when + ".json"), "utf8"));
          if (!Number.isFinite(score.held?.loss) || !Number.isFinite(score.ordinary?.loss)) throw Error("Missing evaluation scores");
        }
        if (full) {
          if (!fs.existsSync(path.join(out, "full", "config.json")) || !fs.readdirSync(path.join(out, "full")).some((n) => n.endsWith(".safetensors"))) throw new Error("the trained model did not arrive: the machine is untouched, press Continue to fetch again");
          return { full: path.join(out, "full") };
        }
        if (!fs.existsSync(path.join(out, "adapter", "adapter_model.safetensors"))) throw new Error("the adapter did not arrive: the machine is untouched, press Continue to fetch again");
        return { adapter: path.join(out, "adapter") };
      }
      const ckpts = fs.readdirSync(out).filter((n) => /^ckpt-\d+$/.test(n)).sort((a, b) => Number(a.slice(5)) - Number(b.slice(5)));
      if (!ckpts.length) throw new Error("no checkpoint arrived: the machine is untouched, press Continue to fetch again");
      validateModel(path.join(out, ckpts.at(-1)));
      return { checkpoint: path.join(out, ckpts[ckpts.length - 1]) };
    },
  };

  return { create, calls };
}
