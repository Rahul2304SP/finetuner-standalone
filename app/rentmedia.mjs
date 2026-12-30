// Teaching a picture or video model on a rented machine. The corpus's files and captions are copied into the run, sent
// with trainers/media/train.py, which downloads the model there and runs that model's own trainer; the LoRA comes back
// and is put in the LoRA folder. The same run steps and dashboard as remote.mjs, and the same rule: the machine is never
// destroyed by the program.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFile, spawn } from "node:child_process";
import { promisify } from "node:util";
import { readJsonFile } from "./settings.mjs";
import { unpackCommand, followCommand } from "./remote.mjs";
import { RENTABLE_MEDIA } from "../web/rentable.js";

const run = promisify(execFile);
const q = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`; // one shell word
const EXT = { image: /\.(png|jpe?g|webp|bmp)$/i, video: /\.(mp4|mov|mkv|webm|avi)$/i };
const nameOf = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "lora";

export function mediaScript({ root, python, spec, name, trigger, steps, lr, rank, install }) {
  const P = path.posix;
  const lines = ["#!/usr/bin/env bash", "set -u", `cd ${q(root)} || exit 9`, "if command -v flock >/dev/null; then exec 9>../training.lock; flock -n 9 || { echo 9 > run/exit; exit 9; }; fi", "export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8", "rm -f run/exit"];
  if (install) lines.push(`${q(python)} -m pip install -q huggingface_hub pyyaml imageio-ffmpeg || { echo 4 > run/exit; exit 4; }`);
  const argv = [python, "trainers/media/train.py", "--family", spec.trainer, "--data", "run/data", "--out", "run/model", "--work", "run/work",
    "--models", P.join(root, "media-models"), "--name", name, "--trigger", trigger, "--steps", String(steps), "--lr", String(lr), "--rank", String(rank), ...(spec.signIn ? ["--token-file", "run/token"] : [])];
  lines.push("echo '##STEP train'", `${argv.map(q).join(" ")} || { echo 7 > run/exit; exit 7; }`, "echo 0 > run/exit");
  return lines.join("\n") + "\n";
}

export function createMediaRentals({ settings, vast, corpora, runs, filesOf, start = spawn }) {
  const tokens = new Map(); // Hugging Face tokens typed for one run: in memory only, never in a file on this PC or in a log
  const opts = () => ["-i", settings.vast.sshKey, "-o", "StrictHostKeyChecking=accept-new", "-o", `UserKnownHostsFile=${path.join(settings.dataDir, "vast", "known_hosts")}`, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"];
  const sshArgv = (t, command) => [settings.vast.sshExe || "ssh", ...opts(), "-p", String(t.port), `root@${t.host}`, command];
  const scpArgv = (t, from, to, { recursive = false } = {}) => [settings.vast.scpExe || "scp", ...opts(), "-P", String(t.port), ...(recursive ? ["-r"] : []), from, to];

  // what a corpus holds for this kind of model, with the captions typed or made on the Train page
  function material(corpusId, kind, licenceNeeded = true) {
    const files = filesOf(corpusId, 2000).filter((f) => licenceNeeded || !/licence-needed/i.test(f.path));
    const made = readJsonFile(path.join(corpora.dirOf(corpusId), "batch.json"));
    const captions = (made && readJsonFile(path.join(settings.dataDir, "finetune", "uploads", made.batch, "captions.json")))?.files || {};
    const sidecar = new Map(files.filter((f) => /\.txt$/i.test(f.name)).map((f) => [f.rel.replace(/\.txt$/i, "").toLowerCase(), f.path]));
    return files.filter((f) => EXT[kind].test(f.name)).map((f) => {
      const typed = (captions[f.rel] || captions[f.name])?.text?.trim();
      const side = sidecar.get(f.rel.replace(/\.[^.]+$/, "").toLowerCase());
      return { path: f.path, caption: typed || (side ? fs.readFileSync(side, "utf8").trim() : "") };
    });
  }

  function plan({ corpusId, family }, licenceNeeded = false) {
    const spec = RENTABLE_MEDIA[family];
    if (!spec) throw new Error("there is no rented trainer for this kind of model");
    const corpus = corpora.need(corpusId);
    if (corpus.kind !== "media") throw new Error("choose a corpus of pictures or video");
    const items = material(corpusId, spec.kind, licenceNeeded);
    if (!items.length) throw new Error(`this corpus has no ${spec.kind === "video" ? "clips" : "pictures"}: attach some first`);
    return { spec, corpus, items: items.length, captioned: items.filter((i) => i.caption).length };
  }

  const number = (v, fallback, low, high, what) => {
    const n = v === undefined || v === "" ? fallback : Number(v);
    if (!Number.isFinite(n) || n < low || n > high) throw new Error(`${what} must be between ${low} and ${high}`);
    return n;
  };

  // the word files without a caption are taught under
  const triggerOf = (s, corpus) => nameOf(s?.trigger || corpus.name);

  // input: { instanceId, corpusId, family, settings: { steps, lr, rank, trigger }, token, sendLicenceNeeded, saveTo }
  async function create(input) {
    const sendAll = input.sendLicenceNeeded === true;
    const { spec, corpus, items } = plan(input, sendAll);
    const s = input.settings || {};
    const steps = Math.round(number(s.steps, spec.steps, 10, 50000, "Steps")), lr = number(s.lr, spec.lr, 1e-7, 1e-2, "Learning rate"), rank = Math.round(number(s.rank, spec.rank, 4, 256, "Rank"));
    const token = String(input.token || "").trim();
    if (spec.signIn && !/^hf_[A-Za-z0-9]{10,}$/.test(token)) throw new Error(`${spec.name} is downloaded with a sign-in: accept its terms at huggingface.co/${spec.signIn}, then paste a token of that account (it starts with hf_)`);
    const target = await vast.target(input.instanceId);
    const root = path.posix.join(settings.vast.remoteDir || "/workspace/ft", "job-" + crypto.randomUUID()), python = settings.vast.remotePython || "python";
    const name = `${nameOf(corpus.name)}-${spec.trainer}-${crypto.randomBytes(2).toString("hex")}`;
    const trigger = triggerOf(s, corpus);
    const ticket = crypto.randomBytes(12).toString("hex");
    if (spec.signIn) tokens.set(ticket, token);
    const P = path.posix;
    return runs.create({
      type: "media-rent", lane: "train", corpus: corpus.id,
      title: `Teach ${spec.name}: ${corpus.name} (rented machine ${input.instanceId})`,
      params: { steps, lr, rank }, info: { method: "media", family: input.family, items, trigger, remote: { instanceId: input.instanceId, isolated: true, root } },
      steps: (dir) => {
        const bundle = path.join(dir, "bundle");
        const script = mediaScript({ root, python, spec, name, trigger, steps, lr, rank, install: settings.vast.remoteInstall !== false });
        const train = { name: "train", label: "Training on the rented machine", needsResult: false, remote: true, argv: sshArgv(target, followCommand(root)) };
        train.killCommand = train.stopCommand = sshArgv(target, `cd ${q(root)} && [ -f run/pid ] && pkill -TERM -P $(cat run/pid); kill $(cat run/pid) 2>/dev/null; true`);
        train.stopNote = "the machine was told to stop. Nothing is fetched; the machine keeps billing until you destroy it";
        return [
          { name: "gather", label: "Collecting the files and captions", call: "media-gather", args: { dir, corpusId: corpus.id, family: input.family, licenceNeeded: sendAll } },
          { name: "bundle", label: "Packing them with the trainer", call: "media-bundle", args: { bundle, script } },
          { name: "prepare-remote", label: "Creating a private run folder", argv: sshArgv(target, `mkdir -p ${q(root)}`) },
          { name: "upload", label: "Sending them to the machine", argv: scpArgv(target, `${bundle}.tar`, `root@${target.host}:${root}/ft-bundle.tar`) },
          { name: "unpack", label: "Unpacking on the machine", argv: sshArgv(target, unpackCommand(root)) },
          ...(spec.signIn ? [{ name: "signin", label: "Passing on your Hugging Face sign-in", call: "media-signin", args: { ticket, argv: sshArgv(target, `umask 077; cat > ${q(P.join(root, "run/token"))}`) } }] : []),
          train,
          { name: "fetch", label: "Bringing the result back", clear: [path.join(dir, "model")], argv: scpArgv(target, `root@${target.host}:${P.join(root, "run/model")}`, dir, { recursive: true }) },
          { name: "check", label: "Putting the LoRA in your LoRA folder", call: "media-arrived", args: { dir, saveTo: input.saveTo || "" } },
        ];
      },
    });
  }

  const calls = {
    async "media-gather"({ dir, corpusId, family, licenceNeeded }) {
      const spec = RENTABLE_MEDIA[family], to = path.join(dir, "data");
      fs.rmSync(to, { recursive: true, force: true });
      fs.mkdirSync(to, { recursive: true });
      const items = material(corpusId, spec.kind, licenceNeeded === true);
      items.forEach((item, i) => {
        const stem = String(i + 1).padStart(4, "0");
        fs.copyFileSync(item.path, path.join(to, stem + path.extname(item.path).toLowerCase()));
        if (item.caption) fs.writeFileSync(path.join(to, `${stem}.txt`), item.caption, "utf8");
      });
      return { items: items.length };
    },
    async "media-bundle"({ bundle, script }) {
      fs.rmSync(bundle, { recursive: true, force: true });
      fs.mkdirSync(path.join(bundle, "run", "model"), { recursive: true });
      fs.cpSync(path.join(settings.root, "trainers", "media"), path.join(bundle, "trainers", "media"), { recursive: true, filter: (p) => !p.includes("__pycache__") });
      fs.cpSync(path.join(bundle, "..", "data"), path.join(bundle, "run", "data"), { recursive: true });
      fs.writeFileSync(path.join(bundle, "run.sh"), script, "utf8");
      await run("tar", ["-cf", `${path.basename(bundle)}.tar`, "-C", path.basename(bundle), "."], { cwd: path.dirname(bundle), windowsHide: true, maxBuffer: 1 << 20 });
      return { bytes: fs.statSync(`${bundle}.tar`).size };
    },
    // the token goes to the machine on ssh's input, so it is in no command line, log or file of this PC
    async "media-signin"({ ticket, argv }) {
      const token = tokens.get(ticket);
      if (!token) throw new Error("the program was restarted and no longer has the token: start this run again");
      await new Promise((resolve, reject) => {
        const child = start(argv[0], argv.slice(1), { windowsHide: true, stdio: ["pipe", "ignore", "pipe"] });
        let why = "";
        child.stderr?.on("data", (d) => { why += d; });
        child.on("error", reject);
        child.on("exit", (code) => (code ? reject(new Error(`could not pass the sign-in on: ${why.slice(0, 300)}`)) : resolve()));
        child.stdin.end(token);
      });
      return {};
    },
    async "media-arrived"({ dir, saveTo }) {
      const from = path.join(dir, "model");
      const made = fs.existsSync(from) ? fs.readdirSync(from).filter((n) => n.endsWith(".safetensors") && !/-\d{6}\.safetensors$/.test(n)) : [];
      if (!made.length) throw new Error("no LoRA arrived: the machine is untouched, press Continue to fetch again");
      const places = [path.join(settings.modelRoots.image, "loras"), ...(saveTo ? [saveTo] : [])], files = [];
      for (const to of places) {
        fs.mkdirSync(to, { recursive: true });
        for (const n of made) {
          if (!fs.existsSync(path.join(to, n))) fs.copyFileSync(path.join(from, n), path.join(to, n));
          files.push(path.join(to, n));
        }
      }
      return { ok: true, files };
    },
  };

  // ---- FLUX.2 on this PC: the model brought back from the backup, trained with the musubi-tuner installed here
  const fluxHere = () => {
    const weights = path.join(settings.modelRoots.image, "Trainable Weights", "FLUX.2-dev");
    const musubi = settings.trainers.musubi || "tools/musubi-tuner";
    return {
      weights, musubi,
      model: fs.existsSync(path.join(weights, "flux2-dev.safetensors")),
      trainer: fs.existsSync(path.join(musubi, "src", "musubi_tuner", "flux_2_train_network.py")),
    };
  };

  // input: { corpusId, settings, saveTo }
  async function createHere(input) {
    const { spec, corpus, items } = plan({ corpusId: input.corpusId, family: "flux2" }, true);
    const here = fluxHere();
    if (!here.trainer) throw new Error(`musubi-tuner with FLUX.2 is not at ${here.musubi}: set its folder in Settings`);
    if (!here.model) throw new Error("FLUX.2 dev is not on this PC yet: bring it back from your backup first (113 GB)");
    const s = input.settings || {};
    const steps = Math.round(number(s.steps, spec.steps, 10, 50000, "Steps")), lr = number(s.lr, spec.lr, 1e-7, 1e-2, "Learning rate"), rank = Math.round(number(s.rank, spec.rank, 4, 128, "Rank"));
    const name = `${nameOf(corpus.name)}-${spec.trainer}-${crypto.randomBytes(2).toString("hex")}`;
    // the one thing not in the model folder is how the text is cut into pieces: fetched once, then training runs offline
    const trigger = triggerOf(s, corpus);
    const env = { HF_HOME: path.join(here.musubi, "hf-cache"), HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", WANDB_MODE: "disabled" };
    const fetchWords = 'from huggingface_hub import snapshot_download; snapshot_download("mistralai/Mistral-Small-3.1-24B-Instruct-2503", allow_patterns=["*.json"])';
    return runs.create({
      type: "media-rent", lane: "train", corpus: corpus.id,
      title: `Teach ${spec.name}: ${corpus.name}`,
      params: { steps, lr, rank }, info: { method: "media", family: "flux2", items, trigger },
      steps: (dir) => [
        { name: "gather", label: "Collecting the files and captions", call: "media-gather", args: { dir, corpusId: corpus.id, family: "flux2", licenceNeeded: true } },
        { name: "words", label: "Getting the text tokeniser (once, 20 MB)", argv: [settings.python.train, "-c", fetchWords], env: { ...env, HF_HUB_OFFLINE: "0", TRANSFORMERS_OFFLINE: "0" } },
        { name: "train", label: "Training FLUX.2", gpu: true, needsResult: true, needMiB: 30000, maxMinutes: 2880, env,
          argv: [settings.python.train, path.join(settings.root, "trainers", "media", "train.py"), "--family", spec.trainer, "--data", path.join(dir, "data"), "--out", path.join(dir, "model"),
            "--work", path.join(dir, "work"), "--weights", here.weights, "--musubi", here.musubi, "--name", name, "--trigger", trigger, "--steps", String(steps), "--lr", String(lr), "--rank", String(rank)] },
        { name: "check", label: "Putting the LoRA in your LoRA folder", call: "media-arrived", args: { dir, saveTo: input.saveTo || "" } },
      ],
    });
  }

  return { create, createHere, fluxHere, plan, calls };
}
