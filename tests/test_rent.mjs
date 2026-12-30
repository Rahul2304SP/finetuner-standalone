// Renting and training on a rented machine, with a pretend Vast and a pretend machine: no account, no money, no network.
// The "machine" is a folder on this PC; ssh is played by bash and scp by copying, so the very script a real machine
// would run is run here, on the processor, with a tiny model.
//   node tests/test_rent.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import { spawn as realSpawn, execFileSync } from "node:child_process";

process.env.CUDA_VISIBLE_DEVICES = "-1";
process.env.OMP_NUM_THREADS = "4";
try { os.setPriority(0, os.constants.priority.PRIORITY_BELOW_NORMAL); } catch { /* fine */ }
const work = fs.mkdtempSync(path.join(os.tmpdir(), "finetuner-rent-"));
process.env.FINETUNER_DATA = path.join(work, "data");

const { createApp } = await import("../server.mjs");
const { createVast } = await import("../app/vast.mjs");
const { loadSettings, APP_ROOT, expandExe } = await import("../app/settings.mjs");

const bash = process.platform === "win32" ? ["C:\\Program Files\\Git\\bin\\bash.exe", "C:\\Program Files\\Git\\usr\\bin\\bash.exe"].find((f) => fs.existsSync(f)) : "bash";
const settings = loadSettings();
const remoteRoot = path.join(work, "machine", "ft").split(path.sep).join("/");
Object.assign(settings.vast, { keyFile: path.join(work, "keys", "vast_api_key"), fallbackKeyFile: path.join(work, "keys", "vastai_key"), sshKey: path.join(work, "keys", "ssh_key"), remoteDir: remoteRoot, remotePython: expandExe(settings.python.train).split(path.sep).join("/"), remoteInstall: false });

const calls = [];
const offer = { id: 501, gpu_name: "RTX 5090", gpu_ram: 32768, cpu_ram: 128000, disk_space: 900, dph_total: 0.6123, inet_down: 900, reliability2: 0.995, geolocation: "Nowhere" };
let made = null;
const client = {
  user: async () => ({ id: 1, balance: 12.5 }),
  searchOffers: async (f) => { calls.push(["search", f]); return [offer]; },
  createInstance: async (id, opts) => { calls.push(["create", id, opts]); made = { id: 9001, actual_status: "running", dph_total: offer.dph_total, public_ipaddr: "192.0.2.1", ports: { "22/tcp": [{ HostPort: "40022" }] }, label: opts.label }; return { instanceId: 9001 }; },
  attachSshKey: async (id, key) => calls.push(["key", id, key.slice(0, 11)]),
  instance: async () => made,
  instances: async () => (made ? [made] : []),
  destroy: async (id) => { calls.push(["destroy", id]); made = null; },
};
const vast = createVast({ settings, client, sshKeygen: (_cmd, args, _o, done) => { const f = args[args.indexOf("-f") + 1]; fs.writeFileSync(f, "private"); fs.writeFileSync(`${f}.pub`, "ssh-ed25519 AAAATEST finetuner"); done(null); } });

// ssh runs the command in bash here; scp copies
const sent = [];
let mediaStub = "";
const fakeSpawn = (cmd, args, opts) => {
  // Git bash's tar would read "C:" as another machine; a real machine is Linux and has no drive letters
  if (cmd === "ssh") {
    // a picture or video trainer would download models: once unpacked, the machine gets a stand-in for it
    const then = mediaStub && args.at(-1).includes("ft-bundle.tar") ? ` && if [ -d trainers/media ]; then cp '${mediaStub}' trainers/media/train.py; fi` : "";
    return realSpawn(bash, ["-c", args.at(-1) + then], { ...opts, env: { ...(opts.env || process.env), TAR_OPTIONS: process.platform === "win32" ? "--force-local" : "" } });
  }
  if (cmd === "scp") {
    const [from, to] = args.slice(-2).map((a) => a.replace(/^root@[^:]+:/, ""));
    sent.push([from, to]);
    return realSpawn(process.execPath, ["-e", "const fs=require('fs'),path=require('path');const [f,t,r]=process.argv.slice(1);const to=r==='1'&&fs.existsSync(t)?path.join(t,path.basename(f)):t;fs.mkdirSync(path.dirname(to),{recursive:true});fs.cpSync(f,to,{recursive:true})", from, to, args.includes("-r") ? "1" : "0"], opts);
  }
  return realSpawn(cmd, args, opts);
};
const app = await createApp({ settings, overrides: { vast, spawn: fakeSpawn }, log: () => {} });
await new Promise((r) => app.server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${app.server.address().port}`;
const bodies = [];
const call = async (p, body, method = body === undefined ? "GET" : "POST") => {
  const res = await fetch(base + p, { method, headers: { Connection: "close", ...(body === undefined ? {} : { "Content-Type": "application/json" }) }, body: body === undefined ? undefined : JSON.stringify(body) });
  const text = await res.text();
  bodies.push(text);
  return { code: res.status, ...JSON.parse(text) };
};
const ok = async (p, body, method) => { const r = await call(p, body, method); assert.equal(r.status, "success", `${p}: ${r.response}`); return r; };
const finished = async (id) => {
  const from = Date.now();
  for (;;) {
    const r = await ok(`/api/runs/${id}`);
    if (!["queued", "running", "stopping"].includes(r.run.status)) return r;
    assert.ok(Date.now() - from < 900_000, "taking too long");
    await new Promise((x) => setTimeout(x, 500));
  }
};
let passed = 0;
const pass = (what) => { passed++; console.log(`PASS  ${what}`); };
const KEY = "test-key-0123456789abcdef0123456789abcdef";

try {
  // with no key of its own, the program uses the one the vastai tool keeps, and "forget" never touches that file
  fs.mkdirSync(path.dirname(settings.vast.fallbackKeyFile), { recursive: true });
  fs.writeFileSync(settings.vast.fallbackKeyFile, "vastai0123456789abcdef\n");
  assert.equal((await ok("/api/vast")).keySource, "vastai");
  await ok("/api/vast/key", undefined, "DELETE");
  assert.ok(fs.existsSync(settings.vast.fallbackKeyFile));
  await ok("/api/vast/key", { key: KEY });
  assert.ok(fs.readFileSync(settings.vast.keyFile, "utf8").trim() === KEY);
  assert.equal((await ok("/api/vast")).hasKey, true);
  pass("the key is saved to its own file");

  const { offers } = await ok("/api/vast/search", { maxPerHour: 1 });
  const { quote } = await ok("/api/vast/quote", { offerId: offers[0].id });
  assert.equal(quote.perHour, 0.612);
  assert.equal((await call("/api/vast/rent", { ticket: quote.ticket, typedPrice: "yes" })).code, 400);
  assert.equal((await call("/api/vast/rent", { ticket: quote.ticket, typedPrice: "0.5" })).code, 400);
  assert.ok(!calls.some((c) => c[0] === "create"), "nothing rented without the right price");
  pass("no rental without typing the price shown");

  const rented = await ok("/api/vast/rent", { ticket: quote.ticket, typedPrice: "0.612" });
  assert.equal(rented.instanceId, 9001);
  assert.equal((await call("/api/vast/rent", { ticket: quote.ticket, typedPrice: "0.612" })).code, 400, "a yes works once");
  assert.equal(calls.filter((c) => c[0] === "create").length, 1);
  pass("one yes rents one machine");

  // a corpus with one licence-needed record, which must not be sent
  const docs = path.join(work, "docs");
  fs.mkdirSync(path.join(docs, "licence-needed"), { recursive: true });
  const passages = fs.readFileSync(path.join(APP_ROOT, "corpus", "ordinary.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).text);
  for (let i = 0; i < 60; i++) fs.writeFileSync(path.join(docs, `doc${i}.txt`), `Note ${i}.\n\n${passages[(i * 5) % passages.length]}\n\n${passages[(i * 7 + 3) % passages.length]}\n\n${passages[(i * 11 + 1) % passages.length]}\n`);
  fs.writeFileSync(path.join(docs, "licence-needed", "private.txt"), `SECRET-LICENSED-WORDS ${passages.join(" ")}`);
  const id = (await ok("/api/corpora", { name: "Rent test", kind: "folder", path: docs, method: "scratch", licenceNeeded: "include" })).corpus.id;
  await finished((await ok(`/api/corpora/${id}/scan`, {})).run.id);
  const settingsFor = { size: "tiny", vocab: 600, sampleChars: 100000, ctx: 64, batch: 4, warmup: 5, maxSteps: 20, saveEvery: 10, evalEvery: 10, logEvery: 5, evalWindows: 8, heldDocs: 5 };

  if (!bash) console.log("SKIP  training on the pretend machine: no bash on this PC");
  else {
    const run = (await ok("/api/vast/train", { instanceId: 9001, corpusId: id, method: "scratch", settings: settingsFor })).run.id;
    const done = await finished(run);
    assert.equal(done.run.status, "done", `${done.run.error}\n${done.run.log.slice(-25).join("\n")}`);
    const folder = done.run.folder;
    const tar = execFileSync("tar", ["-tf", "bundle.tar"], { cwd: folder }).toString();
    assert.ok(tar.includes("trainers/") && tar.includes("run/data/"), tar.slice(0, 300));
    const sentText = execFileSync("tar", ["-xOf", "bundle.tar"], { cwd: folder, maxBuffer: 1 << 28 });
    const cut = fs.readFileSync(path.join(folder, "data", "held.txt"), "utf8");
    assert.ok(!cut.includes("SECRET-LICENSED") && !sentText.includes("SECRET-LICENSED"), "licence-needed text must not be sent");
    pass("the program and documents were sent, without the licence-needed folder");
    assert.ok((await ok(`/api/runs/${run}/metrics`)).points.some((p) => p.kind === "loss"), "the loss from the machine reaches the dashboard");
    assert.ok(done.verdict.ok && done.verdict.scores.held.after > 0, JSON.stringify(done.verdict));
    const used = await ok(`/api/runs/${run}/use`, {});
    assert.ok(fs.existsSync(path.join(used.inUse.checkpoint, "model.safetensors")) && used.inUse.checkpoint.startsWith(folder));
    pass("trained on the pretend machine, the model came back, was scored and put into use");

    // the same machine again, now with a search model and a folder to save a copy into
    const tiny = path.join(work, "tiny-embed");
    execFileSync(expandExe(settings.python.train), ["-c", [
      "import sys, torch, transformers",
      "sys.path.insert(0, sys.argv[1]); import test_trainers_cpu as t",
      "torch.manual_seed(1)",
      "cfg = transformers.BertConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=256)",
      "transformers.BertModel(cfg).save_pretrained(sys.argv[2]); t.tiny_tokenizer(sys.argv[2])",
    ].join("\n"), path.join(APP_ROOT, "tests"), tiny], { stdio: ["ignore", "ignore", "inherit"] });
    const fetched = path.join(remoteRoot, "base", "tiny--embed"); // as if the machine had downloaded it: no network here
    fs.cpSync(tiny, fetched, { recursive: true });
    fs.writeFileSync(path.join(fetched, ".complete"), "");
    const saveTo = path.join(work, "saved");
    const second = (await ok("/api/vast/train", { instanceId: 9001, corpusId: id, method: "finetune", baseModel: tiny, baseRepo: "tiny/embed", saveTo, settings: { which: "all", heldDocs: 5, rank: 4, maxLen: 64, evalExamples: 8 } })).run.id;
    const taught = await finished(second);
    assert.equal(taught.run.status, "done", `${taught.run.error}\n${taught.run.log.slice(-25).join("\n")}`);
    assert.equal(taught.run.type, "search");
    const mine = JSON.parse(fs.readFileSync(path.join(work, "data", "models.json"), "utf8"));
    assert.ok(mine.length === 1 && fs.existsSync(path.join(mine[0].path, "config.json")) && mine[0].path.includes("taught"), JSON.stringify(mine));
    assert.ok(fs.readdirSync(saveTo, { recursive: true }).some((f) => String(f).endsWith("model.safetensors")), "a copy in the chosen folder");
    assert.notEqual(taught.run.info.remote.root, done.run.info.remote.root);
    assert.ok(fs.existsSync(path.join(done.run.info.remote.root, "run", "model")), "the first run is still in its own folder");
    pass("a second training on the same machine runs afresh: a search model, added to the models and saved where chosen");

    // full training on the machine: a whole model comes back without its checkpoints, and the next run carries it there
    const chat = path.join(work, "tiny-chat");
    execFileSync(expandExe(settings.python.train), ["-c", [
      "import sys, torch, transformers",
      "sys.path.insert(0, sys.argv[1]); import test_trainers_cpu as t",
      "torch.manual_seed(1)",
      "cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=256, tie_word_embeddings=False)",
      "transformers.LlamaForCausalLM(cfg).save_pretrained(sys.argv[2]); t.tiny_tokenizer(sys.argv[2])",
    ].join("\n"), path.join(APP_ROOT, "tests"), chat], { stdio: ["ignore", "ignore", "inherit"] });
    const there = path.join(remoteRoot, "base", "tiny--chat");
    fs.cpSync(chat, there, { recursive: true });
    fs.writeFileSync(path.join(there, ".complete"), "");
    const short = { which: "all", maxDocs: "8", heldDocs: 5, rank: 4, maxLen: 64, evalExamples: 8, batch: 2, fullLr: 0.001, saveSteps: 2 };
    const whole = (await ok("/api/vast/train", { instanceId: 9001, corpusId: id, method: "fft", baseModel: chat, baseRepo: "tiny/chat", settings: short })).run.id;
    const made = await finished(whole);
    assert.equal(made.run.status, "done", `${made.run.error}\n${made.run.log.slice(-25).join("\n")}`);
    assert.ok(fs.existsSync(path.join(made.run.folder, "model", "full", "config.json")) && !fs.existsSync(path.join(made.run.folder, "model", "checkpoints")) && made.verdict.ok, JSON.stringify(made.verdict));
    const inUse = (await ok(`/api/runs/${whole}/use`, {})).inUse;
    assert.ok(inUse.full && !inUse.adapter, JSON.stringify(inUse));
    const next = (await ok("/api/vast/train", { instanceId: 9001, corpusId: id, method: "lora", baseModel: chat, settings: short })).run.id;
    const on = await finished(next);
    assert.equal(on.run.status, "done", `${on.run.error}\n${on.run.log.slice(-25).join("\n")}`);
    assert.ok(execFileSync("tar", ["-tf", "bundle.tar"], { cwd: on.run.folder }).toString().includes("run/full/config.json"), "the fully trained model is sent, not downloaded");
    pass("full training on the machine brings a whole model back, and the next run starts from it there");
  }

  // picture and video models: the files and captions go to the machine, the LoRA comes back
  {
    const clips = path.join(work, "clips");
    fs.mkdirSync(path.join(clips, "licence-needed"), { recursive: true });
    fs.writeFileSync(path.join(clips, "a.mp4"), "not really a clip");
    fs.writeFileSync(path.join(clips, "a.txt"), "a red kite turning over a field");
    fs.writeFileSync(path.join(clips, "b.mp4"), "another");
    fs.writeFileSync(path.join(clips, "licence-needed", "c.mp4"), "licensed");
    const media = (await ok("/api/corpora", { name: "Kite clips", kind: "media", path: clips })).corpus.id;
    const { plan } = await ok("/api/vast/media/plan", { corpusId: media, family: "ltx25" });
    assert.deepEqual([plan.items, plan.captioned], [2, 1], "the licence-needed clip is not counted");
    assert.equal((await call("/api/vast/media/plan", { corpusId: media, family: "wan22-vace" })).code, 400);
    const TOKEN = "hf_PretendToken0123456789";
    const asked = await call("/api/vast/media", { instanceId: 9001, corpusId: media, family: "ltx25" });
    assert.ok(asked.code === 400 && /token/i.test(asked.response), "LTX-2.5 cannot be fetched without a sign-in");
    pass("a video rental says what it needs before anything is sent");

    if (bash) {
      settings.modelRoots.image = path.join(work, "image-models");
      mediaStub = path.join(work, "stub.py").split(path.sep).join("/");
      fs.writeFileSync(mediaStub, [
        "import argparse, json, os, sys",
        "ap = argparse.ArgumentParser()",
        "for n in ('family','data','out','work','models','name','trigger','steps','lr','rank','token-file'): ap.add_argument('--' + n)",
        "a = ap.parse_args()",
        "token = ''",
        "if a.token_file:",
        "    token = open(a.token_file).read().strip(); os.remove(a.token_file)",
        "seen = {n: open(os.path.join(a.data, n), 'rb').read().decode() for n in sorted(os.listdir(a.data))}",
        "print(json.dumps({'stage': 'training', 'step': 5, 'of': 10, 'loss': 0.42}))",
        "os.makedirs(a.out, exist_ok=True)",
        "open(os.path.join(a.out, a.name + '.safetensors'), 'w').write(json.dumps({'family': a.family, 'trigger': a.trigger, 'signed': token.startswith('hf_'), 'seen': seen}))",
        "open(os.path.join(a.out, a.name + '-000002.safetensors'), 'w').write('an in-between save')",
        "print(json.dumps({'program': 'media', 'ok': True}))",
      ].join("\n") + "\n");
      const lora = async (family, extra) => {
        const r = (await ok("/api/vast/media", { instanceId: 9001, corpusId: media, family, saveTo: path.join(work, "loras-copy"), ...extra })).run.id;
        const done = await finished(r);
        assert.equal(done.run.status, "done", `${done.run.error}\n${done.run.log.slice(-25).join("\n")}`);
        assert.ok((await ok(`/api/runs/${r}/metrics`)).points.some((p) => p.kind === "loss"), "the loss reaches the dashboard");
        const files = done.run.steps.find((s) => s.name === "check").result.files;
        assert.equal(files.length, 2, "into the LoRA folder and the chosen one, without the in-between save");
        assert.ok(files[0].startsWith(path.join(work, "image-models", "loras")));
        return { ...JSON.parse(fs.readFileSync(files[0], "utf8")), root: done.run.info.remote.root };
      };
      const wan = await lora("wan22-i2v-14b", {});
      assert.deepEqual(Object.values(wan.seen).sort(), ["a red kite turning over a field", "another", "not really a clip"]);
      assert.deepEqual([wan.signed, wan.trigger], [false, "kite-clips"]);
      const ltx = await lora("ltx25", { token: TOKEN, sendLicenceNeeded: true, settings: { steps: 50, trigger: "redkite" } });
      assert.deepEqual([ltx.signed, ltx.trigger], [true, "redkite"]);
      assert.ok(Object.values(ltx.seen).includes("licensed"), "ticked for this run, the licence-needed clip goes too");
      assert.ok(!fs.existsSync(path.join(ltx.root, "run", "token")), "no token left on the machine");
      const held = bodies.join("\n") + fs.readdirSync(path.join(work, "data"), { recursive: true }).map((f) => { const p = path.join(work, "data", f); return fs.statSync(p).isFile() && fs.statSync(p).size < 5e6 ? fs.readFileSync(p, "latin1") : ""; }).join("\n");
      assert.ok(!held.includes(TOKEN), "the token must not appear in any answer or in the data folder");
      pass("video LoRAs trained on the pretend machine came back, and the sign-in was not kept");
    }
  }

  assert.equal((await ok("/api/vast/machines")).machines[0].status, "running");
  assert.equal((await call("/api/vast/destroy", { id: 9001 })).code, 400);
  await ok("/api/vast/destroy", { id: 9001, confirm: "9001" });
  assert.ok((await ok("/api/vast/machines")).machines[0].destroyedAt);
  pass("destroying needs its own confirmation");

  const everything = bodies.join("\n") + fs.readdirSync(path.join(work, "data"), { recursive: true }).map((f) => { const p = path.join(work, "data", f); return fs.statSync(p).isFile() && fs.statSync(p).size < 5e6 ? fs.readFileSync(p, "latin1") : ""; }).join("\n");
  assert.ok(!everything.includes(KEY), "the key must not appear in any answer or in the data folder");
  pass("the key appears in no answer and nowhere in the data folder");
  console.log(`\n${passed} checks passed. Test folder: ${work}`);
} finally {
  app.server.closeAllConnections?.();
  app.server.close();
}
process.exit(0);
