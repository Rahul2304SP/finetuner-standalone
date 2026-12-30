// Offline regression tests using only synthetic rows and job steps.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { checkpoints, freeBytes } from "../app/checkpoints.mjs";
import { createRuns } from "../app/runs.mjs";
import { createQA } from "../app/qa.mjs";
import { validateModel } from "../app/validation.mjs";
import { judge } from "../app/inuse.mjs";
import { snapshot } from "../app/snapshot.mjs";
import { smallerBatch } from "../app/optimise.mjs";

const data = fs.mkdtempSync(path.join(os.tmpdir(), "ft-safety-"));
const runs = createRuns({ settings:{dataDir:data} });
const corpora = {need:id=>({id}), dirOf:()=>data};
const qa = createQA({corpora, runs, settings:{}});
const row = file => fs.readFileSync(path.join(data,file),"utf8").trim().split("\n").filter(Boolean);
const settle = () => new Promise(resolve => setImmediate(resolve));
try {
  qa.add("c",Array.from({length:16},(_,i)=>({by:"model",source:"source"+Math.floor(i/2),question:"test"+i,answer:"answer",status:"approved"})));
  const make = mode => qa.calls.qaRows({corpusId:"c",data,mode,licenceNeeded:true});
  await make("only");
  const held = row("held.jsonl");
  assert.ok(held.length >= 2);
  const train = row("train.jsonl");
  assert.equal(train.length+held.length,16);
  const source = s=>Math.floor(Number(JSON.parse(s).messages[0].content.slice(4))/2);
  assert.ok(!train.some(r=>held.map(source).includes(source(r))));
  qa.typed("c",{question:"one more",answer:"yes"});
  await make("only");
  assert.ok(held.every(r=>row("held.jsonl").includes(r)));
  fs.writeFileSync(path.join(data,"manifest.json"),JSON.stringify({keys:[],parts:{train:{docs:0}}}));
  await make("mix");
  assert.ok(held.every(r=>!row("train.jsonl").includes(r)));
  console.log("PASS  held sources remain isolated across approvals and methods");

  const dir = path.join(data,"snapshot");
  fs.mkdirSync(dir);
  fs.writeFileSync(path.join(dir,"manifest.json"),'{"keys":[]}');
  fs.writeFileSync(path.join(dir,"train.jsonl"),"test");
  const sealed = await snapshot({data:dir});
  await snapshot({data:dir},sealed.digest);
  fs.chmodSync(path.join(dir,"train.jsonl"),0o644);
  fs.appendFileSync(path.join(dir,"train.jsonl"),"changed");
  await assert.rejects(snapshot({data:dir},sealed.digest));
  fs.writeFileSync(path.join(dir,"adapter_config.json"),'{"peft_type":"LORA"}');
  assert.throws(()=>validateModel(dir,true));
  fs.writeFileSync(path.join(dir,"adapter_model.safetensors"),"partial");
  assert.throws(()=>validateModel(dir,true));
  assert.equal(judge({held:{before:1,after:NaN},ordinary:{before:1,after:1}}).ok,false);
  assert.deepEqual(smallerBatch(["--batch","5","--accum","1"]),["--batch","1","--accum","5"]);
  console.log("PASS  snapshot integrity, absent and partial weights, invalid scores and odd batch sizes");

  const fixture = path.join(data,"fixture");
  const output = path.join(fixture,"model");
  fs.mkdirSync(path.join(output,"checkpoints","checkpoint-2"), {recursive:true});
  fs.writeFileSync(path.join(output,"checkpoints","checkpoint-2","weights"),"small");
  fs.writeFileSync(path.join(output,"model-Q8_0.gguf"),"GGUF");
  fs.writeFileSync(path.join(output,"private.txt"),"skip");
  const local = {load:()=>({status:"done",type:"finetune"}),dirOf:()=>fixture};
  const copies = path.join(data,"copies");
  const save = name => checkpoints(local,"demo",copies,{name});
  assert.ok(await freeBytes(data) > 0);
  assert.deepEqual((await checkpoints(local,"demo",copies)).items,[
    {name:"checkpoint-2",bytes:5},{name:"model-Q8_0.gguf",bytes:4}]);
  await assert.rejects(save("../private.txt"),/Unknown checkpoint/);
  await assert.rejects(checkpoints(local,"demo",local.dirOf(),{name:"checkpoint-2"}),/outside/);
  const copy = await save("checkpoint-2");
  assert.equal(fs.readFileSync(path.join(copy.saved,"checkpoint-2","weights"),"utf8"),"small");
  assert.notEqual(copy.saved,(await save("checkpoint-2")).saved);
  console.log("PASS  local checkpoint inventory and separate copies without overwrites");

  const order = [];
  runs.calls.step = ({name}) => {order.push(name); if (name==="check" && order.length===3) throw Error("short download");};
  const job = (...names) => runs.create({type:"test",lane:"train",info:{remote:{isolated:true}},steps:()=>names.map(name=>({name,call:"step",args:{name}}))});
  const first = job("train","fetch","check");
  await settle();
  assert.equal(first.status,"failed");
  runs.resume(first.id);
  await settle();
  assert.deepEqual(order,["train","fetch","check","fetch","check"]);
  assert.equal(first.status,"done");
  runs.queue({paused:true});
  const a = job("a"), b = job("b");
  runs.queue({id:b.id,direction:-1});
  assert.equal(runs.queue().items[0].id,b.id);
  runs.queue({id:b.id,when:new Date(Date.now()+60000).toISOString()});
  runs.queue({paused:false});
  await settle();
  assert.equal(a.status,"done");
  assert.equal(b.status,"queued");
  runs.queue({id:b.id,when:""});
  await settle();
  assert.equal(b.status,"done");
  console.log("PASS  retry downloads without retraining, pause, reorder and delayed start");
} finally {
  fs.rmSync(data,{recursive:true,force:true});
}
