"""Proves on tiny random models, on the processor only (no graphics card), that the trainers:
  * start from an adapter that is in use (the score before the second run equals the score after the first),
  * stop part-way, save, and carry on later,
  * write the two scores "Use this one" compares,
and that a from-scratch model split across processes (as across cards) learns, saves in pieces, carries on and can be
read back. Run:  <python with torch, transformers, peft>  tests/test_trainers_cpu.py [moe|dense|pairs|scratch]
"""
import json
import os
import socket
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ENV = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8")


def run(script, *args):
    cp = subprocess.run([sys.executable, script] + list(args), capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV)
    lines = []
    for line in cp.stdout.splitlines():
        try:
            lines.append(json.loads(line))
        except ValueError:
            pass
    result = next((x["result"] for x in reversed(lines) if "result" in x), None)
    assert cp.returncode == 0 and result and result.get("ok"), (script, args, cp.returncode, cp.stdout[-3000:], cp.stderr[-3000:])
    return result, lines


def jsonl(path, texts):
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")


def tiny_tokenizer(folder):
    """a small real tokenizer with a chat template, saved into the tiny model's folder"""
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(["the quick brown fox jumps over the lazy dog", "a slow green turtle walks under the busy bridge", "hello world user assistant"] * 20,
                           trainers.BpeTrainer(vocab_size=400, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    fast.save_pretrained(folder)


def qwen_moe():
    trainer = os.path.join(ROOT, "trainers", "qwen4", "train_moe.py")
    sys.path.insert(0, os.path.join(ROOT, "trainers", "qwen4"))
    import moe_common
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        base = os.path.join(d, "base")
        moe_common.make_tiny_base(base, layout="published", seed=1)
        tiny_tokenizer(base)
        train, held = os.path.join(d, "train.jsonl"), os.path.join(d, "held.jsonl")
        jsonl(train, ["the quick brown fox jumps over the lazy dog. " * 6] * 6)
        jsonl(held, ["a slow green turtle walks under the busy bridge. " * 6] * 3)
        common = ["--base", base, "--train", train, "--device", "cpu", "--float32", "--resident", "1", "--batch", "2", "--grad-accum", "1", "--max-len", "64",
                  "--rank", "4", "--lr", "0.05", "--eval", "held=" + held, "--eval", "ordinary=" + train, "--eval-max-len", "64", "--eval-batch", "2"]
        first = os.path.join(d, "first")
        r1, _ = run(trainer, "--out", first, "--epochs", "1", *common)
        assert r1["finished"] and os.path.exists(os.path.join(first, "adapter", "adapter_config.json")), r1
        before = json.load(open(os.path.join(first, "eval-before.json")))
        after = json.load(open(os.path.join(first, "eval-after.json")))
        assert after["ordinary"]["loss"] < before["ordinary"]["loss"], ("training lowers the loss on what it trained on", before, after)
        # carry on from the first adapter, in two legs
        second = os.path.join(d, "second")
        more = ["--out", second, "--epochs", "2", "--save-steps", "1", "--resume", "--init-adapter", os.path.join(first, "adapter"), *common]
        leg, _ = run(trainer, *more, "--max-seconds", "0.001")
        assert leg["finished"] is False and not os.path.exists(os.path.join(second, "adapter")), ("a short leg saves and leaves no adapter", leg)
        start = json.load(open(os.path.join(second, "eval-before.json")))
        assert abs(start["held"]["loss"] - after["held"]["loss"]) < 1e-4, ("the second run starts exactly where the first ended", start, after)
        r2, lines = run(trainer, *more)
        assert r2["finished"] and r2["started_at_step"] >= 1 and any("carrying on from the save" in str(x.get("message", "")) for x in lines), r2
        assert json.load(open(os.path.join(second, "eval-before.json"))) == start, "the starting score is kept from the first leg"
        assert os.path.exists(os.path.join(second, "eval-after.json"))
        # the STOP file ends a leg at the next step, with a save
        third = os.path.join(d, "third")
        os.makedirs(third)
        open(os.path.join(third, "STOP"), "w").close()
        r3, _ = run(trainer, "--out", third, "--epochs", "1", "--save-steps", "100", *common)
        assert r3["finished"] is False and r3["step"] == 1, r3
    print("ok  qwen (mixture of experts): start from the adapter in use, legs, stop file, both scores")


def dense():
    import torch
    import transformers
    trainer = os.path.join(ROOT, "trainers", "dense", "train_llm.py")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        base = os.path.join(d, "base")
        torch.manual_seed(1)
        cfg = transformers.LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=256, tie_word_embeddings=False)
        transformers.LlamaForCausalLM(cfg).save_pretrained(base)
        tiny_tokenizer(base)
        train, held = os.path.join(d, "train.jsonl"), os.path.join(d, "held.jsonl")
        jsonl(train, ["the quick brown fox jumps over the lazy dog. " * 6] * 6)
        jsonl(held, ["a slow green turtle walks under the busy bridge. " * 6] * 3)
        common = ["--base", base, "--train", train, "--device", "cpu", "--batch", "2", "--grad-accum", "1", "--max-len", "64", "--rank", "4", "--lr", "0.05",
                  "--eval", "held=" + held, "--eval", "ordinary=" + train, "--eval-max-len", "64", "--eval-batch", "2"]
        first = os.path.join(d, "first")
        r1, _ = run(trainer, "--out", first, "--epochs", "1", *common)
        assert r1["finished"] and r1["scores"]["ordinary"]["loss"] < json.load(open(os.path.join(first, "eval-before.json")))["ordinary"]["loss"], r1
        second = os.path.join(d, "second")
        more = ["--out", second, "--epochs", "2", "--save-steps", "1", "--resume", "--init-adapter", os.path.join(first, "adapter"), *common]
        leg, _ = run(trainer, *more, "--max-seconds", "0.001")
        assert leg["finished"] is False and not os.path.exists(os.path.join(second, "adapter")), leg
        start = json.load(open(os.path.join(second, "eval-before.json")))
        assert abs(start["held"]["loss"] - r1["scores"]["held"]["loss"]) < 1e-4, ("the second run starts where the first ended", start, r1["scores"])
        r2, lines = run(trainer, *more)
        assert r2["finished"] and any("carrying on from the save" in str(x.get("message", "")) for x in lines), r2
        # every weight: the add-on in use is folded in first, it stops and carries on, and a whole model comes out
        third = os.path.join(d, "third")
        whole = ["--out", third, "--full", "--epochs", "2", "--save-steps", "1", "--resume", "--init-adapter", os.path.join(first, "adapter"), *common]
        whole[whole.index("--lr") + 1] = "0.002"
        leg, _ = run(trainer, *whole, "--max-seconds", "0.001")
        assert leg["finished"] is False and not os.path.exists(os.path.join(third, "full")), leg
        start = json.load(open(os.path.join(third, "eval-before.json")))
        assert abs(start["held"]["loss"] - r1["scores"]["held"]["loss"]) < 1e-3, ("full training starts from the base with the add-on folded in", start, r1["scores"])
        r3, _ = run(trainer, *whole)
        made = os.path.join(third, "full")
        assert r3["finished"] and r3["full"] == made and r3["scores"]["ordinary"]["loss"] < start["ordinary"]["loss"], r3
        assert all(os.path.exists(os.path.join(made, n)) for n in ("config.json", "tokenizer_config.json")) and any(n.endswith(".safetensors") for n in os.listdir(made)), os.listdir(made)
        assert not os.path.exists(os.path.join(made, "adapter_config.json"))
        # an add-on trained on top of that whole model starts exactly where it ended
        on_top = os.path.join(d, "fourth")
        run(trainer, "--out", on_top, "--epochs", "1", *[made if x == base else x for x in common])
        start = json.load(open(os.path.join(on_top, "eval-before.json")))
        assert abs(start["held"]["loss"] - r3["scores"]["held"]["loss"]) < 1e-3, (start, r3["scores"])
    print("ok  dense chat model: start from the adapter in use, legs, both scores; full training makes a whole model")


def pairs():
    """The writer of questions and answers: what it takes from a reply, and that it only asks this computer."""
    import http.server
    import threading
    writer = os.path.join(ROOT, "trainers", "dense", "make_qa.py")
    sys.path.insert(0, os.path.join(ROOT, "trainers", "dense"))
    from make_qa import pairs_in
    reply = '<think>[no]</think>Here: [{"question": "When does the tax year start?", "answer": "On 6 April."}, {"question": "What does the passage say?", "answer": "x"}, {"question": "Which form is used?", "answer": ""}] done'
    assert pairs_in(reply, 3) == [("When does the tax year start?", "On 6 April.")], pairs_in(reply, 3)
    assert pairs_in("I cannot help with that.", 3) == [] and pairs_in("[{broken", 3) == []
    asked = []

    class Model(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        passages, out = os.path.join(d, "passages.jsonl"), os.path.join(d, "pairs.jsonl")
        with open(passages, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "a.txt", "licensed": True, "text": "The tax year starts on 6 April."}) + "\n")
        got, _ = run(writer, "--server", "http://127.0.0.1:%d/v1" % server.server_address[1], "--model", "m", "--passages", passages, "--out", out)
        row = json.loads(open(out, encoding="utf-8").read())
        assert got["pairs"] == 1 and row["source"] == "a.txt" and row["licensed"] is True and "6 April" in asked[0]["messages"][0]["content"], (got, row)
        refused = subprocess.run([sys.executable, writer, "--server", "http://example.com/v1", "--model", "m", "--passages", passages, "--out", out], capture_output=True, text=True, env=ENV)
        assert refused.returncode != 0 and "only a model server on this computer" in refused.stdout, refused.stdout
    server.shutdown()
    print("ok  questions and answers: only readable pairs are kept, and only this computer is asked")


def scratch():
    """From scratch at a size of your own: the count is exact, and split across processes it behaves like one."""
    import numpy as np
    import torch
    import transformers
    folder = os.path.join(ROOT, "trainers", "scratch")
    sys.path.insert(0, folder)
    import common
    import train as trainer_module

    shapes = {"dense": "dense,64,2,4,128,0,0,0", "moe": "moe,64,3,4,128,8,2,32"}
    for text in shapes.values():
        shape = common.shape_of("custom", text)
        with torch.device("meta"):
            built = transformers.AutoModelForCausalLM.from_config(trainer_module.build_config(shape, 400, 64))
        assert sum(p.numel() for p in built.parameters()) == common.param_count(shape, 400), text

    def go(script, *args, alone=False):
        env = dict(ENV, OMP_NUM_THREADS="1")
        if alone:  # the split way of working, with one process
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                env.update(RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(s.getsockname()[1]), USE_LIBUV="0")
        cp = subprocess.run([sys.executable, os.path.join(folder, script)] + [str(x) for x in args], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=env, timeout=1200)
        lines = [x for x in cp.stdout.splitlines() if x.startswith("{") and '"program"' in x]
        result = json.loads(lines[-1]) if lines else {}
        assert cp.returncode == 0 and result.get("ok"), (script, args, cp.returncode, cp.stdout[-2000:], cp.stderr[-4000:])
        return result

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        tok, packed = os.path.join(d, "tok"), os.path.join(d, "packed")
        tiny_tokenizer(tok)
        os.makedirs(packed)
        words = np.random.default_rng(3)
        for name, n in (("train-000.bin", 6000), ("held.bin", 700)):
            words.integers(0, 40, size=n).astype("uint16").tofile(os.path.join(packed, name))
        with open(os.path.join(packed, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"vocab_size": 400, "dtype": "uint16", "bos": 1, "eos": 2, "train_tokens": 6000,
                       "tokenizer_sha256": common.sha256_file(common.tok_file(tok)),
                       "files": [{"name": "train-000.bin", "split": "train"}, {"name": "held.bin", "split": "held"}]}, f)

        def train(out, shape, batch, procs, *more):
            return go("train.py", "--packed", packed, "--tok", tok, "--out", os.path.join(d, out), "--size", "custom", "--shape", shapes[shape],
                      "--device", "cpu", "--ctx", 32, "--batch", batch, "--lr", "0.01", "--warmup", 0, "--max-steps", 4, "--save-every", 2,
                      "--eval-every", 0, "--log-every", 1, "--eval-windows", 7, "--seed", 5, "--procs", procs, *more, alone=procs == 1)

        for shape in shapes:
            one, two = train(shape + "-1", shape, 4, 1), train(shape + "-2", shape, 2, 2)
            assert two["cards"] == 2 and abs(one["held_loss"] - two["held_loss"]) < 2e-3, (shape, one["held_loss"], two["held_loss"])
            assert os.path.exists(os.path.join(two["checkpoint"], "model.safetensors")), two
            # the finished weights read back, whole on one process and split on two, give the trainer's own figure
            for procs in ("1", "2"):
                seen = go("evalppl.py", "--ckpt", two["checkpoint"], "--packed", packed, "--windows", 7, "--ctx", 32, "--batch", 2,
                          "--device", "cpu", "--procs", procs)
                assert abs(seen["loss"] - two["held_loss"]) < 2e-3, (shape, procs, seen["loss"], two["held_loss"])

        # stopped part-way and carried on, it ends where an unbroken run ends
        half_way = train("legs", "moe", 2, 2, "--max-seconds", "0.001")
        assert half_way["stopped"] and half_way["step"] < 4, half_way
        done = train("legs", "moe", 2, 2, "--resume")
        whole = json.load(open(os.path.join(d, "moe-2", "ckpt-4", "state.json")))
        assert done["step"] == 4 and abs(done["held_loss"] - whole["held_loss"]) < 2e-3, (done, whole)
        # half precision, and passes that work things out twice
        light = train("half", "moe", 2, 2, "--precision", "half", "--checkpointing", "on")
        assert light["held_loss"] < 6.5, light
    print("ok  from scratch at any size: exact count; split across 2 processes it matches 1, saves in pieces, carries on, reads back")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "moe"):
        qwen_moe()
    if which in ("all", "dense"):
        dense()
    if which in ("all", "pairs"):
        pairs()
    if which in ("all", "scratch"):
        scratch()
