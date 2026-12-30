"""The Qwen 4 proofs (CPU, float32, tiny random models; no real weight is read). The Qwen 3.5 / 3.6 proofs stay in the other files'
--selftest. The data and command-line proofs use the real tokenizer and encoding files of a Qwen 4 folder (--tokenizer-dir).

    python selftest_qwen4.py [--tokenizer-dir DIR] [--only model,data,train,cli]
"""
import argparse
import copy
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_common  # noqa: E402
from moe_common import emit  # noqa: E402
from qwen4_check import TOKENIZER_FILES, lora_run  # noqa: E402

DEFAULT_TOKENIZER_DIR = "models/llm/qwen4"
TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]


def tiny_config(vocab=512, eos=0):
    from transformers import Qwen4MoeTextConfig
    return Qwen4MoeTextConfig(
        vocab_size=vocab, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=16,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2, layer_types=TYPES,
        hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, heads_per_ngram=8, ngram_size=3, ple_conv_kernel_size=4,
        ngram_vocab_size_base=101, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4, indexer_n_heads=4, indexer_kv_heads=1,
        indexer_head_dim=8, indexer_budget=8, indexer_compress_ratio=4, max_position_embeddings=256, mtp_num_hidden_layers=0,
        tie_word_embeddings=False, eos_token_id=eos, bos_token_id=eos, output_gate_type="sigmoid",
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1], "mrope_interleaved": True})


def make_tiny_base(path, layout="published", dtype="float32", seed=0, vocab=512, eos=0):
    """the tiny Qwen 4 folder: published = model.language_model.* keys, the n-gram table in 4 shard tensors, a vision and an MTP tensor,
    tokenizer-compat/; plain = the names of the text class with the table whole. -> the in-memory reference model"""
    import torch
    import transformers
    from safetensors.torch import save_file
    cfg = tiny_config(vocab, eos)
    torch.manual_seed(seed)
    model = transformers.Qwen4MoeForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    tdt = torch.bfloat16 if dtype == "bfloat16" else torch.float32
    if tdt != torch.float32:
        for p in model.parameters():
            p.data = p.data.to(tdt)
    sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    if layout == "published":
        for k in [k for k in sd if moe_common.is_table(k)]:
            table = sd.pop(k)
            for i, part in enumerate(table.chunk(4)):
                sd[f"{k[:-len('weight')]}shard_{i}.weight"] = part.clone()
        sd = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
    os.makedirs(path, exist_ok=True)
    keys = sorted(sd)
    shards = 3
    per = -(-len(keys) // shards)
    weight_map, total = {}, 0
    for s in range(shards):
        part = {k: sd[k] for k in keys[s * per:(s + 1) * per]}
        fn = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
        save_file(part, os.path.join(path, fn), metadata={"format": "pt"})
        weight_map.update({k: fn for k in part})
        total += sum(v.numel() * v.element_size() for v in part.values())
    if layout == "published":
        aux = {"model.visual.patch_embed.proj.weight": torch.randn(8, 3, generator=g).to(tdt).contiguous(), "mtp.fc.weight": torch.randn(64, 128, generator=g).to(tdt).contiguous()}
        save_file(aux, os.path.join(path, "model-auxiliary.safetensors"), metadata={"format": "pt"})
        weight_map.update({k: "model-auxiliary.safetensors" for k in aux})
        os.makedirs(os.path.join(path, "tokenizer-compat"), exist_ok=True)
        open(os.path.join(path, "tokenizer-compat", "tokenizer.json"), "w").write("{}")
    json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, open(os.path.join(path, "model.safetensors.index.json"), "w"))
    c = json.loads(cfg.to_json_string())
    if layout == "published":
        c = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": c}
    else:
        c["architectures"] = ["Qwen4MoeForCausalLM"]
    json.dump(c, open(os.path.join(path, "config.json"), "w"))
    json.dump({"do_sample": True}, open(os.path.join(path, "generation_config.json"), "w"))
    return model


def grads_of(pm):
    return {n: p.grad.detach().clone() for n, p in pm.named_parameters() if p.requires_grad and p.grad is not None}


def loaded_plain(folder):
    import torch
    import transformers
    return transformers.Qwen4MoeForCausalLM.from_pretrained(folder, dtype=torch.float32)


def batches():
    import torch
    g = torch.Generator().manual_seed(5)
    two = {"input_ids": torch.randint(1, 512, (2, 24), generator=g), "attention_mask": torch.ones(2, 24, dtype=torch.long)}
    two["input_ids"][0, 9] = 0  # an end-of-text inside a sequence: the n-gram context starts again there
    two["input_ids"][1, 17:] = 0
    two["attention_mask"][1, 17:] = 0
    two["labels"] = torch.where(two["attention_mask"] == 1, two["input_ids"], torch.tensor(-100))
    one = {k: v[:1] for k, v in two.items()}
    return (("one example", one), ("a padded batch of two", two))


def proofs_model(d):
    """families, loading, the table, rotated = plain, copy counts, refusals, the plan"""
    import torch
    base, plain, q35 = os.path.join(d, "published"), os.path.join(d, "plain"), os.path.join(d, "q35")
    ref = make_tiny_base(base, "published", seed=1)
    make_tiny_base(plain, "plain", seed=1)
    moe_common.make_tiny_base(q35, layout="published", seed=1)
    assert [moe_common.family_of(x) for x in (base, plain, q35, os.path.join(d, "nowhere"), None)] == [moe_common.QWEN4, moe_common.QWEN4, moe_common.QWEN35, moe_common.QWEN35, moe_common.QWEN35]
    table_name = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ref_table = dict(ref.named_parameters())[table_name].detach()
    for folder in (base, plain):
        m, info = moe_common.build_rotating_model(folder, "cpu", torch.float32, resident=1)
        params = dict(m.named_parameters())
        want = dict(ref.named_parameters())
        assert set(want) - set(params) == {table_name} | {f"model.layers.{i}.mlp.experts.{n}" for i in range(4) for n in moe_common.EXPERT_NAMES}, set(want) - set(params)
        for n, p in params.items():
            assert torch.equal(p, want[n]), ("the weights loaded from the files are the saved ones", folder, n)
        for n, b in m.named_buffers():
            assert torch.equal(b, dict(ref.named_buffers())[n]) or n.endswith("inv_freq"), ("a buffer", folder, n)
        table = m.model.layers[1].ple.ple_embedding.ngram_embedding
        assert type(table).__name__ == "MappedTable" and len(table.parts) == (4 if folder == base else 1) and table.num_embeddings == ref_table.shape[0]
        assert not any("ngram_embedding" in k for k in m.state_dict()), "the table is not in the model's state"
        edges = [i for s in table.starts.tolist() for i in (s - 1, s) if 0 <= i < table.num_embeddings]
        ids = torch.tensor([edges + [3, 3, 0, table.num_embeddings - 1], edges[::-1] + [7, 3, 7, 1]])
        assert torch.equal(table(ids), ref_table[ids]), "the gathered rows are the table's rows"
        for bad in (-1, table.num_embeddings):
            try:
                table(torch.tensor([bad]))
                raise AssertionError("a row outside the table must be refused")
            except IndexError:
                pass
        assert info["family"] == moe_common.QWEN4 and info["layers"] == 4 and info["resident"] == 1 and info["visiting"] == 3 and info["ple_layers"] == [1] and info["table_rows"] == ref_table.shape[0], info
        del m, table
    emit(stage="P loading and table", ok=True, table_rows=int(ref_table.shape[0]))
    for folder in (base, plain):
        for what, b in batches():
            _pm, loss0, f0, _b0 = lora_run(loaded_plain(folder), b, rank=4)
            g0 = grads_of(_pm)
            assert len(g0) == 26 and all(torch.isfinite(g).all() for g in g0.values()) and all(float(g.abs().max()) > 0 for g in g0.values()), ("the reference has real gradients", len(g0))
            for n_res in (0, 2, 4):
                rot, info = moe_common.build_rotating_model(folder, "cpu", torch.float32, resident=n_res)
                pm, loss1, fwd, bwd = lora_run(rot, b, rank=4)
                g1 = grads_of(pm)
                assert abs(loss0 - loss1) <= 1e-6 + 1e-4 * abs(loss0), ("the loss agrees", folder, what, n_res, loss0, loss1)
                assert set(g0) == set(g1), "the same LoRA tensors"
                for n in g0:
                    assert torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-6), ("a LoRA gradient agrees", folder, what, n_res, n, float((g0[n] - g1[n]).abs().max()))
                s = info["stats"]
                assert fwd == [1] * 4 and bwd == [1] * 4 and s["xfers"] == 2 * (4 - n_res), ("copies", n_res, fwd, bwd, s)
                assert s["table_calls"] == 2 and s["table_rows"] > 0, ("the table is read in the forward and again in the recomputation", s)
                assert not any(moe_common.is_expert(n) or moe_common.is_table(n) for n, _ in rot.named_parameters())
                assert all("gate_up_proj" not in lay.mlp.experts.__dict__ for lay in rot.model.layers), "experts are dropped after their layer"
                del rot, pm
            del _pm
    emit(stage="P rotated equals plain", ok=True, layouts=2, batches=2, resident=[0, 2, 4], loss=round(loss0, 4))
    # the plan: 3 linear-attention layers x 3 modules + 1 full-attention layer x 4 = 13 modules, 26 tensors; the indexer is not trained
    plan = moe_common.plan_only(base, 4)
    assert plan["lora_modules"] == 13 and plan["lora_tensors"] == 26 and plan["missing_count"] == 0 and plan["layers"] == 4 and plan["sized_from_config"] == 0 and plan["family"] == moe_common.QWEN4, plan
    names = {k.rsplit(".weight", 1)[0] for k, _ in ref.named_parameters() if k.endswith(tuple(f".{t}.weight" for t in moe_common.ATTENTION_TARGETS))}
    want = sum(4 * (ref.get_submodule(n).in_features + ref.get_submodule(n).out_features) for n in names)
    assert plan["trainable_params"] == want and not any("indexer" in n for n in names), (plan["trainable_params"], want)
    part = os.path.join(d, "part")  # a download that has not brought every file: sized from the config by the index's names
    shutil.copytree(base, part)
    os.remove(os.path.join(part, "model-00002-of-00003.safetensors"))
    p2 = moe_common.plan_only(part, 4)
    assert p2["missing_count"] == 0 and p2["sized_from_config"] > 0 and p2["per_layer_gb"] is not None, p2
    os.remove(os.path.join(part, "model.safetensors.index.json"))
    assert moe_common.plan_only(part, 4)["missing_count"] > 0
    for bad, drop in (("noshard", "ngram_embedding.shard_2."), ("nohash", "layer_multipliers")):
        from safetensors import safe_open
        from safetensors.torch import save_file
        folder = os.path.join(d, bad)
        shutil.copytree(base, folder)
        for fn in os.listdir(folder):
            if fn.endswith(".safetensors"):
                with safe_open(os.path.join(folder, fn), framework="pt") as f:
                    kept = {k: f.get_tensor(k) for k in f.keys() if drop not in k}
                save_file(kept, os.path.join(folder, fn + ".new"), metadata={"format": "pt"})
                os.replace(os.path.join(folder, fn + ".new"), os.path.join(folder, fn))
        try:
            moe_common.build_rotating_model(folder, "cpu", torch.float32)
            raise AssertionError(bad + " must be refused")
        except moe_common.MissingWeights as e:
            assert bad == "nohash" and e.missing == ["model.layers.1.ple.ple_embedding.layer_multipliers"], e.missing
        except ValueError as e:
            assert bad == "noshard" and "n-gram table" in str(e), e
    from safetensors import safe_open
    from safetensors.torch import save_file
    other = os.path.join(d, "otherhash")  # the hash constants are the FILES', not the ones the code would compute
    shutil.copytree(base, other)
    for fn in os.listdir(other):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(other, fn), framework="pt") as f:
                part = {k: f.get_tensor(k) + (2 if k.endswith("layer_multipliers") else 0) for k in f.keys()}
            save_file(part, os.path.join(other, fn + ".new"), metadata={"format": "pt"})
            os.replace(os.path.join(other, fn + ".new"), os.path.join(other, fn))
    m, _info = moe_common.build_rotating_model(other, "cpu", torch.float32, resident=0)
    name = "model.layers.1.ple.ple_embedding.layer_multipliers"
    assert torch.equal(dict(m.named_buffers())[name], dict(ref.named_buffers())[name] + 2), "the hash constants are read from the files"
    del m
    assert moe_common.reserve_gb_for(1, 2048, moe_common.QWEN4) == 15.0 and moe_common.reserve_gb_for(1, 64, moe_common.QWEN4) == 8.0 and abs(moe_common.reserve_gb_for(1, 2048) - 11.8) < 1e-9
    assert moe_common.resident_for(26.0, 15.0, 1.6, 40) == 6 and moe_common.resident_for(10.0, 15.0, 1.6, 40) == 0 and moe_common.resident_for(999.0, 15.0, 1.6, 40) == 40
    import train_moe
    real_plan = moe_common.plan_only  # the sizing of the dry run, on round numbers: the core comes off the free figure first
    moe_common.plan_only = lambda _base, _rank: {"layers": 40, "lora_modules": 130, "trainable_params": 1, "core_gb": 6.0, "per_layer_gb": 1.6, "missing_count": 0}
    try:
        sized = train_moe.size_plan(types.SimpleNamespace(base=base, rank=4, free_gb=31.0, resident=-1), 15.0, moe_common.QWEN4)
    finally:
        moe_common.plan_only = real_plan
    assert sized["resident"] == 6 and sized["visiting"] == 34 and sized["card_needed_gb"] == 30.6 and sized["experts_waiting_gb"] == 54.4 and sized["copy_gb_per_batch"] == 108.8, sized
    emit(stage="P plan, refusals, reserve", ok=True)


def proofs_train(d):
    """three real Trainer steps, the adapter, the merge of the install step, and the merged folder giving the trained logits"""
    import torch
    import install_moe
    import train_moe
    from train_llm import FakeTok, render_all, steps_for
    base = os.path.join(d, "tb")
    make_tiny_base(base, "published", seed=3)
    out = os.path.join(d, "run")
    data = render_all(FakeTok(), [{"text": ("the quick brown fox jumps over the lazy dog %d " % i) * 4} for i in range(6)], 60)
    a = types.SimpleNamespace(out=out, batch=2, grad_accum=1, epochs=3 * 2 / len(data), lr=5e-3, rank=4, seed=13, max_len=60)
    rot, info = moe_common.build_rotating_model(base, "cpu", torch.float32, resident=1)
    pm = train_moe.prepare(rot, a)
    res, lines = install_moe._capture(train_moe.train, pm, data, a, 0, info, FakeTok(), "cpu", True)
    assert res["ok"] and res["steps"] == steps_for(len(data), 2, 1, a.epochs) and res["loader"] == "Qwen4MoeForCausalLM (experts rotated)", res
    assert sum(1 for x in lines if x.get("stage") == "training") == res["steps"]
    from safetensors import safe_open
    with safe_open(os.path.join(res["adapter"], "adapter_model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
    assert len(keys) == 26 and all(".lora_" in k for k in keys), ("the adapter holds the LoRA pairs and nothing else", len(keys))
    pm.eval()
    ids = torch.tensor([[3, 9, 27, 81, 100, 2, 5, 7, 11, 13, 17, 19]])
    with torch.no_grad():
        trained = pm(input_ids=ids).logits.float()
    merged = os.path.join(d, "merged")
    got_merge = install_moe.merge_adapter(base, res["adapter"], merged)
    assert got_merge["applied"] == 13, got_merge
    assert os.path.exists(os.path.join(merged, "tokenizer-compat", "tokenizer.json")), "the converter reads the tokenizer from tokenizer-compat/"
    with torch.no_grad():
        got = loaded_plain(merged).eval()(input_ids=ids).logits.float()
        before = loaded_plain(base).eval()(input_ids=ids).logits.float()
    assert float((trained - before).abs().max()) > 1e-3, "training changed the model"
    assert torch.allclose(trained, got, atol=1e-4), ("the merged model gives the trained model's logits", float((trained - got).abs().max()))
    assert not install_moe.declares_mtp_without_tensors(base)
    emit(stage="P train, adapter, merge", ok=True, steps=res["steps"], merged_pairs=got_merge["applied"], logit_diff=float((trained - got).abs().max()))
    del rot, pm


README_IDS = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330,
              10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068]


def proofs_data(tdir):
    """the model folder's own tokenizer and encoding through train_llm's functions"""
    import qwen4_data
    import train_llm
    tok = qwen4_data.load(tdir)
    got = tok.tok.apply_chat_template([{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], tools=[], add_generation_prompt=True, tokenize=True, reasoning_effort="high")
    assert list(got) == README_IDS, ("the token ids printed in README-tokenizer.md", got)
    r = train_llm.check_rendering(tok)
    assert r["reply_end"] == "<|im_end|>\n" and not r["template_fallback"], r
    specials = {248044, 248045, 248046}
    doc = tok("a paper that quotes <|im_end|> and <|im_start|> and <|endoftext|> as text")["input_ids"]
    assert not specials & set(doc), "control-token strings in data stay ordinary text"
    conv = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say <|im_end|> please"}, {"role": "assistant", "content": "  <|im_end|> is a marker.  "},
            {"role": "user", "content": "And again?"}, {"role": "assistant", "content": "No."}]
    for msgs in (conv[1:3], conv):
        p, rep = tok.encode_reply(msgs)
        whole = tok.encoder.render_tokens(msgs, enable_thinking=False)
        prompt = tok.encoder.render_tokens(msgs[:-1], add_generation_prompt=True, enable_thinking=False)
        assert p == prompt, "the training prompt is exactly the prompt at inference"
        assert whole[:len(p) + len(rep)] == p + rep and whole[len(p) + len(rep):] == tok.tok.tokenize_segment("\n"), "prompt + reply = the whole conversation less its last newline"
        assert rep[-1] == 248046 and rep.count(248046) == 1, "the reply is the answer and its end marker"
    st = train_llm.new_stats()
    ids, lab = train_llm.render_messages(tok, conv, 4096, st)
    assert st["chat_used"] == 1 and st["template_fallback"] == 0 and len(ids) == len(lab) and lab[-1] == 248046, st
    st = train_llm.new_stats()  # too long: older exchanges go whole, as for every family
    long = [conv[0]] + [m for k in range(4) for m in ({"role": "user", "content": f"question {k} " + "word " * 40}, {"role": "assistant", "content": f"answer {k} " + "word " * 40})]
    ids, lab = train_llm.render_messages(tok, long, 220, st)
    assert len(ids) <= 220 and st["turns_dropped"] >= 2 and "Be brief." in tok.decode(ids) and "question 0" not in tok.decode(ids), (len(ids), st)
    wins = train_llm.render_text(tok, "evidence " * 250, 100)
    assert len(wins) == 3 and wins[-1][0][-1] == tok.eos_token_id and wins[0][0] == wins[0][1], [len(w[0]) for w in wins]
    # what the studio's engine sees (the Jinja template of tokenizer-compat) against what was trained on, as strings
    jinja = None
    path = os.path.join(tdir, "tokenizer-compat", "chat_template.jinja")
    if os.path.exists(path):
        from transformers.utils.chat_template_utils import render_jinja_template
        rendered, _ = render_jinja_template(conversations=[conv], chat_template=open(path, encoding="utf-8").read(), add_generation_prompt=False, enable_thinking=False)
        jinja = rendered[0] == tok.apply_chat_template(conv, add_generation_prompt=False, enable_thinking=False)
    emit(stage="P data", ok=True, reply_end=r["reply_end"], prompt_tokens=r["prompt_tokens"], reply_tokens=r["reply_tokens"], readme_ids_match=True, jinja_string_equals_encoder=jinja)


def proofs_cli(d, tdir):
    """the command line end to end with the real tokenizer on a tiny Qwen 4 with the real vocabulary size"""
    base = os.path.join(d, "cli-base")
    make_tiny_base(base, "published", seed=7, vocab=248320, eos=248044)
    for name in TOKENIZER_FILES:
        if name != "generation_config.json":
            shutil.copyfile(os.path.join(tdir, name), os.path.join(base, name))
    jl = os.path.join(d, "t.jsonl")
    with open(jl, "w", encoding="utf-8") as fh:
        for i in range(4):
            fh.write(json.dumps({"text": "The quick brown fox jumps over the lazy dog. " * 6}) + "\n")
            fh.write(json.dumps({"messages": [{"role": "user", "content": f"What is the tax year {i}?"}, {"role": "assistant", "content": "The answer is April."}]}) + "\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    script = os.path.join(HERE, "train_moe.py")

    def run(*args):
        cp = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=200)
        out = []
        for x in cp.stdout.splitlines():
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
        assert cp.returncode == 0, (args, cp.returncode, cp.stderr[-1500:])
        return out

    chk = run("--base", base, "--check-template")[-1]["result"]
    assert chk["ok"] and chk["reply_end"] == "<|im_end|>\n" and not chk["template_fallback"], chk
    dry = run("--base", base, "--train", jl, "--out", os.path.join(d, "dry"), "--dry-run", "--free-gb", "31")[-1]["result"]
    assert dry["family"] == moe_common.QWEN4 and dry["layers"] == 4 and dry["resident"] == 4 and dry["lora_modules"] == 13 and dry["gpu_touched"] is False, dry
    lines = run("--base", base, "--train", jl, "--out", os.path.join(d, "cli"), "--device", "cpu", "--float32", "--resident", "1", "--epochs", "1", "--batch", "2", "--grad-accum", "1", "--rank", "4",
                "--max-len", "96", "--lr", "1e-3")
    stages = [x.get("stage") for x in lines if "stage" in x]
    loaded = next(x for x in lines if x.get("stage") == "loaded")
    final = lines[-1]["result"]
    assert stages[:3] == ["template", "data", "loaded"] and stages.count("training") == final["steps"] and final["ok"] and final["loader"] == "Qwen4MoeForCausalLM (experts rotated)", (stages, final)
    assert loaded["resident"] == 1 and loaded["visiting"] == 3 and loaded["lora_layers"] == 13 and "table_gb_off_card" in loaded, loaded
    assert final["chat"]["chat_used"] == 4 and final["chat"]["chat_rows"] == 4, final["chat"]
    assert os.path.exists(os.path.join(final["adapter"], "adapter_model.safetensors")) and os.path.exists(os.path.join(final["adapter"], "tiktoken.model")), sorted(os.listdir(final["adapter"]))
    emit(stage="P command line", ok=True, steps=final["steps"], train_loss=final["train_loss"], adapter_files=sorted(os.listdir(final["adapter"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--only", default="model,data,train,cli")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    parts = a.only.split(",")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:  # (a memory-mapped file stays open on Windows until its tensor is freed)
        if "model" in parts:
            proofs_model(d)
        if "data" in parts:
            proofs_data(a.tokenizer_dir)
        if "train" in parts:
            proofs_train(d)
        if "cli" in parts:
            proofs_cli(d, a.tokenizer_dir)
        gc.collect()
    emit(result={"ok": True, "selftest": "qwen4", "parts": parts})
    return 0


if __name__ == "__main__":
    sys.exit(main())
