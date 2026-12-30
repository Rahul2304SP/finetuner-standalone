"""The CPU logic check for Qwen 4 (the counterpart of tools/moe-swap/moe_swap_speed.py --layers 2 --float32 --device cpu): the first N
layers, one forward and one backward pass through the trainer's own loading and rotation code. Pass = a finite loss, every LoRA tensor
with a finite non-zero gradient, each rotated layer's experts copied once in the forward and once in the backward pass. Nothing is saved.

    python qwen4_check.py needs --base DIR [--layers 2]      which weight files the check needs, and which are on this PC
    python qwen4_check.py run   --base DIR [--layers 2] [--tokens 32]
    python qwen4_check.py make  --from DIR --out DIR [--layers 2] [--layer-types full_attention,linear_attention] [--config-only]
        a SYNTHETIC folder: random weights of the real shapes, the real tokenizer, N layers, a tiny n-gram table. It proves the code
        path, not the weights. Run it with `run --base OUT`. About 5.7 GB for 2 layers.

Set CUDA_VISIBLE_DEVICES=-1: this never uses the card (--device is fixed to cpu). The last line is the JSON result.
Exit codes: 0 pass, 1 fail, 3 not run (weight files missing), 4 not run (less than --min-free-gib of free memory).
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_common  # noqa: E402
from moe_common import emit  # noqa: E402

TOKENIZER_FILES = ("tokenizer_config.json", "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py", "generation_config.json")
TEXT = ("A research paper states its question, describes how the data were collected, reports what was measured and says how sure the "
        "authors are about each result. Readers check the method before they trust the conclusion. ")


def shards_needed(base, layers):
    """-> (files the first `layers` layers need, those of them not on this PC, tensors the index does not name). Reads config and index."""
    tcfg = moe_common.text_config_of(base)
    tcfg.num_hidden_layers = layers
    model = moe_common.empty_model(moe_common.QWEN4, tcfg)
    wmap = moe_common.index_names(base)
    names = [n for n, _ in model.named_parameters()] + [n for n, _ in model.named_buffers() if moe_common.is_hash_buffer(n)]
    names += [f"model.layers.{i}.mlp.experts.{n}" for i in range(layers) for n in moe_common.EXPERT_NAMES]
    files, unnamed = set(), []
    for name in dict.fromkeys(names):
        if moe_common.is_table(name):
            keys = moe_common.table_keys(wmap, name)
        else:
            key = moe_common.file_key(wmap, name)
            keys = [key] if key else []
        if not keys:
            unnamed.append(name)
        files.update(wmap[k] for k in keys)
    missing = sorted(f for f in files if not os.path.isfile(os.path.join(base, f)))
    return sorted(files), missing, unnamed


def lora_run(model, ids, rank=16, seed=21):
    """LoRA on the trainer's own targets with a random B (so every LoRA gradient can be non-zero), checkpointing, one forward and one
    backward. -> (model, loss, expert copies per layer in the forward, the same in the backward)"""
    import torch
    from peft import get_peft_model
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    calls = [0] * len(model.model.layers)

    def counter(i):
        def hook(_m, _a):
            calls[i] += 1
        return hook

    handles = [lay.mlp.experts.register_forward_pre_hook(counter(i)) for i, lay in enumerate(model.model.layers)]
    torch.manual_seed(seed)
    pm = get_peft_model(model, moe_common.lora_config(rank, 0.0))
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.01)
    pm.train()
    batch = ids if isinstance(ids, dict) else {"input_ids": ids, "labels": ids}
    loss = pm(**batch).loss
    forward = list(calls)
    loss.backward()
    backward = [c - f for c, f in zip(calls, forward)]
    for h in handles:
        h.remove()
    return pm, float(loss.detach()), forward, backward


def run(a):
    files, missing, unnamed = shards_needed(a.base, a.layers)
    if unnamed or missing:
        emit(result={"ok": False, "not_run": "weight files missing", "needed": files, "missing": missing, "not_in_index": unnamed[:20]})
        return 3
    import psutil
    free = psutil.virtual_memory().available / 2 ** 30
    if free < a.min_free_gib:
        emit(result={"ok": False, "not_run": f"only {free:.1f} GiB of memory is free and {a.min_free_gib} is wanted"})
        return 4
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    t0 = time.time()
    emit(stage="loading", layers=a.layers, free_gib=round(free, 1), needed_files=len(files), torch=torch.__version__, transformers=transformers.__version__)
    model, info = moe_common.build_rotating_model(a.base, "cpu", torch.float32, resident=0, layers=a.layers)
    stats = info["stats"]
    emit(stage="loaded", seconds=round(time.time() - t0, 1), **{k: v for k, v in info.items() if k != "stats"})
    import qwen4_data
    tok = qwen4_data.load(a.base)
    ids = tok(TEXT * 8)["input_ids"][:a.tokens]
    ids = torch.tensor([ids], dtype=torch.long)
    t1 = time.time()
    pm, loss, forward, backward = lora_run(model, ids)
    grads = {n: p.grad for n, p in pm.named_parameters() if p.requires_grad}
    good = [n for n, g in grads.items() if g is not None and bool(torch.isfinite(g).all()) and float(g.abs().max()) > 0]
    kinds = sorted({n.split(".lora_")[0].split(".layers.", 1)[1] for n in grads})
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", mem.rss) / 1e9
    ok = math.isfinite(loss) and len(grads) > 0 and len(good) == len(grads) and forward == [1] * a.layers and backward == [1] * a.layers
    emit(result={"ok": ok, "layers": a.layers, "layer_types": list(model.config.layer_types[:a.layers]), "tokens": int(ids.numel()), "loss": round(loss, 4),
                 "lora_tensors": len(grads), "lora_tensors_with_nonzero_finite_grad": len(good), "without": sorted(set(grads) - set(good))[:20], "lora_modules": kinds,
                 "expert_copies_forward_per_layer": forward, "expert_copies_backward_per_layer": backward, "copies": stats["xfers"], "copy_gb": round(stats["xfer_gb"], 2),
                 "table_lookups": stats.get("table_calls"), "table_rows_read": stats.get("table_rows"), "table_rows_total": info.get("table_rows"),
                 "forward_backward_s": round(time.time() - t1, 1), "total_s": round(time.time() - t0, 1), "peak_working_set_gb": round(peak, 2), "base": a.base})
    return 0 if ok else 1


def make(a):
    import torch
    from safetensors.torch import save_file
    with open(os.path.join(a.source, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    tc = cfg["text_config"]
    types = a.layer_types.split(",") if a.layer_types else tc["layer_types"][:a.layers]
    if len(types) != a.layers:
        raise SystemExit("--layer-types must name one kind for each of --layers")
    tc.update(num_hidden_layers=a.layers, layer_types=types, ngram_vocab_size_base=1000, split_ngram_parts=4, mtp_num_hidden_layers=0)
    tc.pop("mtp", None)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1)
    for name in TOKENIZER_FILES:
        shutil.copyfile(os.path.join(a.source, name), os.path.join(a.out, name))
    model = moe_common.empty_model(moe_common.QWEN4, moe_common.text_config_of(a.out))
    buffers = dict(model.named_buffers())
    wanted = [(n, tuple(p.shape)) for n, p in model.named_parameters()]
    # --config-only: the config was rewritten for other layer kinds; the folder keeps the weights it has and gets the ones it lacks
    have = moe_common.st_index(a.out) if a.config_only else {}
    g = torch.Generator().manual_seed(1)
    weight_map = {k: os.path.basename(v[0]) for k, v in have.items()}
    part, size, count = {}, 0, len({v for v in weight_map.values()})

    def flush():
        nonlocal part, size, count
        if part:
            count += 1
            fn = f"model-synthetic-{count:03d}.safetensors"
            save_file(part, os.path.join(a.out, fn), metadata={"format": "pt"})
            weight_map.update({k: fn for k in part})
            part, size = {}, 0

    def add(name, make_tensor):
        nonlocal size
        key = "model.language_model." + name[len("model."):] if name.startswith("model.") else name
        if key in weight_map:
            return
        t = make_tensor()
        part[key] = t
        size += t.numel() * t.element_size()
        if size > 500_000_000:
            flush()

    def init(name, shape):
        t = torch.empty(shape, dtype=torch.bfloat16)
        if name.endswith(("linear_attn.norm.weight", "dt_bias")):
            return t.fill_(1.0)
        if name.endswith("A_log"):
            return torch.empty(shape).uniform_(0.01, 16, generator=g).log_().to(torch.bfloat16)
        if len(shape) == 1:
            return t.zero_()  # the RMS norms use 1 + weight
        return t.normal_(0.0, 0.02, generator=g)

    for name, shape in wanted:
        if moe_common.is_table(name):
            stem, per = name[:-len("weight")], shape[0] // 4
            for i in range(4):
                rows = per if i < 3 else shape[0] - 3 * per
                add(f"{stem}shard_{i}.weight", lambda rows=rows: init(name, (rows, shape[1])))
        else:
            add(name, lambda name=name, shape=shape: init(name, shape))
    for name, value in buffers.items():
        if moe_common.is_hash_buffer(name):
            add(name, lambda value=value: value.clone().contiguous())
    flush()
    with open(os.path.join(a.out, moe_common.INDEX_NAME), "w", encoding="utf-8") as fh:
        json.dump({"metadata": {}, "weight_map": weight_map}, fh)
    gb = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out) if f.endswith(".safetensors")) / 1e9
    emit(result={"ok": True, "synthetic": a.out, "layers": a.layers, "layer_types": types, "tensors": len(weight_map), "gb": round(gb, 2)})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["needs", "run", "make"])
    ap.add_argument("--base")
    ap.add_argument("--from", dest="source")
    ap.add_argument("--out")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--layer-types", default="")
    ap.add_argument("--config-only", action="store_true")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-free-gib", type=float, default=18.0)
    a = ap.parse_args()
    if a.what == "make":
        return make(a)
    if a.what == "needs":
        files, missing, unnamed = shards_needed(a.base, a.layers)
        emit(result={"ok": not unnamed, "layers": a.layers, "needed": files, "on_disk": [f for f in files if f not in missing], "missing": missing, "not_in_index": unnamed[:20]})
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
