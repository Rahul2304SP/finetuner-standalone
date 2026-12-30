"""TASK-277: what train_moe.py, install_moe.py and their tests share, for the sparse Qwen3.5 / 3.6 chat models (35B-A3B, model_type
qwen3_5_moe: 40 layers, 256 experts a layer) and for Qwen 4 35B-A3B (model_type qwen4_moe, 23-Dec-2026).

Qwen 4 differs in three things this file handles (family_of reads config.json): its model class; one more thing that must never go to the
card, the n-gram table of the "PLE" module (about 41 GB at 16 bits, in 128 shard tensors), which is replaced by qwen4_table.MappedTable so
only the rows a batch names are copied; and three integer hash constants of that table that are buffers, not parameters, and are read
from the files. Everything else new in Qwen 4 (hyper-connections, the PLE projections, the sparse-attention indexer) is ordinary frozen
core weight. The LoRA targets are the same attention projections.

The experts are two 3-D tensors a layer (mlp.experts.gate_up_proj and mlp.experts.down_proj), about 90% of the model, and they stay
frozen in LoRA training. So the card holds everything that is not an expert tensor all the time, plus the experts of the first N layers
("resident"); the experts of every other layer wait in the memory-mapped model files and are copied to the card when that layer runs,
then dropped (never copied back: they never change). Per-layer gradient checkpointing makes the backward pass visit one layer at a time,
so each visiting layer is copied twice a step. The method is the one measured on this PC on 1-Dec-2026 (evidence/task-277/reference).

Nothing here changes train_llm.py, install_llm.py or llm_common.py (the dense recipe stays as it was).
"""
import contextlib
import glob
import json
import os
import struct
import time
import warnings

warnings.filterwarnings("ignore", message=".*non-writable.*")

# The card memory kept free for activations, as a table so the figures are in one place: reserve = max(floor, base + per_ktok * batch
# * max_len / 1024), in decimal GB. Measured on the 5090 on 2-Dec-2026 (the allocator's own peak, torch.cuda.max_memory_reserved, above
# the core and the resident experts): 9.43 GB at batch 1 and 17.89 GB at batch 2, both at 2,048 tokens, so about 4.15 GB per 1,000 tokens
# of a batch and about 1 GB that does not grow. base_gb holds that 1 GB and 2.5 GB of headroom: the first sizing (8.9 GB at batch 1) put 11
# layers on the card and ran with the card full to within 0.1 GB. Batch 4 at 2,048 tokens does not fit (33.6 GB; it spilled).
RESERVE = {"floor_gb": 6.0, "base_gb": 3.5, "per_ktok_gb": 4.15}
# Qwen 4: NOT MEASURED YET, an estimate on the careful side. Its residual stream is 4 streams wide (hc_count 4: 8,192 numbers a token), so
# the layer inputs that checkpointing keeps are about 1 GB more per 1,000 tokens than Qwen 3.6's, and the PLE layer adds its own. Set it
# from peak_reserved_gb of the first run on the card.
RESERVE_QWEN4 = {"floor_gb": 8.0, "base_gb": 4.0, "per_ktok_gb": 5.5}

QWEN35, QWEN4 = "qwen3_5_moe", "qwen4_moe"
MODEL_CLASS = {QWEN35: "Qwen3_5MoeForCausalLM", QWEN4: "Qwen4MoeForCausalLM"}
TABLE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight"
HASH_BUFFERS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
INDEX_NAME = "model.safetensors.index.json"

# the LoRA goes on the attention projections ONLY (what was measured, and the scope the owner approved): never the experts, the router
# (mlp.gate), the shared expert, the embeddings, the head, the vision tower or the MTP block
ATTENTION_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj")
EXPERT_NAMES = ("gate_up_proj", "down_proj")
ELEM_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}


class MissingWeights(Exception):
    """a parameter of the model has no tensor in the files (the first 20 names are in .missing)"""

    def __init__(self, missing):
        super().__init__(f"{len(missing)} parameters have no weights in the model files")
        self.missing = list(missing)[:20]
        self.count = len(missing)


def emit(**kw):
    print(json.dumps(kw), flush=True)


# ---------------------------------------------------------------- the files
def st_index(base):
    """file key -> (file, dtype, shape, first byte, last byte) for every shard in the folder (headers only: no weight is read)"""
    idx = {}
    for f in sorted(glob.glob(os.path.join(base, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            b, e = v["data_offsets"]
            idx[k] = (f, v["dtype"], tuple(v["shape"]), 8 + n + b, 8 + n + e)
    return idx


def st_tensor(entry):
    """a CPU tensor backed by the file itself (memory-mapped, read only): no RAM is committed until pages are read"""
    import numpy as np
    import torch
    np_of = {"BF16": (np.int16, torch.bfloat16), "F16": (np.float16, torch.float16), "F32": (np.float32, torch.float32), "I64": (np.int64, torch.int64)}
    f, dt, shape, b, _e = entry
    npdt, tdt = np_of[dt]
    count = int(np.prod(shape)) if shape else 1
    mm = np.memmap(f, dtype=npdt, mode="r", offset=b, shape=(count,))
    t = torch.from_numpy(mm)
    if t.dtype != tdt:
        t = t.view(tdt)
    return t.reshape(shape)


def file_key(idx, name):
    """a module parameter name -> its key in the files, or None. The published folder keeps the language model under
    model.language_model.* (tried first); save_pretrained of the text-only class writes the plain names (tried second)."""
    if name.startswith("model."):
        k = "model.language_model." + name[len("model."):]
        if k in idx:
            return k
    return name if name in idx else None


def is_expert(name):
    return name.endswith(tuple(f".mlp.experts.{n}" for n in EXPERT_NAMES))


def nbytes_of(entry):
    n = 1
    for s in entry[2]:
        n *= s
    return n * ELEM_BYTES[entry[1]]


# ---------------------------------------------------------------- the LoRA
def attention_regex():
    """peft reads a string as a regex that must match the whole module name"""
    return r"model\.layers\.\d+\.(?:self_attn|linear_attn)\.(?:" + "|".join(ATTENTION_TARGETS) + ")"


def lora_config(rank, dropout=0.05):
    from peft import LoraConfig
    return LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM", target_modules=attention_regex())


def text_config_of(base):
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(base)
    return getattr(cfg, "text_config", None) or cfg


# ---------------------------------------------------------------- the family
def family_of(base):
    """QWEN4 when config.json says so; everything else (and a folder with no readable config) takes the Qwen 3.5 / 3.6 path, as before"""
    try:
        with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
            kind = str(json.load(fh).get("model_type", ""))
    except (OSError, ValueError, TypeError, AttributeError):
        return QWEN35
    return QWEN4 if kind in (QWEN4, QWEN4 + "_text") else QWEN35


@contextlib.contextmanager
def _huge_tables_on_meta(limit=1_000_000_000):
    """torch.nn.Embedding allocates its weight before accelerate can move it to the meta device, and Qwen 4's n-gram table is 20 billion
    numbers (82 GB as float32): an embedding above the limit is created on the meta device straight away"""
    import torch
    real = torch.nn.Embedding.__init__

    def init(self, num_embeddings, embedding_dim, *a, **k):
        if num_embeddings * embedding_dim > limit:
            k["device"] = "meta"
        real(self, num_embeddings, embedding_dim, *a, **k)

    torch.nn.Embedding.__init__ = init
    try:
        yield
    finally:
        torch.nn.Embedding.__init__ = real


def empty_model(family, tcfg):
    """the family's text model with no weights (parameters on the meta device; buffers are real)"""
    import transformers
    from accelerate import init_empty_weights
    cls = getattr(transformers, MODEL_CLASS[family])
    if family != QWEN4:
        with init_empty_weights():
            return cls(tcfg)
    with init_empty_weights(), _huge_tables_on_meta():
        return cls(tcfg)


def is_table(name):
    return name.endswith(TABLE_SUFFIX)


def is_hash_buffer(name):
    return ".ple.ple_embedding." in name and name.rsplit(".", 1)[1] in HASH_BUFFERS


def table_keys(idx, name, names=None):
    """the files' keys of the n-gram table in row order: the one tensor (the layout save_pretrained may write) or ngram_embedding.shard_0,
    shard_1, ... (the published folder). `names` is where to look (default: the files' own headers; the plan also looks in the index)."""
    names = idx if names is None else names
    one = file_key(names, name)
    if one:
        return [one]
    stem, keys = name[:-len("weight")], []
    while True:
        k = file_key(names, f"{stem}shard_{len(keys)}.weight")
        if k is None:
            return keys
        keys.append(k)


def check_table(idx, keys, rows, dim, shards):
    """the table in the files is the table the model expects: every shard, the right row width, the right number of rows"""
    got_rows = sum(idx[k][2][0] for k in keys)
    if len(keys) not in (1, shards) or got_rows != rows or any(len(idx[k][2]) != 2 or idx[k][2][1] != dim for k in keys):
        raise ValueError(f"the n-gram table in the model files does not fit the config: {len(keys)} tensors with {got_rows} rows, expected {shards} shards with {rows} rows of {dim}")


def index_names(base):
    """the tensor names the folder's index promises (a download may not have brought every file yet); empty without an index"""
    try:
        with open(os.path.join(base, INDEX_NAME), encoding="utf-8") as fh:
            return dict(json.load(fh)["weight_map"])
    except (OSError, ValueError, KeyError):
        return {}


# ---------------------------------------------------------------- the rotation
def reserve_gb_for(batch=1, max_len=2048, family=QWEN35):
    table = RESERVE_QWEN4 if family == QWEN4 else RESERVE
    return max(table["floor_gb"], table["base_gb"] + table["per_ktok_gb"] * batch * max_len / 1024)


def resident_for(free_gb, reserve_gb, per_layer_gb, n_layers):
    """how many layers' experts fit on the card beside the reserve"""
    return max(0, min(n_layers, int((free_gb - reserve_gb) // max(per_layer_gb, 1e-9))))


def count_picks(stats, layer, n_exp, a, k):
    """a measurement only (25-Dec-2026): which experts the router picked in this call. Nothing in the training depends on it;
    it runs only when stats["picks"] is a dict (the environment variable QWEN4_PICKS_OUT), and an error here is recorded, never raised."""
    import torch
    try:
        idx = k["top_k_index"] if "top_k_index" in k else a[1]
        c = torch.bincount(idx.detach().reshape(-1), minlength=n_exp + 1)[:n_exp].cpu()
        rec = stats["picks"].setdefault(layer, {"counts": torch.zeros(n_exp, dtype=torch.long), "distinct": [], "tokens": []})
        rec["counts"] += c
        rec["distinct"].append(int((c > 0).sum()))
        rec["tokens"].append(int(idx.shape[0]))
    except Exception as e:  # noqa: BLE001
        stats["picks_error"] = repr(e)[:300]


def picks_report(stats):
    """the pick counts as plain numbers: per layer, how many experts carry half, 90%, 99% of the picks, and how many a single call touched"""
    out = {"error": stats.get("picks_error"), "layers": {}}
    for layer, rec in sorted((stats.get("picks") or {}).items()):
        c = sorted((int(x) for x in rec["counts"]), reverse=True)
        total = sum(c) or 1
        need, run_sum, marks = {}, 0, (0.5, 0.9, 0.99)
        for n, x in enumerate(c, 1):
            run_sum += x
            for m in marks:
                if m not in need and run_sum >= m * total:
                    need[m] = n
        d = sorted(rec["distinct"])
        out["layers"][str(layer)] = {"calls": len(d), "picks": total, "experts_used": sum(1 for x in c if x), "experts_for_50pct": need.get(0.5), "experts_for_90pct": need.get(0.9),
                                     "experts_for_99pct": need.get(0.99), "distinct_per_call_min": d[0] if d else None, "distinct_per_call_median": d[len(d) // 2] if d else None,
                                     "distinct_per_call_max": d[-1] if d else None, "tokens_per_call_median": sorted(rec["tokens"])[len(rec["tokens"]) // 2] if rec["tokens"] else None,
                                     "counts": [int(x) for x in rec["counts"]]}
    return out


# ---------------------------------------------------------------- the compact form (standalone, 28-Dec-2026)
# The experts are frozen, so they can be held in 4 bits (NF4, as in QLoRA) and unpacked to full numbers only for the layer
# that is running. About a quarter of the bytes: most layers then stay on the card, and the rest copy a quarter as much.
COMPACT_BYTES = 0.5625  # 4 bits and one 32-bit scale for every 64 numbers


def have_bnb():
    """is bitsandbytes there? This Python's own first, then a copy kept inside the program (vendor/py), for a Python that
    must not be changed (on the owner's PC the Qwen 4 one belongs to another project)."""
    import sys
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:  # missing, or its library does not load
        vendor = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "vendor", "py")
        if not os.path.isdir(os.path.join(vendor, "bitsandbytes")) or vendor in sys.path:
            return False
        sys.path.append(vendor)
        return have_bnb()


# ---------------------------------------------------------------- faster maths for Qwen 4 and 3.5 (standalone, 29-Dec-2026)
# transformers works out these models' gated linear layers in plain PyTorch unless flash-linear-attention is there. With it,
# a training step of Qwen 4 35B on the RTX 5090 went from 16.6 to 12.1 seconds (same passages and seed, losses within 0.006).
# It has to be made available BEFORE the model's code is imported: transformers picks one or the other at that moment.

def _without_fla():
    import sys
    for name in [n for n in sys.modules if n == "fla" or n.startswith("fla.")]:
        del sys.modules[name]
    sys.modules["fla"] = None  # "import fla" now fails, so transformers uses its own code


def gated_delta_reference(q, k, v, g, beta):
    """the gated delta rule one token at a time, on the processor. Slow and plain: only to check the fast code against."""
    import torch
    q, k, v, g, beta = (x.detach().float().cpu() for x in (q, k, v, g, beta))
    share = v.shape[2] // q.shape[2]
    q = torch.nn.functional.normalize(q, dim=-1, eps=1e-6).repeat_interleave(share, dim=2) * q.shape[-1] ** -0.5
    k = torch.nn.functional.normalize(k, dim=-1, eps=1e-6).repeat_interleave(share, dim=2)
    state = torch.zeros(v.shape[0], v.shape[2], k.shape[-1], v.shape[-1])
    out = torch.empty_like(v)
    for t in range(v.shape[1]):
        state *= g[:, t].exp()[..., None, None]
        new = (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)) * beta[:, t][..., None]
        state += k[:, t][..., None] * new[..., None, :]
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t], state)
    return out


def fast_kernels(base, max_len, compute_dtype, device="cuda", mode="auto", say=print):
    """-> (is the add-on in use, a sentence for the job log or None). It never raises: without it training works, only slower.
    This Python's own flash-linear-attention first, then the copy kept inside the program (vendor/fast)."""
    import importlib.util
    import sys
    if mode == "off":
        _without_fla()
        return False, None
    try:
        with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        cfg = cfg.get("text_config", cfg)
        hk, hv, dk, dv = (int(cfg[n]) for n in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
    except (OSError, ValueError, KeyError, TypeError):
        return False, None  # no gated linear layers: nothing to speed up
    import torch
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False, None
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        if importlib.util.find_spec("fla") is None:
            kept = os.path.join(root, "vendor", "fast")
            if not os.path.isdir(os.path.join(kept, "fla")):
                return False, "the faster maths add-on is not installed (see requirements-train.txt): training goes on without it"
            sys.path.append(kept)
        triton = importlib.util.find_spec("triton")
        if os.name == "nt" and triton and triton.origin:  # Windows: it brings its own small C compiler, but only looks in site-packages
            tcc = os.path.join(os.path.dirname(triton.origin), "runtime", "tcc", "tcc.exe")
            if os.path.isfile(tcc):
                os.environ.setdefault("CC", tcc)
        if os.path.isdir(os.path.join(root, "data")):  # what it compiles for this card is kept, so it is built only once
            os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "data", "triton-cache"))
        os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
        say("testing the faster maths on the card (the first time on a computer this takes a few minutes)")
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        n = max(64, min(int(max_len), 2048))
        gen = torch.Generator().manual_seed(13)  # its own generator: the run's seed is not touched
        q, k = (torch.randn(1, n, hk, dk, generator=gen) for _ in range(2))
        v = torch.randn(1, n, hv, dv, generator=gen) * 0.5
        g = torch.nn.functional.logsigmoid(torch.randn(1, n, hv, generator=gen) + 2.0)
        beta = torch.sigmoid(torch.randn(1, n, hv, generator=gen))
        xs = [x.to(device, compute_dtype).requires_grad_(True) for x in (q, k, v, g, beta)]
        out = chunk_gated_delta_rule(xs[0], xs[1], xs[2], g=xs[3], beta=xs[4], use_qk_l2norm_in_kernel=True)
        out = out[0] if isinstance(out, tuple) else out
        out.float().sum().backward()
        want = gated_delta_reference(*xs)
        apart = float((out.detach().float().cpu() - want).norm() / want.norm())
        if not (apart < 0.03 and all(bool(torch.isfinite(x.grad).all()) for x in xs)):  # bfloat16 rounds at about half a percent
            raise ValueError(f"its answers differ from the plain code by {apart:.1%}")
        del xs, out
        torch.cuda.empty_cache()
        return True, f"the faster maths add-on passed its test on the card ({apart:.2%} from the plain code)"
    except Exception as e:  # the test uses random numbers only, so the message holds nothing from the corpus
        _without_fla()
        return False, f"the faster maths add-on did not pass its test here, so training goes on without it ({type(e).__name__}: {str(e)[:200]})"


def pack(t, dev, compute_dtype):
    """-> (packed bytes, state, shape), both on dev"""
    import torch
    have_bnb()
    from bitsandbytes import functional as F
    full = t.to(dev).to(compute_dtype)
    data, state = F.quantize_nf4(full.reshape(-1, full.shape[-1]), blocksize=64)
    return data, state, tuple(full.shape)


def unpack(held, dev):
    """the full tensor on dev; a layer that waits in host memory is copied over first (its packed form only)"""
    import copy
    have_bnb()
    from bitsandbytes import functional as F
    data, state, shape = held
    if data.device != dev:
        data = data.to(dev, non_blocking=True)
        state = copy.copy(state)
        state.absmax = state.absmax.to(dev, non_blocking=True)
    return F.dequantize_nf4(data, state).reshape(shape)


def park(held):
    """move a packed tensor to host memory (pinned when there is a card, for faster copies)"""
    import torch
    data, state, shape = held
    pin = torch.cuda.is_available() and data.is_cuda
    move = lambda x: x.cpu().pin_memory() if pin else x.cpu()
    state.absmax = move(state.absmax)
    return move(data), state, shape


def patch_experts(mod, gu_cpu, dp_cpu, dev, compute_dtype, stats, resident, layer=None, compact=False):
    """the experts module keeps no weights of its own: forward() puts them on the card for the length of the call"""
    import torch
    del mod._parameters["gate_up_proj"]
    del mod._parameters["down_proj"]
    orig = mod.forward
    held = {"gpu": None, "packed": None}
    n_exp = int(gu_cpu.shape[0])
    if compact:
        packed = [pack(t, dev, compute_dtype) for t in (gu_cpu, dp_cpu)]
        held["packed"] = packed if resident else [park(x) for x in packed]
        gu_cpu = dp_cpu = None
    elif resident:
        held["gpu"] = (gu_cpu.to(dev).to(compute_dtype), dp_cpu.to(dev).to(compute_dtype))

    def forward(*a, **k):
        if layer is not None and isinstance(stats.get("picks"), dict):
            count_picks(stats, layer, n_exp, a, k)
        if held["gpu"] is not None:
            g, d = held["gpu"]
        elif held["packed"] is not None:
            t0 = time.perf_counter()
            g, d = (unpack(x, dev) for x in held["packed"])
            if not resident:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                stats["xfer_s"] += time.perf_counter() - t0
                stats["xfer_gb"] += sum(x[0].numel() + x[1].absmax.numel() * 4 for x in held["packed"]) / 1e9
                stats["xfers"] += 1
        else:
            t0 = time.perf_counter()
            g = gu_cpu.to(dev).to(compute_dtype)
            d = dp_cpu.to(dev).to(compute_dtype)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            stats["xfer_s"] += time.perf_counter() - t0
            stats["xfer_gb"] += (gu_cpu.numel() * gu_cpu.element_size() + dp_cpu.numel() * dp_cpu.element_size()) / 1e9
            stats["xfers"] += 1
        object.__setattr__(mod, "gate_up_proj", g)
        object.__setattr__(mod, "down_proj", d)
        try:
            return orig(*a, **k)
        finally:
            object.__delattr__(mod, "gate_up_proj")
            object.__delattr__(mod, "down_proj")

    mod.forward = forward


def new_xfer_stats():
    return {"xfer_s": 0.0, "xfer_gb": 0.0, "xfers": 0, "picks": {} if os.environ.get("QWEN4_PICKS_OUT") else None}


def build_rotating_model(base, device, compute_dtype, resident=-1, reserve_gb=None, batch=1, max_len=2048, layers=0, compact=False):
    """-> (model, info). The model is the family's text class with every non-expert weight on the device in its own stored number format,
    and the experts of the layers after the first `resident` ones waiting in the files. Qwen 4's n-gram table is never put on the device.
    layers > 0 builds only the first N layers (a logic check, not a model)."""
    import torch
    from accelerate.utils import set_module_tensor_to_device
    dev = torch.device(device)
    family = family_of(base)
    tcfg = text_config_of(base)
    if layers:
        tcfg.num_hidden_layers = layers
    n_layers = tcfg.num_hidden_layers
    idx = st_index(base)
    model = empty_model(family, tcfg)

    missing, core_bytes = [], 0
    names = [n for n, _ in model.named_parameters()]
    hashes = [n for n, _ in model.named_buffers() if is_hash_buffer(n)]
    for name in names + hashes:
        found = table_keys(idx, name) if is_table(name) else file_key(idx, name)
        if not found:
            missing.append(name)
    if missing:
        raise MissingWeights(missing)
    for name in names:
        if is_expert(name) or is_table(name):
            continue
        t = st_tensor(idx[file_key(idx, name)])
        core_bytes += t.numel() * t.element_size()
        v = t.to(compute_dtype) if compute_dtype == torch.float32 and t.dtype in (torch.bfloat16, torch.float16) else t
        # dtype is given on purpose: without it accelerate casts the value to the empty model's own dtype (float32), which doubled the
        # card memory of this part in the first measurement (4.9 GB of bf16 weights sat as 9.8 GB)
        set_module_tensor_to_device(model, name, dev, value=v, dtype=v.dtype)
    # Qwen 4: the hash constants come from the files (they decide which row of the table a token sequence reads), then the table is
    # swapped for one that stays in the files
    for name in hashes:
        v = st_tensor(idx[file_key(idx, name)]).clone()
        set_module_tensor_to_device(model, name, dev, value=v, dtype=v.dtype)
    stats = new_xfer_stats()
    table_bytes, table_rows, ple_layers = 0, 0, []
    for name in [n for n in names if is_table(n)]:
        from qwen4_table import MappedTable
        table_name = name.rsplit(".", 1)[0]
        owner = model.get_submodule(table_name.rsplit(".", 1)[0])
        old = owner.ngram_embedding
        keys = table_keys(idx, name)
        check_table(idx, keys, old.num_embeddings, old.embedding_dim, tcfg.split_ngram_parts)
        ends = owner.ngram_heads_offsets.cpu() + owner.ngram_heads_vocab_sizes.cpu()
        if int(ends.max()) > old.num_embeddings:
            raise ValueError("the hash constants in the model files point past the end of the n-gram table")
        owner.ngram_embedding = MappedTable([st_tensor(idx[k]) for k in keys], compute_dtype, stats)
        table_bytes += sum(nbytes_of(idx[k]) for k in keys)
        table_rows += old.num_embeddings
        ple_layers.append(int(table_name.split(".")[2]))
    if dev.type == "cuda":
        torch.cuda.synchronize()

    masters, per_layer_bytes = [], 0
    for i in range(n_layers):
        gu = st_tensor(idx[file_key(idx, f"model.layers.{i}.mlp.experts.gate_up_proj")])
        dp = st_tensor(idx[file_key(idx, f"model.layers.{i}.mlp.experts.down_proj")])
        per_layer_bytes = gu.numel() * gu.element_size() + dp.numel() * dp.element_size()
        masters.append((gu, dp))
    per_layer_gb = per_layer_bytes / 1e9
    # what the experts weigh once on the card is the compute number format, not the stored one (float32 tests only)
    per_layer_dev_gb = per_layer_gb * (torch.empty((), dtype=compute_dtype).element_size() / max(1, masters[0][0].element_size())) if masters else per_layer_gb
    held_gb = per_layer_dev_gb
    if compact and masters:
        held_gb = sum(t.numel() for t in masters[0]) * COMPACT_BYTES / 1e9
    if resident is not None and resident >= 0:
        n_res = min(int(resident), n_layers)
    elif dev.type == "cuda":
        free_b, _total_b = torch.cuda.mem_get_info()
        reserve = reserve_gb if reserve_gb is not None else reserve_gb_for(batch, max_len, family)
        if compact:
            reserve += per_layer_dev_gb  # the one layer that is unpacked while it runs
        n_res = resident_for(free_b / 1e9, reserve, held_gb, n_layers)
    else:
        n_res = 0
    for i, (gu, dp) in enumerate(masters):
        patch_experts(model.model.layers[i].mlp.experts, gu, dp, dev, compute_dtype, stats, i < n_res, layer=i, compact=compact)
    model.to(dev)  # the buffers; no weight is left on the meta device now
    if dev.type == "cuda":
        torch.cuda.synchronize()
    core_gb = core_bytes / 1e9
    on_dev = torch.cuda.memory_allocated() / 1e9 if dev.type == "cuda" else core_gb + n_res * held_gb
    info = {"layers": n_layers, "resident": n_res, "visiting": n_layers - n_res, "per_layer_gb": round(per_layer_gb, 3), "core_gb": round(core_gb, 2),
            "experts_form": "compact" if compact else "full", "held_layer_gb": round(held_gb, 3),
            "on_device_gb": round(on_dev, 2), "stats": stats}
    if family == QWEN4:
        info.update(family=family, table_gb=round(table_bytes / 1e9, 2), table_rows=table_rows, ple_layers=ple_layers)
    return model, info


def plan_only(base, rank=16):
    """the empty-model plan: no weight is read and no card is touched. This is how the real 35B is checked without loading it.
    Qwen 4: a tensor whose file is not on the PC yet, but which the folder's index names, is sized from the config (16 bits a number)
    and counted in sized_from_config; a tensor the index does not name either is missing."""
    from accelerate import init_empty_weights
    family = family_of(base)
    tcfg = text_config_of(base)
    idx = st_index(base)
    model = empty_model(family, tcfg)
    promised = index_names(base) if family == QWEN4 else {}
    missing, core_bytes, table_bytes, from_config = [], 0, 0, 0
    entries = [(n, tuple(p.shape)) for n, p in model.named_parameters()]
    entries += [(n, tuple(b.shape)) for n, b in model.named_buffers() if is_hash_buffer(n)]
    for name, shape in entries:
        count = 1
        for s in shape:
            count *= s
        size = count * (8 if is_hash_buffer(name) else 2)
        if is_table(name):
            keys = table_keys(idx, name)
            if keys and all(k in idx for k in keys) and sum(idx[k][2][0] for k in keys) == shape[0]:
                check_table(idx, keys, shape[0], shape[1], tcfg.split_ngram_parts)
                table_bytes += sum(nbytes_of(idx[k]) for k in keys)
            elif len(table_keys(idx, name, promised)) in (1, getattr(tcfg, "split_ngram_parts", 0)):
                table_bytes += size
                from_config += 1
            else:
                missing.append(name)
            continue
        key = file_key(idx, name)
        if key is None and file_key(promised, name) is not None:
            from_config += 1
            if not is_expert(name):
                core_bytes += size
        elif key is None:
            missing.append(name)
        elif not is_expert(name):
            core_bytes += nbytes_of(idx[key])
    per_layer_gb = None
    k0 = [file_key(idx, f"model.layers.0.mlp.experts.{n}") for n in EXPERT_NAMES]
    if all(k0):
        per_layer_gb = sum(nbytes_of(idx[k]) for k in k0) / 1e9
    elif all(file_key(promised, f"model.layers.0.mlp.experts.{n}") for n in EXPERT_NAMES):
        per_layer_gb = sum(p.numel() for p in model.model.layers[0].mlp.experts.parameters()) * 2 / 1e9
    from peft import get_peft_model
    with init_empty_weights():
        pm = get_peft_model(model, lora_config(rank))
    trainable = [(n, p.numel()) for n, p in pm.named_parameters() if p.requires_grad]
    modules = sorted({n.split(".lora_")[0] for n, _ in trainable})
    plan = {"layers": tcfg.num_hidden_layers, "experts": getattr(tcfg, "num_experts", None), "lora_modules": len(modules), "lora_tensors": len(trainable),
            "trainable_params": sum(c for _, c in trainable), "per_layer_gb": None if per_layer_gb is None else round(per_layer_gb, 3), "core_gb": round(core_bytes / 1e9, 2),
            "missing": missing[:20], "missing_count": len(missing), "rank": rank}
    if family == QWEN4:
        plan.update(family=family, table_gb=round(table_bytes / 1e9, 2), sized_from_config=from_config)
    return plan


# ---------------------------------------------------------------- a tiny model for the tests (Qwen 4's is in selftest_qwen4.py)
def tiny_config():
    from transformers import Qwen3_5MoeTextConfig
    return Qwen3_5MoeTextConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=16,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"], max_position_embeddings=256,
        mtp_num_hidden_layers=0, tie_word_embeddings=False)


def make_tiny_base(path, layout="published", dtype="float32", seed=0, shards=2):
    """a random tiny model (4 layers: three linear-attention and one full-attention, hidden 64, 8 experts, 512-token vocabulary) saved as
    safetensors in `shards` shards plus an index, with the extra files a published folder has (a vision tensor and an MTP tensor in
    model-auxiliary.safetensors, a chat template, generation_config.json). layout "published" = model.language_model.* keys under a
    ConditionalGeneration config; "plain" = the names save_pretrained writes for the text-only class. -> the in-memory reference model."""
    import torch
    import transformers
    from safetensors.torch import save_file
    cfg = tiny_config()
    torch.manual_seed(seed)
    model = transformers.Qwen3_5MoeForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    tdt = torch.bfloat16 if dtype == "bfloat16" else torch.float32
    model = model.to(tdt) if tdt != torch.float32 else model
    sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    if layout == "published":
        sd = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
    os.makedirs(path, exist_ok=True)
    keys = sorted(sd)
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
    json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, open(os.path.join(path, "model.safetensors.index.json"), "w"))
    c = json.loads(cfg.to_json_string())
    if layout == "published":
        c = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "text_config": c}
    else:
        c["architectures"] = ["Qwen3_5MoeForCausalLM"]
    json.dump(c, open(os.path.join(path, "config.json"), "w"))
    open(os.path.join(path, "chat_template.jinja"), "w", encoding="utf-8").write("{{ messages }}")
    json.dump({"do_sample": True}, open(os.path.join(path, "generation_config.json"), "w"))
    return model
