"""Unpack a packed copy of a model (GGUF, or FP8 safetensors) back into a folder of 16-bit weights that can be taught.

The weights are the COPY's own, so a changed copy (abliterated, merged, trained further) keeps its changes. What the
compression lost stays lost. The folder is then an ordinary model folder: every trainer takes it.

  GGUF kinds handled here:
    qwen35, qwen35moe  Qwen 3.5 / 3.6 / 3.8      needs --shape: a folder with that model's config.json and tokenizer
    qwen4exp           Qwen 4                    needs --shape: the ORIGINAL folder (the large n-gram table comes from it)
    qwen2, qwen3       also Ollama's own copies  needs no --shape
    other kinds the training library reads (llama, gemma...) are loaded by it and saved
  FP8: --fp8 <folder> scales the 8-bit numbers back.

  python unpack_gguf.py --gguf copy.gguf [--shape DIR] --out <new folder>
  python unpack_gguf.py --gguf copy.gguf --shape DIR --against <original folder>   (compares, writes nothing)

The renaming and reshaping here is the reverse of what llama.cpp's converter does (conversion/qwen.py, qwen4exp.py).
Runs on the processor, one tensor at a time. Prints one JSON object per line.
"""
import argparse
import json
import os
import re
import shutil
import sys

ARCHS = {"qwen35": ("QWEN35", "Qwen3_5ForCausalLM"), "qwen35moe": ("QWEN35MOE", "Qwen3_5MoeForCausalLM"), "qwen4exp": (None, "Qwen4MoeForCausalLM"),
         "qwen2": ("QWEN2", "Qwen2ForCausalLM"), "qwen3": ("QWEN3", "Qwen3ForCausalLM")}
NEEDS_SHAPE = ("qwen35", "qwen35moe", "qwen4exp")
ONE_PLUS_NORMS = ("qwen35", "qwen35moe", "qwen4exp")  # their converter writes 1 + weight for norm layers
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "generation_config.json", "chat_template.jinja")
SHARD_BYTES = 4_000_000_000


def emit(**kw):
    print(json.dumps(kw), flush=True)


def parts_of(path):
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", os.path.basename(path), re.I)
    if not m:
        return [path]
    out = [os.path.join(os.path.dirname(path), f"{m[1]}-{i:05d}-of-{m[3]}.gguf") for i in range(1, int(m[3]) + 1)]
    for p in out:
        if not os.path.exists(p):
            raise RuntimeError(f"a part of this GGUF is missing: {os.path.basename(p)}")
    return out


def reader_text(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    return bytes(f.parts[f.data[0]]).decode("utf-8", "replace")


class Copy:
    """the tensors of a GGUF, by name, unpacked one at a time (an Ollama blob is a GGUF without the file ending)"""

    def __init__(self, path):
        import gguf
        self.readers = [gguf.GGUFReader(p) for p in parts_of(path)]
        self.tensors = {t.name: t for r in self.readers for t in r.tensors}
        self.arch = reader_text(self.readers[0], "general.architecture")
        self.template = reader_text(self.readers[0], "tokenizer.chat_template")

    def get(self, name):
        import numpy as np
        import torch
        from gguf import GGMLQuantizationType as Q
        from gguf.quants import dequantize
        t = self.tensors.get(name)
        if t is None:
            raise KeyError(name)
        if t.tensor_type in (Q.F32, Q.F16):
            a = np.array(t.data, dtype=np.float32)
        else:
            a = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(a))


class Rules:
    """from a parameter of the model to the tensor(s) of the GGUF, undoing what the converter changed"""

    def __init__(self, copy, tcfg):
        import gguf
        self.copy, self.tcfg = copy, tcfg
        arch = ARCHS[copy.arch][0]
        self.map = gguf.get_tensor_name_map(getattr(gguf.MODEL_ARCH, arch), tcfg.num_hidden_layers) if arch else None
        self.kh = int(getattr(tcfg, "linear_num_key_heads", 0) or 0)
        self.vh = int(getattr(tcfg, "linear_num_value_heads", 0) or 0)

    def grouped(self, x, dim, head_dim):
        """the value heads back in the model's own order (the converter tiled them)"""
        r = self.vh // self.kh
        dim = dim % x.ndim
        shape = list(x.shape)
        y = x.reshape(shape[:dim] + [r, self.kh, head_dim] + shape[dim + 1:])
        order = list(range(y.ndim))
        order[dim], order[dim + 1] = order[dim + 1], order[dim]
        return y.permute(order).contiguous().reshape(shape)

    def value_order(self, name, x):
        if not (self.kh and self.vh and self.kh != self.vh and ".linear_attn." in name):
            return x
        import torch
        kd, vd = int(self.tcfg.linear_key_head_dim), int(self.tcfg.linear_value_head_dim)
        if ".in_proj_qkv." in name or ".conv1d." in name:  # only the value part moved
            qk = 2 * kd * self.kh
            return torch.cat([x[:qk], self.grouped(x[qk:], 0, vd)], dim=0)
        if ".in_proj_z." in name:
            return self.grouped(x, 0, vd)
        if ".in_proj_a." in name or ".in_proj_b." in name:
            return self.grouped(x, 0, 1)
        if name.endswith((".A_log", ".dt_bias")):
            return self.grouped(x.reshape(-1, 1), 0, 1).reshape(-1)
        if ".out_proj." in name:
            return self.grouped(x, 1, vd)
        return x

    def read(self, name, shape):
        import torch
        m = re.match(r"^model\.layers\.(\d+)\.(.+)$", name)
        if m and m[2].startswith("mlp.experts."):
            b = m[1]
            if m[2].endswith("gate_up_proj"):
                return torch.cat([self.copy.get(f"blk.{b}.ffn_gate_exps.weight"), self.copy.get(f"blk.{b}.ffn_up_exps.weight")], dim=-2)
            return self.copy.get(f"blk.{b}.ffn_down_exps.weight")
        if m and m[2] == "linear_attn.A_log":  # written as -exp(A_log)
            x = torch.log(-self.copy.get(f"blk.{m[1]}.ssm_a"))
        elif m and m[2] == "linear_attn.dt_bias":
            x = self.copy.get(f"blk.{m[1]}.ssm_dt.bias")
        else:
            found = self.map.get_name(name, (".weight", ".bias"))
            if found is None:
                raise KeyError(name)
            x = self.copy.get(found)
            if self.copy.arch in ONE_PLUS_NORMS and name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
                x = x - 1  # written as 1 + weight
        return self.fit(name, x, shape)

    def fit(self, name, x, shape):
        if tuple(x.shape) != tuple(shape):
            if x.numel() != _size(shape):
                raise RuntimeError(f"{name}: the file holds {tuple(x.shape)} where the model needs {tuple(shape)}. The shape folder is for a different model.")
            x = x.reshape(shape)
        return self.value_order(name, x)


QWEN4_NAMES = {
    "linear_attn.out_proj": "ssm_out", "linear_attn.norm": "ssm_norm", "linear_attn.conv1d": "ssm_conv1d",
    "mlp.gate": "ffn_gate_inp", "mlp.shared_expert_gate": "ffn_gate_inp_shexp",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp", "mlp.shared_expert.up_proj": "ffn_up_shexp", "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "attn_hyper_connection.hc_norm": "hc_attn_norm", "attn_hyper_connection.input_mix_weight_up": "hc_attn_up",
    "mlp_hyper_connection.hc_norm": "hc_ffn_norm", "mlp_hyper_connection.input_mix_weight_up": "hc_ffn_up",
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
    "self_attn.indexer.q_layernorm": "indexer.q_norm", "self_attn.indexer.k_layernorm": "indexer.k_norm",
    "ple.key_proj": "ple_key", "ple.value_proj": "ple_value", "ple.norm_key": "ple_norm_key", "ple.norm_query": "ple_norm_query",
    "ple.norm_conv": "ple_norm_conv", "ple.conv1d": "ple_conv1d",
}
# two weights the converter wrote as one: parameter -> (tensor, which part, rows of the first part)
QWEN4_JOINED = {"linear_attn.in_proj_qkv": ("attn_qkv_gate", 0), "linear_attn.in_proj_z": ("attn_qkv_gate", 1),
                "linear_attn.in_proj_b": ("ssm_beta_alpha", 0), "linear_attn.in_proj_a": ("ssm_beta_alpha", 1),
                "attn_hyper_connection.input_mix_weight_down": ("hc_attn_down_inject", 0), "attn_hyper_connection.block_inject_weight": ("hc_attn_down_inject", 1),
                "mlp_hyper_connection.input_mix_weight_down": ("hc_ffn_down_inject", 0), "mlp_hyper_connection.block_inject_weight": ("hc_ffn_down_inject", 1)}
QWEN4_TOP = {"model.embed_tokens.weight": "token_embd.weight", "lm_head.weight": "output.weight",
             "model.hyper_connection_mixer.hc_norm.weight": "output_hc_norm.weight",
             "model.hyper_connection_mixer.input_mix_weight_down.weight": "output_hc_down.weight",
             "model.hyper_connection_mixer.input_mix_weight_up.weight": "output_hc_up.weight"}


class Qwen4Rules(Rules):
    """Qwen 4 by an explicit list of names (the gguf package of most installs does not know this kind yet)"""

    def read(self, name, shape, shapes=None):
        import torch
        top = QWEN4_TOP.get(name)
        if top:
            x = self.copy.get(top)
            if name.endswith("hc_norm.weight"):
                x = x - 1
            return self.fit(name, x, shape)
        m = re.match(r"^model\.layers\.(\d+)\.(.+)$", name)
        if not m:
            raise KeyError(name)
        b, rest = m[1], m[2]
        if rest.startswith("mlp.experts.") or rest in ("linear_attn.A_log", "linear_attn.dt_bias"):
            return super().read(name, shape)
        stem = rest[: -len(".weight")] if rest.endswith(".weight") else rest
        if stem == "self_attn.indexer.index_qk_proj":
            x = torch.cat([self.copy.get(f"blk.{b}.indexer.q_proj.weight"), self.copy.get(f"blk.{b}.indexer.k_proj.weight")], dim=0)
        elif stem in QWEN4_JOINED:
            tensor, part = QWEN4_JOINED[stem]
            whole = self.copy.get(f"blk.{b}.{tensor}.weight")
            first = {"attn_qkv_gate": 2 * int(self.tcfg.linear_key_head_dim) * self.kh + int(self.tcfg.linear_value_head_dim) * self.vh,
                     "ssm_beta_alpha": self.vh}.get(tensor, whole.shape[0] - int(getattr(self.tcfg, "hc_count", 4)))
            x = whole[:first] if part == 0 else whole[first:]
        elif stem in QWEN4_NAMES:
            x = self.copy.get(f"blk.{b}.{QWEN4_NAMES[stem]}.weight")
            plus_one = (stem.endswith("norm") and stem != "linear_attn.norm") or stem.endswith(("norm_key", "norm_query", "norm_conv", "q_layernorm", "k_layernorm"))
            if plus_one:
                x = x - 1
        else:
            raise KeyError(name)
        return self.fit(name, x, shape)  # fit also puts the value heads back in order


def _size(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def model_names(shape_dir, arch):
    """-> (text config, {parameter: shape}) of the empty model the shape folder describes"""
    import transformers
    from accelerate import init_empty_weights
    if arch in NEEDS_SHAPE:
        cfg = transformers.AutoConfig.from_pretrained(shape_dir)
    else:  # the file itself says how big everything is
        cfg = transformers.AutoConfig.from_pretrained(os.path.dirname(os.path.abspath(shape_dir)), gguf_file=os.path.basename(shape_dir))
    tcfg = getattr(cfg, "text_config", None) or cfg
    cls = getattr(transformers, ARCHS[arch][1])
    if arch == "qwen4exp":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4"))
        import moe_common
        model = moe_common.empty_model(moe_common.QWEN4, tcfg)
    else:
        with init_empty_weights():
            model = cls(tcfg)
    return tcfg, {n: tuple(p.shape) for n, p in model.named_parameters()}


def against(copy, rules, names, folder):
    """how far each unpacked tensor is from the original's (error as a share of the original's size)"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4"))
    import torch
    import moe_common
    idx = moe_common.st_index(folder)
    worst = {}
    for i, (name, shape) in enumerate(names.items()):
        key = moe_common.file_key(idx, name)
        if not key or name.endswith(moe_common.TABLE_SUFFIX) or (name == "lm_head.weight" and "output.weight" not in copy.tensors):
            continue
        ref = moe_common.st_tensor(idx[key]).float().clone()
        got = rules.read(name, shape).float()
        err = float(torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref).clamp_min(1e-12))
        kind = re.sub(r"\.layers\.\d+\.", ".layers.N.", name)
        if err > worst.get(kind, (-1,))[0]:
            worst[kind] = (err, name)
    if not worst:
        raise RuntimeError("nothing could be compared: is that the original model folder?")
    return worst


class Writer:
    """collects tensors and writes them as numbered files of about 4 GB, into a .part folder that becomes the result"""

    def __init__(self, out):
        self.out, self.tmp = out, out.rstrip("\\/") + ".part"
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp)
        self.map, self.shard, self.size, self.files, self.total = {}, {}, 0, 0, 0

    def add(self, name, tensor):
        self.shard[name] = tensor
        n = tensor.numel() * tensor.element_size()
        self.size += n
        self.total += n
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self):
        from safetensors.torch import save_file
        if not self.shard:
            return
        self.files += 1
        fn = f"model-{self.files:05d}.safetensors"
        save_file(self.shard, os.path.join(self.tmp, fn), metadata={"format": "pt"})
        self.map.update({k: fn for k in self.shard})
        self.shard, self.size = {}, 0

    def finish(self, config, side, note):
        self.flush()
        json.dump({"metadata": {"total_size": self.total}, "weight_map": self.map}, open(os.path.join(self.tmp, "model.safetensors.index.json"), "w"))
        json.dump(config, open(os.path.join(self.tmp, "config.json"), "w"), indent=1)
        side(self.tmp)
        json.dump(note, open(os.path.join(self.tmp, "unpacked-from.json"), "w"))
        shutil.rmtree(self.out, ignore_errors=True)
        os.replace(self.tmp, self.out)
        return round(self.total / 1e9, 1)


def copy_side_files(source, to):
    """tokenizer and template files (everything small that is not weights or the settings file)"""
    for entry in os.scandir(source):
        if entry.is_dir() and entry.name == "tokenizer-compat":
            shutil.copytree(entry.path, os.path.join(to, entry.name))
        elif entry.is_file() and entry.name not in ("config.json", "repo.txt") and not entry.name.endswith((".safetensors", ".safetensors.index.json", ".gguf", ".bin", ".pt")) and entry.stat().st_size < 100_000_000:
            shutil.copyfile(entry.path, os.path.join(to, entry.name))


def unpack(a):
    import torch
    copy = Copy(a.gguf)
    if copy.arch not in ARCHS:
        return by_the_library(a, copy)
    if copy.arch in NEEDS_SHAPE and not a.shape:
        raise RuntimeError("this kind needs --shape: a folder with the config.json and tokenizer of the model it was made from")
    tcfg, names = model_names(a.shape if copy.arch in NEEDS_SHAPE else a.gguf, copy.arch)
    rules = (Qwen4Rules if copy.arch == "qwen4exp" else Rules)(copy, tcfg)
    if a.against:
        worst = against(copy, rules, names, a.against)
        emit(result={"ok": True, "worst": {k: [round(v[0], 4), v[1]] for k, v in sorted(worst.items(), key=lambda kv: -kv[1][0])}})
        return
    tied = "output.weight" not in copy.tensors
    if tied:
        names.pop("lm_head.weight", None)
    table = [n for n in names if copy.arch == "qwen4exp" and n.endswith(".ple.ple_embedding.ngram_embedding.weight")]
    for n in table:
        names.pop(n)
    out = Writer(a.out)
    for i, (name, shape) in enumerate(names.items()):
        out.add(name, rules.read(name, shape).to(torch.bfloat16).contiguous())
        if i % 10 == 0 or i + 1 == len(names):
            emit(stage="unpacking", step=i + 1, of=len(names))
    if copy.arch == "qwen4exp":
        keep_from_original(out, a.shape, table)

    c = json.loads(tcfg.to_json_string(use_diff=False))
    c["architectures"] = [ARCHS[copy.arch][1]]
    c["tie_word_embeddings"] = tied
    c.pop("quantization_config", None)
    c.pop("_name_or_path", None)

    def side(to):
        if copy.arch in NEEDS_SHAPE:
            copy_side_files(a.shape, to)
        else:
            from transformers import AutoTokenizer
            AutoTokenizer.from_pretrained(os.path.dirname(os.path.abspath(a.gguf)), gguf_file=os.path.basename(a.gguf)).save_pretrained(to)
        if copy.template:  # the copy's own chat template goes with it
            open(os.path.join(to, "chat_template.jinja"), "w", encoding="utf-8").write(copy.template)

    gb = out.finish(c, side, {"gguf": os.path.abspath(a.gguf), "shape": os.path.abspath(a.shape) if a.shape else None, "arch": copy.arch})
    emit(result={"ok": True, "folder": a.out, "gb": gb, "tensors": len(names)})


def keep_from_original(out, shape_dir, tables):
    """Qwen 4: the n-gram table (41 GB, never changed by a fine-tune or an abliteration) and the three hash constants are
    taken from the original folder, exact"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4"))
    import moe_common
    idx = moe_common.st_index(shape_dir)
    for name in tables:
        keys = moe_common.table_keys(idx, name)
        if not keys:
            raise RuntimeError("Qwen 4 needs the original folder on this PC: its n-gram table comes from there")
        for i, key in enumerate(keys):
            out.add(name if len(keys) == 1 else f"{name[:-len('weight')]}shard_{i}.weight", moe_common.st_tensor(idx[key]).clone())
            if i % 16 == 0:
                emit(stage="copying the large table", step=i + 1, of=len(keys))
        for h in moe_common.HASH_BUFFERS:
            hn = f"{name.rsplit('.', 2)[0]}.{h}"
            key = moe_common.file_key(idx, hn)
            if not key:
                raise RuntimeError(f"{hn} is missing from the original folder")
            out.add(hn, moe_common.st_tensor(idx[key]).clone())


def by_the_library(a, copy):
    """the kinds the training library reads itself (needed only for copies without the .gguf ending, such as Ollama's)"""
    import torch
    import transformers
    if a.against:
        raise RuntimeError("comparing is only for the kinds unpacked here")
    where, name = os.path.dirname(os.path.abspath(a.gguf)), os.path.basename(a.gguf)
    emit(stage="unpacking")
    model = transformers.AutoModelForCausalLM.from_pretrained(where, gguf_file=name, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    tmp = a.out.rstrip("\\/") + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, max_shard_size="4GB")
    transformers.AutoTokenizer.from_pretrained(where, gguf_file=name).save_pretrained(tmp)
    if copy.template:
        open(os.path.join(tmp, "chat_template.jinja"), "w", encoding="utf-8").write(copy.template)
    shutil.rmtree(a.out, ignore_errors=True)
    os.replace(tmp, a.out)
    emit(result={"ok": True, "folder": a.out})


def fp8_tensors(folder):
    """-> (name, tensor at 16 bits) for every weight of an FP8 folder: 8-bit numbers times their block scales"""
    import glob
    import torch
    from safetensors import safe_open
    files = [safe_open(f, framework="pt") for f in sorted(glob.glob(os.path.join(folder, "*.safetensors")))]
    where = {k: f for f in files for k in f.keys()}
    for k, f in where.items():
        if k.endswith(("_scale_inv", "_scale")):
            continue
        t = f.get_tensor(k)
        if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            key = next((x for x in (k + "_scale_inv", k + "_scale") if x in where), None)
            x = t.to(torch.float32)
            if key:
                scale = where[key].get_tensor(key).to(torch.float32)
                if scale.ndim == 2 and x.ndim == 2 and scale.numel() > 1:
                    br, bc = -(-x.shape[0] // scale.shape[0]), -(-x.shape[1] // scale.shape[1])
                    scale = scale.repeat_interleave(br, 0)[: x.shape[0]].repeat_interleave(bc, 1)[:, : x.shape[1]]
                x = x * scale
            yield k, x.to(torch.bfloat16)
        else:
            yield k, t


def unpack_fp8(a):
    with open(os.path.join(a.fp8, "config.json"), encoding="utf-8") as fh:
        c = json.load(fh)
    method = (c.pop("quantization_config", None) or {}).get("quant_method")
    if method != "fp8":
        raise RuntimeError(f"this folder is not FP8 (it says {method})")
    out = Writer(a.out)
    for i, (name, t) in enumerate(fp8_tensors(a.fp8)):
        out.add(name, t.contiguous())
        if i % 50 == 0:
            emit(stage="unpacking", step=i + 1)
    gb = out.finish(c, lambda to: copy_side_files(a.fp8, to), {"fp8": os.path.abspath(a.fp8)})
    emit(result={"ok": True, "folder": a.out, "gb": gb})


def describe(path):
    """the sizes the app needs to pick the shape folder (the file's header only is looked at)"""
    import gguf
    reader = gguf.GGUFReader(parts_of(path)[0])
    arch = reader_text(reader, "general.architecture")

    def number(key):
        f = reader.fields.get(f"{arch}.{key}")
        return int(f.parts[f.data[0]][0]) if f else None

    emit(result={"ok": True, "arch": arch, "hidden": number("embedding_length"), "layers": number("block_count"), "base": reader_text(reader, "general.base_model.0.repo_url")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--describe")
    ap.add_argument("--gguf")
    ap.add_argument("--fp8")
    ap.add_argument("--shape")
    ap.add_argument("--out")
    ap.add_argument("--against")
    a = ap.parse_args()
    if a.describe:
        return describe(a.describe)
    if not (a.out or a.against) or bool(a.gguf) == bool(a.fp8):
        raise RuntimeError("give --gguf or --fp8, and --out")
    if a.fp8:
        unpack_fp8(a)
    else:
        unpack(a)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # the page shows this line
        emit(result={"ok": False, "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)
