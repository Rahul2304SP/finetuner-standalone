"""TASK-271 (text recipe): the pieces train_llm.py and install_llm.py share, so the adapter that is trained is the adapter that is merged.

select_lora_targets: every Linear layer of the LANGUAGE model (Qwen3.5's gated-delta-net projections in_proj_qkv, in_proj_z, in_proj_b,
in_proj_a and out_proj included), never the vision tower, the embeddings or the output head. Pure (names in, names out): tested without torch.
load_text_model: Qwen3_5ForCausalLM for a Qwen3.5 checkpoint, falling back to AutoModelForCausalLM, then AutoModelForImageTextToText.
"""
import json
import os

NOT_LANGUAGE = ("visual", "vision", "merger", "patch_embed", "multi_modal", "audio", "image_newline", "mm_projector")


def select_lora_targets(modules):
    """modules: iterable of (dotted name, is_linear). -> sorted list of the dotted names to put a LoRA on."""
    out = []
    for name, is_linear in modules:
        if not is_linear:
            continue
        parts = name.split(".")
        if any(p.startswith(h) for p in parts for h in NOT_LANGUAGE):
            continue
        if parts[-1] in ("lm_head", "embed_tokens") or "embed" in parts[-1]:
            continue
        out.append(name)
    return sorted(out)


def target_regex(names):
    """peft takes a string as a regex that must match the whole module name"""
    import re
    return "^(?:" + "|".join(re.escape(n) for n in names) + ")$"


def model_type_of(base):
    if str(base).lower().endswith(".gguf"):
        return "", {}
    try:
        with open(os.path.join(base, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        return str(c.get("model_type", "")), c
    except Exception:
        return "", {}


def load_text_model(base, bits=16, device_map=None, dtype=None):
    """-> (model, class name used). bits 16 = bf16 weights; bits 4 = nf4 on load (bitsandbytes), no stored 4-bit copy is needed."""
    import torch
    import transformers
    mt, _ = model_type_of(base)
    kw = {"dtype": dtype or torch.bfloat16, "low_cpu_mem_usage": True}
    if device_map is not None:
        kw["device_map"] = device_map
    if bits == 4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    order = (["Qwen3_5ForCausalLM"] if mt.startswith("qwen3_5") else []) + ["AutoModelForCausalLM", "AutoModelForImageTextToText"]
    source = base
    if str(base).lower().endswith(".gguf"):
        # A GGUF file is unpacked into full-precision weights as it loads; what was lost when it was quantised stays lost.
        if bits == 4:
            raise RuntimeError("a GGUF file cannot be loaded in 4-bit: choose 16-bit, or use the model's original folder")
        source, kw["gguf_file"] = os.path.dirname(os.path.abspath(base)), os.path.basename(base)
        order = ["AutoModelForCausalLM"]
    errors = []
    for name in order:
        cls = getattr(transformers, name, None)
        if cls is None:
            errors.append(f"{name}: not in this transformers")
            continue
        try:
            return cls.from_pretrained(source, **kw), name
        except Exception as e:  # the kind of error only
            errors.append(f"{name}: {type(e).__name__}")
    raise RuntimeError("the model could not be loaded (" + "; ".join(errors) + ")")


def linear_modules(model):
    import torch
    try:
        import bitsandbytes as bnb
        kinds = (torch.nn.Linear, bnb.nn.Linear4bit)
    except Exception:
        kinds = (torch.nn.Linear,)
    return [(n, isinstance(m, kinds)) for n, m in model.named_modules()]
