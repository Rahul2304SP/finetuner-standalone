"""TASK-277 (sparse chat model recipe, install step): merge the trained adapter into the 16-bit base ONE FILE AT A TIME, export a GGUF f16
with the factory's llama.cpp converter, quantise it to Q4_K_M with llama-quantize, and leave <out>\\<name>-Q4_K_M.gguf (the studio's model
menu finds it). CPU only (the agent runs this AFTER the GPU lease ends, with CUDA_VISIBLE_DEVICES empty).

install_llm.py loads the whole base model into memory (72 GB for the 35B on a 96 GB PC), which is why this file exists: here the model
is never held in memory. Each weight file of the base is copied into <work>\\merged and the attention weights that have a LoRA pair are
rewritten IN PLACE at their own byte offsets as W + (lora_alpha / r) * (B @ A), computed in float32 and rounded once to the stored number
format. Every other byte of the copy stays identical to the base. Prints one JSON object per line; the result is content-blind.

    python install_moe.py --base DIR --adapter DIR --out DIR --name NAME --llama-cpp DIR --quantize EXE --work DIR [--quant Q4_K_M]
    python install_moe.py ... --dry-run     prints the exact commands and checks the paths; loads nothing
    python install_moe.py --selftest
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from install_llm import plan, load_check, finish_install, emit  # noqa: E402
import moe_common  # noqa: E402

DISK_EXTRA_GB = 10.0  # beyond the merged copy and the f16 file: the 4-bit file, the converter's temporary data, slack


class Refused(Exception):
    """an adapter this merge will not apply (not the plain LoRA kind, a pair with no weight, a wrong shape); the message is plain words"""


INDEX_NAME = "model.safetensors.index.json"
COMPAT_DIR = "tokenizer-compat"


def merged_name(n):
    """the merged copy of the n-th weight file of the base (position in the sorted list). The names are predictable on purpose: the recipe's
    cleanup lists them (recipes.mjs MOE_MERGED_FILES), so a cancelled install never leaves 72 GB or more behind."""
    return f"model-merged-{n:03d}.safetensors"


def weight_files(base):
    import glob
    return sorted(glob.glob(os.path.join(base, "*.safetensors")))


def weights_gb(base):
    return sum(os.path.getsize(f) for f in weight_files(base)) / 1e9


def need_gb(base):
    """the merged copy (the size of the base's weight files) + the f16 file (the same again) + 10 GB. The merged copy is deleted before
    the 4-bit file is written, so the 4-bit file fits inside that."""
    return 2 * weights_gb(base) + DISK_EXTRA_GB


def free_gb_of(path):
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    return shutil.disk_usage(p).free / 1e9


# ---------------------------------------------------------------- the adapter
PLAIN_REFUSALS = (("use_rslora", lambda v: bool(v)), ("use_dora", lambda v: bool(v)), ("rank_pattern", lambda v: bool(v)), ("alpha_pattern", lambda v: bool(v)),
                  ("fan_in_fan_out", lambda v: bool(v)), ("modules_to_save", lambda v: bool(v)), ("bias", lambda v: v not in (None, "none")))
PAIR = re.compile(r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$")


def read_adapter_config(adapter):
    with open(os.path.join(adapter, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for key, bad in PLAIN_REFUSALS:
        if bad(cfg.get(key)):
            raise Refused(f"this adapter uses {key}, and the merge only applies the plain LoRA kind; nothing was changed")
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if not r or alpha is None:
        raise Refused("the adapter does not say its rank and alpha; nothing was changed")
    return int(r), float(alpha)


def map_pairs(adapter, idx, r):
    """module name -> {"A": key, "B": key, "weight": the weight's key in the base files}. Header work only; nothing is written."""
    from safetensors import safe_open
    pairs = {}
    with safe_open(os.path.join(adapter, "adapter_model.safetensors"), framework="pt") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    for k in shapes:
        m = PAIR.match(k)
        if not m:
            raise Refused("the adapter holds tensors that are not LoRA pairs; nothing was changed")
        pairs.setdefault(m.group(1), {})[m.group(2)] = k
    seen = set()
    for mod, ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            raise Refused(f"the LoRA pair of {mod} is incomplete; nothing was changed")
        wkey = moe_common.file_key(idx, mod + ".weight")
        if wkey is None:
            raise Refused(f"the LoRA pair of {mod} has no weight in the base model files; nothing was changed")
        a_shape, b_shape, w_shape = shapes[ab["A"]], shapes[ab["B"]], idx[wkey][2]
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != r or b_shape[1] != r or (b_shape[0], a_shape[1]) != tuple(w_shape):
            raise Refused(f"the LoRA pair of {mod} does not fit its weight (shapes {a_shape}, {b_shape} against {tuple(w_shape)}); nothing was changed")
        if wkey in seen:
            raise Refused("two LoRA pairs point at one weight; nothing was changed")
        seen.add(wkey)
        ab["weight"] = wkey
    if not pairs:
        raise Refused("the adapter holds no LoRA pairs; nothing was changed")
    return pairs


def _decode(raw, dtype, shape):
    import numpy as np
    import torch
    npdt, tdt = {"BF16": (np.int16, torch.bfloat16), "F16": (np.float16, torch.float16), "F32": (np.float32, torch.float32)}[dtype]
    t = torch.from_numpy(np.frombuffer(bytearray(raw), dtype=npdt).copy())
    return (t if t.dtype == tdt else t.view(tdt)).reshape(shape)


def _encode(t, dtype):
    import torch
    tdt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[dtype]
    t = t.to(tdt).contiguous()
    return (t.view(torch.int16) if tdt == torch.bfloat16 else t).numpy().tobytes()


def merge_adapter(base, adapter, merged, progress=None):
    """-> {"applied": pairs applied, "files": weight files written, "patched": [(file name, first byte, last byte)]}"""
    import torch
    from safetensors import safe_open
    r, alpha = read_adapter_config(adapter)
    scale = alpha / r
    idx = moe_common.st_index(base)
    pairs = map_pairs(adapter, idx, r)
    by_file = {}
    for mod, ab in pairs.items():
        by_file.setdefault(idx[ab["weight"]][0], []).append((mod, ab))
    os.makedirs(merged, exist_ok=True)
    files = weight_files(base)
    new_name = {os.path.basename(src): merged_name(n) for n, src in enumerate(files)}
    applied, patched = set(), []
    with safe_open(os.path.join(adapter, "adapter_model.safetensors"), framework="pt") as af:
        for n, src in enumerate(files):
            dst = os.path.join(merged, merged_name(n))
            shutil.copyfile(src, dst)
            if src in by_file:
                with open(dst, "r+b") as fh:
                    for mod, ab in by_file[src]:
                        _f, dt, shape, b, e = idx[ab["weight"]]
                        fh.seek(b)
                        raw = fh.read(e - b)
                        w = _decode(raw, dt, shape).to(torch.float32)
                        delta = torch.matmul(af.get_tensor(ab["B"]).to(torch.float32), af.get_tensor(ab["A"]).to(torch.float32))
                        out = _encode(w + scale * delta, dt)
                        if len(out) != e - b:
                            raise Refused(f"the merged {mod} would change its size; nothing was installed")
                        fh.seek(b)
                        fh.write(out)
                        applied.add(mod)
                        patched.append((os.path.basename(src), b, e))
            if progress:
                progress(10 + int(30 * (n + 1) / max(1, len(files))))
    if applied != set(pairs):
        raise Refused(f"{len(set(pairs) - applied)} of {len(pairs)} LoRA pairs were not applied; nothing was installed")
    for f in sorted(os.listdir(base)):  # config, tokenizer files, chat template, generation settings, preprocessor configs
        p = os.path.join(base, f)
        if os.path.isfile(p) and not f.endswith(".safetensors") and f != INDEX_NAME:
            shutil.copyfile(p, os.path.join(merged, f))
    compat = os.path.join(base, COMPAT_DIR)  # Qwen 4 keeps its tokenizer.json only there, and llama.cpp's converter reads it from there
    if os.path.isdir(compat):
        shutil.copytree(compat, os.path.join(merged, COMPAT_DIR), dirs_exist_ok=True)
    index = os.path.join(base, INDEX_NAME)
    if os.path.exists(index):  # the same index with each file's new name; the keys and the metadata stay. No index in the base: none is written.
        with open(index, encoding="utf-8") as fh:
            idx_json = json.load(fh)
        idx_json["weight_map"] = {k: new_name.get(v, v) for k, v in idx_json["weight_map"].items()}
        with open(os.path.join(merged, INDEX_NAME), "w", encoding="utf-8") as fh:
            json.dump(idx_json, fh, indent=2)
    return {"applied": len(applied), "files": len(files), "patched": patched}


MTP_PREFIXES = ("mtp.", "model.mtp.")


def declares_mtp_without_tensors(base):
    """the converter writes the MTP block when the config declares it, so a base that declares it but holds no MTP tensor needs --no-mtp.
    The converter takes the tensors under both names (conversion/qwen.py: "mtp." and "model.mtp."), so both are looked for. A config that
    cannot be read is an error (Refused), never "no MTP"."""
    try:
        with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        tc = cfg.get("text_config", cfg)
        n = int(tc.get("mtp_num_hidden_layers") or tc.get("num_nextn_predict_layers") or cfg.get("mtp_num_hidden_layers") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        raise Refused("the base model's config.json could not be read, so the install cannot tell whether it has an MTP block; nothing was changed")
    return bool(n) and not any(k.startswith(MTP_PREFIXES) for k in moe_common.st_index(base))


# ---------------------------------------------------------------- the install
def fail(a, message):
    emit(result={"ok": False, "error": message})
    return 1


def remove_leftovers(merged, f16):
    """the merged folder and the f16 file of an earlier run of the same job -> what was removed (names)"""
    gone = []
    if os.path.isdir(merged):
        shutil.rmtree(merged, ignore_errors=True)
        gone.append(os.path.basename(merged))
    if os.path.isfile(f16):
        try:
            os.remove(f16)
            gone.append(os.path.basename(f16))
        except OSError:
            pass
    return gone


def install(a):
    merged, f16, staged, final, convert, quantize = plan(a)
    if os.path.exists(final):
        return fail(a, "that chat model already exists: nothing was overwritten")
    gone = remove_leftovers(merged, f16)  # what an earlier run of this same job left behind (a cancelled run is killed, so it cannot clean up itself)
    if gone:
        emit(stage="removing what an earlier run left in the work folder", removed=gone)
    need, free = need_gb(a.base), free_gb_of(a.work)
    if free < need:  # nothing is written before this check passes
        return fail(a, f"not enough free disk space for the merge: it needs about {need:.1f} GB free on the drive of the work folder and {free:.1f} GB is free")
    os.makedirs(a.work, exist_ok=True)  # the model menu's folder (--out) is made only when a checked file moves in
    t0 = time.time()
    staged_may_stay = False
    try:
        emit(stage="merging", progress=10)
        try:
            no_mtp = declares_mtp_without_tensors(a.base)
            merge_adapter(a.base, a.adapter, merged, progress=lambda p: emit(stage="merging", progress=p))
        except Refused as e:
            return fail(a, str(e))
        merge_s = round(time.time() - t0)
        if no_mtp:
            convert = convert + ["--no-mtp"]
        env = {**os.environ, "PYTHONPATH": os.path.join(a.llama_cpp, "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONIOENCODING": "utf-8"}
        emit(stage="converting", progress=45, no_mtp="--no-mtp" in convert)
        t1 = time.time()
        c = subprocess.run(convert, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if c.returncode != 0 or not os.path.exists(f16):
            sys.stderr.write((c.stdout or "") + "\n" + (c.stderr or ""))
            return fail(a, f"the converter exited with code {c.returncode}")
        convert_s = round(time.time() - t1)
        shutil.rmtree(merged, ignore_errors=True)  # before the 4-bit file is written: the merged copy is the biggest thing on the drive
        emit(stage="quantising", progress=75)
        t2 = time.time()
        q = subprocess.run(quantize, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if q.returncode != 0 or not os.path.exists(staged):
            sys.stderr.write((q.stdout or "") + "\n" + (q.stderr or ""))
            return fail(a, f"llama-quantize exited with code {q.returncode}")
        quantise_s = round(time.time() - t2)
        os.remove(f16)
        emit(stage="checking it loads", progress=95)
        gen = os.path.join(os.path.dirname(a.quantize), "llama-completion.exe")
        staged_may_stay = True  # from here finish_install owns the staged file (moved into place, or kept as .broken)
        # Qwen 4 declares a 1M-token window, and the checker would set up memory for all of it: ask for a small one
        extra = ("-c", "512") if moe_common.family_of(a.base) == moe_common.QWEN4 else ()
        ok, why = finish_install(staged, final, lambda p: load_check(gen, p, extra=extra))
        if not ok:
            return fail(a, why)
        emit(result={"ok": True, "gguf": final, "gb": round(os.path.getsize(final) / 1e9, 2), "quant": a.quant, "loader": "shard merge", "seconds": round(time.time() - t0),
                     "merge_s": merge_s, "convert_s": convert_s, "quantise_s": quantise_s})
        return 0
    finally:  # on ANY ending the big temporary files of this run are gone; a file that failed the load check stays as .broken
        shutil.rmtree(merged, ignore_errors=True)
        for p in (f16,) + (() if staged_may_stay else (staged,)):
            try:
                os.remove(p)
            except OSError:
                pass


# ---------------------------------------------------------------- the proofs (CPU, float32, a tiny random model; see evidence/task-277)
def _capture(fn, *args, **kw):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rv = fn(*args, **kw)
    lines = []
    for x in buf.getvalue().splitlines():
        try:
            lines.append(json.loads(x))
        except ValueError:
            pass  # the Trainer's own dict print is not one of ours
    return rv, lines


def make_adapter(model, adapter_dir, rank=4, seed=5):
    """a real peft adapter (the file format the trainer saves) with every B random, so the merge has something to do"""
    import torch
    from peft import get_peft_model
    pm = get_peft_model(model, moe_common.lora_config(rank, 0.0))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    pm.save_pretrained(adapter_dir)
    return pm


def selftest():
    import tempfile
    import torch
    from safetensors.torch import load_file, save_file

    class A:
        base, adapter, out, name, llama_cpp, quantize, work, quant = "b", "a", "o", "n", "L", "Q.exe", "w", "Q4_K_M"
    merged_p, f16_p, staged_p, final_p, convert, quantize = plan(A)
    assert "--outtype" in convert and convert[convert.index("--outtype") + 1] == "f16" and "--no-mtp" not in convert, convert
    import gc
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:  # (a memory-mapped file stays open on Windows until its tensor is freed)
        # ---- P5 the merge: float32 base in the published layout
        base = os.path.join(d, "base32")
        ref = moe_common.make_tiny_base(base, layout="published", dtype="float32", seed=3, shards=2)
        adapter = os.path.join(d, "adapter32")
        import copy
        pm = make_adapter(copy.deepcopy(ref), adapter, rank=4)
        expected = pm.merge_and_unload().state_dict()  # peft's own merge of the same adapter, for the comparison
        merged = os.path.join(d, "merged32")
        res = merge_adapter(base, adapter, merged)
        assert res["applied"] == 13 and res["files"] == 3, res  # 3 linear-attention layers x 3 + 1 full-attention layer x 4 = 13 pairs
        idx_b, idx_m = moe_common.st_index(base), moe_common.st_index(merged)
        assert set(idx_b) == set(idx_m), "the merged folder has every tensor of the base"
        n_changed = 0
        for k in idx_b:
            wb, wm = moe_common.st_tensor(idx_b[k]), moe_common.st_tensor(idx_m[k])
            plain = k.replace("model.language_model.", "model.", 1)
            if plain in expected and k.endswith(tuple(f".{t}.weight" for t in moe_common.ATTENTION_TARGETS)):
                assert torch.allclose(wm, expected[plain], atol=1e-6, rtol=0), ("patched weight equals W + (alpha/r) B A", k, float((wm - expected[plain]).abs().max()))
                n_changed += int(not torch.equal(wb, wm))
            else:
                assert torch.equal(wb, wm), ("an unpatched tensor is identical", k)
        assert n_changed == 13, n_changed
        # every byte outside the patched tensors is identical to the base (the headers, the aux file, everything)
        wfiles = [os.path.basename(x) for x in weight_files(base)]
        assert sorted(f for f in os.listdir(merged) if f.endswith(".safetensors")) == [merged_name(i) for i in range(len(wfiles))] == ["model-merged-000.safetensors", "model-merged-001.safetensors", "model-merged-002.safetensors"], "the merged weight files have predictable names"
        ix_b, ix_m = json.load(open(os.path.join(base, INDEX_NAME))), json.load(open(os.path.join(merged, INDEX_NAME)))
        assert ix_m["metadata"] == ix_b["metadata"] and set(ix_m["weight_map"]) == set(ix_b["weight_map"]) and all(ix_m["weight_map"][k] == merged_name(wfiles.index(v)) for k, v in ix_b["weight_map"].items()), "the index keeps its keys and metadata, each value is the file's new name"
        for f in sorted(os.listdir(base)):
            if f == INDEX_NAME:
                continue
            mf = merged_name(wfiles.index(f)) if f in wfiles else f
            bb, bm = open(os.path.join(base, f), "rb").read(), open(os.path.join(merged, mf), "rb").read()
            assert len(bb) == len(bm), ("same size", f)
            if f.endswith(".safetensors"):
                bb, bm = bytearray(bb), bytearray(bm)
                for pf, b, e in res["patched"]:
                    if pf == f:
                        assert bb[b:e] != bm[b:e], "a patched tensor changed"
                        bb[b:e] = bm[b:e] = b"\0" * (e - b)
            assert bytes(bb) == bytes(bm), ("every byte outside the patched tensors is identical", f)
        # ---- the same on a bf16 base in the plain layout: within one rounding step of the float32 formula
        base16 = os.path.join(d, "base16")
        ref16 = moe_common.make_tiny_base(base16, layout="plain", dtype="bfloat16", seed=4, shards=2)
        adapter16 = os.path.join(d, "adapter16")
        make_adapter(copy.deepcopy(ref16), adapter16, rank=4, seed=6)
        ac = json.load(open(os.path.join(adapter16, "adapter_config.json")))
        scale = ac["lora_alpha"] / ac["r"]
        merged16 = os.path.join(d, "merged16")
        merge_adapter(base16, adapter16, merged16)
        ad = load_file(os.path.join(adapter16, "adapter_model.safetensors"))
        i16, m16 = moe_common.st_index(base16), moe_common.st_index(merged16)
        n_checked = 0
        for k in ad:
            mm = PAIR.match(k)
            if not mm or mm.group(2) != "A":
                continue
            mod = mm.group(1)
            wk = mod + ".weight"
            a_t, b_t = ad[k].float(), ad[k.replace(".lora_A.", ".lora_B.")].float()
            w0 = moe_common.st_tensor(i16[wk]).float()
            want = w0 + scale * (b_t @ a_t)
            got = moe_common.st_tensor(m16[wk])
            assert got.dtype == torch.bfloat16, "stored dtype kept"
            step = want.abs() * 2 ** -7 + 1e-30
            assert bool(((got.float() - want).abs() <= step).all()), ("bf16 patched weight is within one rounding step", wk)
            assert torch.equal(got, want.to(torch.bfloat16)), ("rounded once from float32", wk)
            n_checked += 1
        assert n_checked == 13, n_checked
        # ---- refusals: each leaves nothing behind
        def refused(adir, what):
            out = os.path.join(d, "refused-" + what)
            try:
                merge_adapter(base, adir, out)
            except Refused:
                assert not os.path.exists(out), (what, "nothing is written before the refusal")
                return True
            raise AssertionError(f"{what} was not refused")
        def tamper(what, edit):
            ad_dir = os.path.join(d, "adapter-" + what)
            shutil.copytree(adapter, ad_dir)
            p = os.path.join(ad_dir, "adapter_config.json")
            c = json.load(open(p))
            edit(c)
            json.dump(c, open(p, "w"))
            return ad_dir
        for what, edit in (("rslora", lambda c: c.update(use_rslora=True)), ("dora", lambda c: c.update(use_dora=True)), ("rankpat", lambda c: c.update(rank_pattern={"q_proj": 8})),
                           ("alphapat", lambda c: c.update(alpha_pattern={"q_proj": 8})), ("fanin", lambda c: c.update(fan_in_fan_out=True)),
                           ("save", lambda c: c.update(modules_to_save=["lm_head"])), ("bias", lambda c: c.update(bias="all"))):
            refused(tamper(what, edit), what)
        ad_t = load_file(os.path.join(adapter, "adapter_model.safetensors"))
        # a pair with no key in the base files
        nokey = {k.replace("layers.3.self_attn.q_proj", "layers.9.self_attn.q_proj"): v for k, v in ad_t.items()}
        d_nokey = os.path.join(d, "adapter-nokey")
        shutil.copytree(adapter, d_nokey)
        save_file(nokey, os.path.join(d_nokey, "adapter_model.safetensors"))
        refused(d_nokey, "nokey")
        # a wrong shape
        bad = dict(ad_t)
        kA = next(k for k in bad if k.endswith("layers.3.self_attn.q_proj.lora_A.weight"))
        bad[kA] = torch.zeros(bad[kA].shape[0], bad[kA].shape[1] + 1)
        d_shape = os.path.join(d, "adapter-shape")
        shutil.copytree(adapter, d_shape)
        save_file(bad, os.path.join(d_shape, "adapter_model.safetensors"))
        refused(d_shape, "shape")
        # a tensor that is not a LoRA pair
        extra = dict(ad_t)
        extra["base_model.model.lm_head.weight"] = torch.zeros(2, 2)
        d_extra = os.path.join(d, "adapter-extra")
        shutil.copytree(adapter, d_extra)
        save_file(extra, os.path.join(d_extra, "adapter_model.safetensors"))
        refused(d_extra, "extra")
        # two pairs that map to one weight (the same module under its plain and its published name)
        twice = dict(ad_t)
        for k in list(ad_t):
            if "layers.3.self_attn.q_proj" in k:
                twice[k.replace("base_model.model.model.layers", "base_model.model.model.language_model.layers")] = ad_t[k].clone()
        assert len(twice) == len(ad_t) + 2
        d_twice = os.path.join(d, "adapter-twice")
        shutil.copytree(adapter, d_twice)
        save_file(twice, os.path.join(d_twice, "adapter_model.safetensors"))
        try:
            merge_adapter(base, d_twice, os.path.join(d, "refused-twice"))
            raise AssertionError("two pairs on one weight must be refused")
        except Refused as e:
            assert "two LoRA pairs point at one weight; nothing was changed" in str(e) and not os.path.exists(os.path.join(d, "refused-twice")), e

        # ---- P6 the install: the disk check, the final file, a failed run leaves no big files
        class Args:
            pass
        def args(tag, llama):
            x = Args()
            x.base, x.adapter, x.out, x.name, x.llama_cpp, x.quantize = base, adapter, os.path.join(d, "out-" + tag), "tiny", llama, os.path.join(d, "q.exe")
            x.work, x.quant = os.path.join(d, "work-" + tag), "Q4_K_M"
            return x
        real_free = free_gb_of
        globals()["free_gb_of"] = lambda p: 3.0
        try:
            x = args("disk", d)
            rc, lines = _capture(install, x)
            msg = lines[-1]["result"]["error"]
            need = need_gb(base)
            assert rc == 1 and f"{need:.1f} GB" in msg and "3.0 GB" in msg and not os.path.exists(x.work) and not os.path.exists(x.out), ("the disk check names both numbers and writes nothing", msg)
            # what an earlier run of the same job left (a cancelled run is killed and cannot clean up) is removed first, BEFORE the disk check;
            # the staged 4-bit file and a .broken file are not touched
            x = args("stale", d)
            os.makedirs(os.path.join(x.work, "merged"))
            for stale in (os.path.join(x.work, "merged", "model-merged-000.safetensors"), os.path.join(x.work, "tiny-f16.gguf")):
                open(stale, "wb").write(b"x" * 64)
            keep = [os.path.join(x.work, "tiny-Q4_K_M.gguf"), os.path.join(x.work, "tiny-Q4_K_M.gguf.broken")]
            for k in keep:
                open(k, "wb").write(b"GGUFkeep")
            rc, lines = _capture(install, x)
            said = [l for l in lines if "removing what an earlier run" in str(l.get("stage"))]
            assert rc == 1 and "not enough free disk space" in lines[-1]["result"]["error"] and len(said) == 1 and set(said[0]["removed"]) == {"merged", "tiny-f16.gguf"}, (lines, "the leftovers are named in a stage line")
            assert not os.path.exists(os.path.join(x.work, "merged")) and not os.path.exists(os.path.join(x.work, "tiny-f16.gguf")) and all(open(k, "rb").read() == b"GGUFkeep" for k in keep), "stale merged folder and f16 file removed, the staged file and the .broken file kept"
            rc, lines = _capture(install, args("clean", d))
            assert not any("removing what an earlier run" in str(l.get("stage")) for l in lines), "nothing left over = no stage line"
        finally:
            globals()["free_gb_of"] = lambda p: 500.0
        try:
            x = args("final", d)
            os.makedirs(x.out)
            fin = os.path.join(x.out, "tiny-Q4_K_M.gguf")
            open(fin, "wb").write(b"GGUFold")
            rc, lines = _capture(install, x)
            assert rc == 1 and "already exists" in lines[-1]["result"]["error"] and open(fin, "rb").read() == b"GGUFold" and not os.path.exists(x.work), "the final file is never overwritten"
            # a converter that fails: it records what it was given, then exits 1
            llama = os.path.join(d, "llama")
            os.makedirs(llama)
            seen = os.path.join(d, "seen.json")
            open(os.path.join(llama, "convert_hf_to_gguf.py"), "w").write(
                "import json, os, sys\nm = sys.argv[1]\njson.dump({'files': sorted(os.listdir(m)), 'argv': sys.argv[2:], 'pp': os.environ.get('PYTHONPATH', '')}, open(%r, 'w'))\nsys.exit(1)\n" % seen)
            x = args("fail", llama)
            rc, lines = _capture(install, x)
            got = json.load(open(seen))
            assert rc == 1 and "converter exited with code 1" in lines[-1]["result"]["error"], lines[-1]
            assert not os.path.exists(os.path.join(x.work, "merged")) and not os.path.exists(os.path.join(x.work, "tiny-f16.gguf")), "a failed run leaves no merged folder and no f16 file"
            assert got["argv"][:2] == ["--outtype", "f16"] and "--no-mtp" not in got["argv"] and got["pp"].startswith(os.path.join(llama, "gguf-py")), got
            for need_f in ("model-merged-000.safetensors", "model-merged-001.safetensors", "model-merged-002.safetensors", "model.safetensors.index.json", "config.json", "chat_template.jinja", "generation_config.json"):
                assert need_f in got["files"], ("the converter was given the whole folder", need_f, got["files"])
            # a refused adapter: no merged folder either
            x = args("refuse", llama)
            x.adapter = tamper("again", lambda c: c.update(use_dora=True))
            rc, lines = _capture(install, x)
            assert rc == 1 and "use_dora" in lines[-1]["result"]["error"] and not os.path.exists(os.path.join(x.work, "merged")), lines[-1]
            # a base that declares MTP and holds none gets --no-mtp (the converter would write a block it has no tensors for)
            assert not declares_mtp_without_tensors(base)
            nb = os.path.join(d, "nomtp")
            shutil.copytree(base, nb)
            os.remove(os.path.join(nb, "model-auxiliary.safetensors"))
            c = json.load(open(os.path.join(nb, "config.json")))
            c["text_config"]["mtp_num_hidden_layers"] = 1
            json.dump(c, open(os.path.join(nb, "config.json"), "w"))
            assert declares_mtp_without_tensors(nb)
            # the converter accepts the tensors under "model.mtp." as well: a base that holds them there needs no --no-mtp
            save_file({"model.mtp.fc.weight": torch.zeros(2, 2)}, os.path.join(nb, "model-extra.safetensors"), metadata={"format": "pt"})
            assert not declares_mtp_without_tensors(nb), "model.mtp.* tensors count as MTP tensors"
            # a config that cannot be read is an error, never "no MTP"
            for broken in ("{not json", None):
                bb = os.path.join(d, "badcfg")
                shutil.rmtree(bb, ignore_errors=True)
                shutil.copytree(base, bb)
                if broken is None:
                    os.remove(os.path.join(bb, "config.json"))
                else:
                    open(os.path.join(bb, "config.json"), "w").write(broken)
                try:
                    declares_mtp_without_tensors(bb)
                    raise AssertionError("an unreadable config must be an error")
                except Refused:
                    pass
            x = args("badcfg", llama)
            x.base = bb
            rc, lines = _capture(install, x)
            assert rc == 1 and "config.json could not be read" in lines[-1]["result"]["error"] and not os.path.exists(os.path.join(x.work, "merged")), lines[-1]
            # a base with no index: no index is written, the files still carry names the converter lists (it takes model*.safetensors)
            ni = os.path.join(d, "noindex")
            shutil.copytree(base, ni)
            os.remove(os.path.join(ni, INDEX_NAME))
            mi = os.path.join(d, "merged-noindex")
            r2 = merge_adapter(ni, adapter, mi)
            assert r2["applied"] == 13 and not os.path.exists(os.path.join(mi, INDEX_NAME)) and sorted(f for f in os.listdir(mi) if f.endswith(".safetensors")) == [merged_name(i) for i in range(3)] and set(moe_common.st_index(mi)) == set(moe_common.st_index(ni)), "no index in the base: none is written"
        finally:
            globals()["free_gb_of"] = real_free
        wb = wm = w0 = got = want = None
        gc.collect()
    emit(result={"ok": True, "selftest": "install_moe"})
    return 0


def main():
    ap = argparse.ArgumentParser()
    for k in ("base", "adapter", "out", "name", "llama-cpp", "quantize", "work"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    merged, f16, staged, final, convert, quantize = plan(a)
    if a.dry_run:
        emit(result={"ok": True, "dry_run": True, "convert": convert, "quantize": quantize, "base_exists": os.path.isdir(a.base), "adapter_exists": os.path.isdir(a.adapter), "converter_exists": os.path.exists(convert[1]),
                     "quantize_exists": os.path.exists(a.quantize), "need_gb": round(need_gb(a.base), 1) if os.path.isdir(a.base) else None, "free_gb": round(free_gb_of(a.work), 1), "gpu_touched": False})
        return 0
    return install(a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # the kind of error only
        emit(result={"ok": False, "error": type(e).__name__})
        raise
