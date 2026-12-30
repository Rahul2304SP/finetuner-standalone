"""TASK-271 (text recipe, install step): merge the trained adapter into the 16-bit base, export a GGUF f16 with the factory's llama.cpp
converter, quantise it to Q4_K_M with llama-quantize, and leave <out>\\<name>-Q4_K_M.gguf (the studio's model menu finds it). CPU only
(the agent runs this AFTER the GPU lease ends, with CUDA_VISIBLE_DEVICES empty). Temporary files live in --work and are removed.
Prints one JSON object per line; the result is content-blind (paths and sizes).

    python install_llm.py --base DIR --adapter DIR --out DIR --name NAME --llama-cpp DIR --quantize EXE --work DIR [--quant Q4_K_M]
    python install_llm.py ... --dry-run     prints the exact commands and checks the paths; loads nothing
    python install_llm.py --selftest
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def emit(**kw):
    print(json.dumps(kw), flush=True)


def mtp_layers(cfg):
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    return int(tc.get("mtp_num_hidden_layers") or tc.get("num_nextn_predict_layers") or cfg.get("mtp_num_hidden_layers") or 0)


def carry_mtp(base, merged):
    """Qwen3.5 carries a multi-token-prediction block (config mtp_num_hidden_layers > 0, tensors mtp.*) that the text loader drops on
    save while the config still declares it, so the converter wrote a block it had no tensors for and llama.cpp refused the file
    ("tensor 'blk.32.attn_norm.weight' not found": quality test 26-Nov; the smoke had only checked the GGUF magic). The block is copied
    UNCHANGED from the base checkpoint into an extra shard of the merged folder (LoRA never trains it). Returns (copied, no_mtp): when
    the config declares MTP but the base has no such tensors, no_mtp tells the converter to leave the block out instead."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    cfg_path = os.path.join(merged, "config.json")
    if not os.path.exists(cfg_path) or not mtp_layers(json.load(open(cfg_path, encoding="utf-8"))):
        return 0, False
    base_idx = os.path.join(base, "model.safetensors.index.json")
    if os.path.exists(base_idx):
        wmap = json.load(open(base_idx, encoding="utf-8"))["weight_map"]
    elif os.path.exists(os.path.join(base, "model.safetensors")):
        with safe_open(os.path.join(base, "model.safetensors"), framework="pt") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}
    else:
        return 0, True
    keys = sorted(k for k in wmap if k.startswith("mtp."))
    if not keys:
        return 0, True
    tensors = {}
    for shard in sorted(set(wmap[k] for k in keys)):
        with safe_open(os.path.join(base, shard), framework="pt") as f:
            for k in keys:
                if wmap[k] == shard:
                    tensors[k] = f.get_tensor(k)
    extra = "model-mtp.safetensors"
    save_file(tensors, os.path.join(merged, extra), metadata={"format": "pt"})
    m_idx = os.path.join(merged, "model.safetensors.index.json")
    if os.path.exists(m_idx):
        idx = json.load(open(m_idx, encoding="utf-8"))
    else:  # a single-file save: make an index that names it and the extra shard
        with safe_open(os.path.join(merged, "model.safetensors"), framework="pt") as f:
            idx = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in f.keys()}}
    for k in keys:
        idx["weight_map"][k] = extra
    idx.setdefault("metadata", {})["total_size"] = int(idx["metadata"].get("total_size", 0)) + sum(t.numel() * t.element_size() for t in tensors.values())
    json.dump(idx, open(m_idx, "w", encoding="utf-8"), indent=1)
    return len(keys), False


def plan(a):
    # the quantised file is made and checked in the job's WORK folder; only a file that loads is moved into the model menu's folder
    # (refuter F3, 27-Nov: quantising straight into Finetunes left a part-written or unloadable model there after a cancel or a failure)
    merged = os.path.join(a.work, "merged")
    f16 = os.path.join(a.work, f"{a.name}-f16.gguf")
    staged = os.path.join(a.work, f"{a.name}-{a.quant}.gguf")
    final = os.path.join(a.out, f"{a.name}-{a.quant}.gguf")
    convert = [sys.executable, os.path.join(a.llama_cpp, "convert_hf_to_gguf.py"), merged, "--outtype", "f16", "--outfile", f16]
    quantize = [a.quantize, f16, staged, a.quant]
    return merged, f16, staged, final, convert, quantize


def load_check(gen, path, timeout=600, extra=()):
    # the file must LOAD and generate, not just carry the GGUF magic (quality test 26-Nov: a file that passed the magic check was refused
    # by llama.cpp). llama-completion from the quantiser's folder, CPU only (the GPU is hidden), 8 tokens. No checker = not checked = not installed.
    if not gen or not os.path.exists(gen):
        return False, "llama-completion.exe is not beside the quantiser, so the new model could not be checked"
    try:
        lc = subprocess.run([gen, "-m", path, "-p", "The tax year in the United Kingdom", "-n", "8", "-no-cnv", "--no-warmup", "-ngl", "0", "--temp", "0", *extra], env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"llama.cpp did not finish loading the new model in {timeout} s"
    if lc.returncode != 0:
        sys.stderr.write(lc.stderr or "")  # whole: the job log shows every line of why it failed (it was the last 2,000 characters)
        return False, f"llama.cpp could not load the new model (exit {lc.returncode})"
    return True, ""


def fail(a, message):
    emit(result={"ok": False, "error": message})
    return 1


def finish_install(staged, final, check):
    # check the staged file, then move it into place; never over a file that is there, and a file that fails stays out of the model menu
    ok, why = check(staged)
    if not ok:
        os.replace(staged, staged + ".broken")  # replace: an older .broken from an earlier try never blocks the rename
        return False, f"{why}; it was not installed (kept as {os.path.basename(staged)}.broken in the job's work folder)"
    if os.path.exists(final):
        return False, "that chat model already exists: nothing was overwritten"
    os.makedirs(os.path.dirname(final), exist_ok=True)  # made only now: a failed install leaves no empty folder that would block the name
    try:
        os.rename(staged, final)  # same drive: one rename, never a half-written file in the model menu (os.rename refuses an existing target on Windows)
    except OSError:
        part = final + ".part"
        shutil.copyfile(staged, part)
        os.rename(part, final)
        os.remove(staged)
    return True, ""


def selftest():
    class A:
        base, adapter, out, name, llama_cpp, quantize, work, quant = "b", "a", "o", "n", "L", "Q.exe", "w", "Q4_K_M"
    merged, f16, staged, final, convert, quantize = plan(A)
    assert final == os.path.join("o", "n-Q4_K_M.gguf") and staged == os.path.join("w", "n-Q4_K_M.gguf") and f16.endswith("n-f16.gguf") and "--outtype" in convert and convert[convert.index("--outtype") + 1] == "f16"
    assert quantize == ["Q.exe", f16, staged, "Q4_K_M"], "the quantiser writes into the work folder, never the model menu's"
    # the MTP carry on tiny files: a base with mtp.* tensors gets them copied unchanged into the merged folder's index; a base without
    # them (while the config declares MTP) asks the converter for --no-mtp; a config without MTP is left alone
    import tempfile
    import torch
    from safetensors.torch import save_file
    from safetensors import safe_open
    with tempfile.TemporaryDirectory() as d:
        base, merged, plain = os.path.join(d, "base"), os.path.join(d, "merged"), os.path.join(d, "plain")
        for p in (base, merged, plain):
            os.makedirs(p)
        cfg = {"architectures": ["X"], "text_config": {"num_hidden_layers": 2, "mtp_num_hidden_layers": 1}}
        save_file({"model.language_model.layers.0.w": torch.ones(2, 2), "mtp.fc.weight": torch.full((2, 2), 3.0), "mtp.layers.0.mlp.up_proj.weight": torch.full((2,), 5.0)}, os.path.join(base, "model.safetensors"))
        save_file({"model.layers.0.w": torch.ones(2, 2)}, os.path.join(merged, "model.safetensors"))
        json.dump(cfg, open(os.path.join(merged, "config.json"), "w"))
        n, no_mtp = carry_mtp(base, merged)
        idx = json.load(open(os.path.join(merged, "model.safetensors.index.json")))
        assert n == 2 and not no_mtp and idx["weight_map"]["mtp.fc.weight"] == "model-mtp.safetensors" and idx["weight_map"]["model.layers.0.w"] == "model.safetensors", idx
        with safe_open(os.path.join(merged, "model-mtp.safetensors"), framework="pt") as f:
            assert float(f.get_tensor("mtp.fc.weight")[0, 0]) == 3.0 and float(f.get_tensor("mtp.layers.0.mlp.up_proj.weight")[1]) == 5.0, "copied unchanged"
        nobase = os.path.join(d, "nobase")
        os.makedirs(nobase)
        save_file({"model.layers.0.w": torch.ones(2, 2)}, os.path.join(nobase, "model.safetensors"))
        assert carry_mtp(nobase, merged) == (0, True), "MTP declared but absent: the converter is told --no-mtp"
        json.dump({"architectures": ["X"], "num_hidden_layers": 2}, open(os.path.join(plain, "config.json"), "w"))
        assert carry_mtp(base, plain) == (0, False), "no MTP in the config: nothing to do"
        # the install: only a file that passes the load check reaches the model menu's folder, and never over an existing file
        work, out = os.path.join(d, "work"), os.path.join(d, "out")
        os.makedirs(work)
        os.makedirs(out)
        st, fin = os.path.join(work, "m-Q4_K_M.gguf"), os.path.join(out, "m-Q4_K_M.gguf")
        put = lambda: open(st, "wb").write(b"GGUF" + b"x" * 64)
        put()
        open(st + ".broken", "wb").write(b"older")
        ok, why = finish_install(st, fin, lambda p: (False, "llama.cpp could not load the new model (exit 1)"))
        assert not ok and not os.path.exists(fin) and os.path.exists(st + ".broken") and open(st + ".broken", "rb").read()[:4] == b"GGUF" and "not installed" in why, "a failed check stays out of the menu (an older .broken does not block it)"
        put()
        ok, why = finish_install(st, fin, lambda p: load_check(os.path.join(d, "no-such-checker.exe"), p))
        assert not ok and not os.path.exists(fin) and "could not be checked" in why, "no checker = not installed (fail closed)"
        put()
        ok, why = finish_install(st, fin, lambda p: (True, ""))
        assert ok and os.path.exists(fin) and not os.path.exists(st), "a file that loads is moved into place"
        put()
        ok, why = finish_install(st, fin, lambda p: (True, ""))
        assert not ok and "already exists" in why and open(fin, "rb").read() == b"GGUF" + b"x" * 64 and os.path.exists(st), "never over an existing model"
    emit(result={"ok": True, "selftest": "install_llm"})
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
        emit(result={"ok": True, "dry_run": True, "convert": convert, "quantize": quantize, "base_exists": os.path.isdir(a.base), "adapter_exists": os.path.isdir(a.adapter), "converter_exists": os.path.exists(convert[1]), "quantize_exists": os.path.exists(a.quantize), "gpu_touched": False})
        return 0
    os.makedirs(a.work, exist_ok=True)  # the model menu's folder (--out) is made only when a checked file moves in
    if os.path.exists(final):
        return fail(a, "that chat model already exists: nothing was overwritten")
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer
    from peft import PeftModel
    from llm_common import load_text_model
    emit(stage="merging", progress=10)
    model, cls = load_text_model(a.base, bits=16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(a.adapter).save_pretrained(merged)
    for extra in ("chat_template.jinja", "generation_config.json"):  # the chat template and generation settings travel with the base
        src = os.path.join(a.base, extra)
        if os.path.exists(src) and not os.path.exists(os.path.join(merged, extra)):
            shutil.copy(src, merged)
    del model
    env = {**os.environ, "PYTHONPATH": os.path.join(a.llama_cpp, "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONIOENCODING": "utf-8"}
    carried, no_mtp = carry_mtp(a.base, merged)
    if no_mtp:
        convert = convert + ["--no-mtp"]
    emit(stage="converting", progress=45, mtp_tensors_carried=carried, no_mtp=no_mtp)
    c = subprocess.run(convert, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if c.returncode != 0 or not os.path.exists(f16):
        sys.stderr.write((c.stdout or "") + "\n" + (c.stderr or ""))  # whole (it was the last 2,000 characters of each)
        return fail(a, f"the converter exited with code {c.returncode}")
    emit(stage="quantising", progress=75)
    q = subprocess.run(quantize, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if q.returncode != 0 or not os.path.exists(staged):
        sys.stderr.write((q.stdout or "") + "\n" + (q.stderr or ""))  # whole (it was the last 2,000 characters of each)
        return fail(a, f"llama-quantize exited with code {q.returncode}")
    os.remove(f16)
    shutil.rmtree(merged, ignore_errors=True)
    emit(stage="checking it loads", progress=95)
    gen = os.path.join(os.path.dirname(a.quantize), "llama-completion.exe")
    ok, why = finish_install(staged, final, lambda p: load_check(gen, p))
    if not ok:
        return fail(a, why)
    emit(result={"ok": True, "gguf": final, "gb": round(os.path.getsize(final) / 1e9, 2), "quant": a.quant, "loader": cls, "seconds": round(time.time() - t0)})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        emit(result={"ok": False, "error": type(e).__name__})
        raise
