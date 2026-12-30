"""TASK-277: a LoRA on the sparse Qwen3.5 / 3.6 and Qwen 4 chat models (35B-A3B, mixture of experts) whose experts do not fit on the card. The
attention weights train (LoRA on the attention projections only); the experts are frozen and take turns on the card (moe_common.py says
how). Data, template check, schedule and output lines are those of train_llm.py (its functions are imported, not copied), so the page's
parser needs no change. No web call is ever made (the recipe sets the offline switches). Prints one JSON object per line.

    python train_moe.py --base DIR --train train.jsonl --out DIR [--epochs 2] [--lr 2e-4] [--rank 16] [--max-len 2048] [--batch 1]
                        [--grad-accum 4] [--seed 13] [--resident -1] [--reserve-gb X]
    python train_moe.py ... --dry-run          reads the data and prints the plan; loads no model, touches no GPU
    python train_moe.py ... --dry-run --free-gb X   also sizes the model and the resident layers for X GB (decimal) of free card memory
    python train_moe.py --base DIR --plan      the empty-model plan (no weights read, no GPU)
    python train_moe.py --base DIR --check-template
    python train_moe.py --selftest             the tiny-model proofs (CPU only)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_llm import emit, steps_for, load_rows, new_stats, render_all, check_rendering, FakeTok  # noqa: E402
import moe_common  # noqa: E402
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # standalone: trainers/eval_loss.py
import eval_loss  # noqa: E402
import knobs  # noqa: E402

LOADER = "Qwen3_5MoeForCausalLM (experts rotated)"


def loader_of(info):
    return "Qwen4MoeForCausalLM (experts rotated)" if info.get("family") == moe_common.QWEN4 else LOADER


def load_tokenizer(base):
    """Qwen 4: its own tokenizer and encoding from the model folder (qwen4_data.py). Everything else: as before."""
    if moe_common.family_of(base) == moe_common.QWEN4:
        import qwen4_data
        return qwen4_data.load(base)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(base)


def size_plan(a, reserve, family):
    """the model part of the dry run: sizes from the file headers, the resident layers from the free-card-memory figure that was passed in
    (the card is not asked). The figure is what is free before anything is loaded, so the core weights come off it first."""
    p = moe_common.plan_only(a.base, a.rank)
    out = {k: p[k] for k in ("layers", "lora_modules", "trainable_params", "core_gb", "per_layer_gb", "missing_count")}
    out["experts"] = a.experts
    held = p["per_layer_gb"]
    if a.experts == "compact" and held is not None:
        held = round(held * moe_common.COMPACT_BYTES / 2, 3)  # stored in 16 bits (2 bytes a number)
        reserve += p["per_layer_gb"]
    out.update({k: p[k] for k in ("family", "table_gb", "sized_from_config") if k in p})
    if p["missing_count"]:
        out["missing"] = p["missing"]
    if a.free_gb is not None and p["per_layer_gb"] is not None:
        n = p["layers"]
        res = min(a.resident, n) if a.resident >= 0 else moe_common.resident_for(a.free_gb - p["core_gb"], reserve, held, n)
        out.update(free_gb=a.free_gb, resident=res, visiting=n - res, card_needed_gb=round(p["core_gb"] + res * held + reserve, 2),
                   experts_waiting_gb=round((n - res) * held, 1), copy_gb_per_batch=round(2 * (n - res) * held, 1))
    return out


SPILL_NOTE = "the card ran out of its own memory and Windows used shared memory, so this run was slower than it should be: lower maxLen or batch"


def spill_of(peak_reserved_bytes, card_total_bytes):
    """True when the peak the card's allocator reserved is above the card's own total (the driver then used shared memory)"""
    return peak_reserved_bytes > card_total_bytes


# Card memory torch keeps for reuse but is not using. Between batches anything above this is handed back. Without it the cache of a long
# run only grows (batches of different lengths leave blocks of different sizes): the quality run of 2-Dec-2026 reached 44.76 GB reserved
# with 24.5 GB in use on a 34.2 GB card. On Windows the driver then uses shared memory instead of refusing, so torch never frees it itself.
CACHE_TRIM_GB = 2.0


def cache_to_trim(reserved_bytes, allocated_bytes, limit_gb=CACHE_TRIM_GB):
    """True when more than limit_gb of card memory is held for reuse but unused"""
    return (reserved_bytes - allocated_bytes) / 1e9 > limit_gb


def make_collate(pad_id):
    """batches of more than one example share one rotation: pad on the right, labels -100 on the padding, the attention mask set"""
    import torch

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return collate


def train(model, data, a, pad_id, info, tok=None, device="cuda", float32=False, quiet=False, more_callbacks=()):
    """the training run on a model that already has its LoRA: the transformers Trainer, as train_llm.py. -> the result dict"""
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(data)

        def __getitem__(self, i):
            ids, lab = data[i]
            return {"input_ids": ids, "labels": lab}

    cuda = device.startswith("cuda") and torch.cuda.is_available()
    stats = info["stats"]
    total_steps = steps_for(len(data), a.batch, a.grad_accum, a.epochs)
    say = (lambda **kw: None) if quiet else emit
    run = {"step_s": [], "copy_s": 0.0, "copy_gb": 0.0, "last_step_s": 0.0, "last_copy_s": 0.0, "batch_s": [], "last_batch_s": 0.0, "last_batch_copy_s": 0.0, "batch_copy_gb": 0.0, "trims": 0}
    cur = {"t": None, "cs": 0.0, "cg": 0.0}
    # 28-Dec-2026: training in legs. The studio lends the card for 4 hours at most, so a long run saves part-way (save_steps),
    # stops itself cleanly when its leg is over (max_seconds, counted from the first step) and the next leg carries on (resume).
    save_steps = max(0, int(getattr(a, "save_steps", 0) or 0))
    leg_s = max(0.0, float(getattr(a, "max_seconds", 0) or 0))
    ck_dir = os.path.join(a.out, "checkpoints")
    last_ck = None
    if getattr(a, "resume", False) and os.path.isdir(ck_dir):  # trainer_state.json is the last file of a save: a save cut short is never picked
        cks = sorted((int(n.split("-")[1]), n) for n in os.listdir(ck_dir)
                     if n.startswith("checkpoint-") and n.split("-")[1].isdigit() and os.path.exists(os.path.join(ck_dir, n, "trainer_state.json")))
        if cks:
            last_ck = os.path.join(ck_dir, cks[-1][1])
            say(stage="note", message=f"carrying on from the save at step {cks[-1][0]}")

    def close_batch():
        """a batch (one trip of the experts through the card, forward and backward) ends where the next one starts, or where the step ends"""
        if cur["t"] is None:
            return
        run["last_batch_s"] = time.perf_counter() - cur["t"]
        run["last_batch_copy_s"], run["batch_copy_gb"] = stats["xfer_s"] - cur["cs"], stats["xfer_gb"] - cur["cg"]
        run["batch_s"].append(run["last_batch_s"])
        cur["t"] = None

    def on_batch(module, args_, kwargs_):
        if module.training:
            close_batch()
            if cuda and cache_to_trim(torch.cuda.memory_reserved(), torch.cuda.memory_allocated()):
                torch.cuda.empty_cache()
                run["trims"] += 1
            cur["t"], cur["cs"], cur["cg"] = time.perf_counter(), stats["xfer_s"], stats["xfer_gb"]

    class Progress(TrainerCallback):
        def __init__(self):
            self.t0 = None
            self.mark = None

        def on_train_begin(self, args, state, control, **kw):
            self.t0 = time.time()
            self.s0 = state.global_step  # not 0 when a leg carries on from a save
            run["start_step"] = self.s0

        def on_step_begin(self, args, state, control, **kw):
            self.mark = (time.perf_counter(), stats["xfer_s"], stats["xfer_gb"])

        def on_step_end(self, args, state, control, **kw):
            t, cs, cg = self.mark
            run["last_step_s"], run["last_copy_s"], run["copy_gb"] = time.perf_counter() - t, stats["xfer_s"] - cs, stats["xfer_gb"] - cg
            run["step_s"].append(run["last_step_s"])
            close_batch()
            asked = os.path.exists(os.path.join(a.out, "STOP"))  # standalone: "stop after the next save" from the dashboard
            if (asked or (leg_s and time.time() - self.t0 >= leg_s)) and state.global_step < state.max_steps:  # the leg is over: save here and stop, the next leg carries on
                control.should_save = True
                control.should_training_stop = True
                run["stopped_at"] = state.global_step

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" not in logs:
                return
            step = state.global_step
            of = state.max_steps if state.max_steps and state.max_steps > 0 else total_steps  # the Trainer's own total wins
            eta = None
            done = step - self.s0  # the steps of this leg
            if done >= 10:  # the time comes from the steps so far (the first 10 at the earliest), never a constant
                eta = round((time.time() - self.t0) / done * max(0, of - step))
            say(stage="training", step=min(step, of), of=of, loss=round(logs["loss"], 4), eta_s=eta, progress=round(5 + 90 * min(step, of) / of),
                step_s=round(run["last_step_s"], 1), copy_s=round(run["last_copy_s"], 1), batch_s=round(run["last_batch_s"], 1), batch_copy_s=round(run["last_batch_copy_s"], 1))

    args = TrainingArguments(
        output_dir=os.path.join(a.out, "checkpoints"), per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, learning_rate=a.lr, **(knobs.training_kwargs(a) if hasattr(a, "schedule") else {"lr_scheduler_type": "cosine", "warmup_steps": 0.05, "weight_decay": 0.0}), logging_steps=1,
        save_strategy="steps" if save_steps else "epoch", save_steps=save_steps or 500, save_total_limit=2, bf16=not float32, use_cpu=not cuda, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", report_to=[], dataloader_num_workers=0, remove_unused_columns=False, seed=a.seed, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=make_collate(pad_id), callbacks=[Progress()] + list(more_callbacks))
    if getattr(a, "curriculum", False):
        data.sort(key=lambda item: (len(item[0]), len(set(item[0]))))
        trainer._get_train_sampler = lambda *args, **kwargs: torch.utils.data.SequentialSampler(trainer.train_dataset)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    hook = model.register_forward_pre_hook(on_batch, with_kwargs=True)
    try:
        out = trainer.train(resume_from_checkpoint=last_ck)
    finally:
        hook.remove()
        if os.environ.get("QWEN4_PICKS_OUT") and isinstance(stats.get("picks"), dict):  # a measurement only: which experts the router picked
            try:
                with open(os.environ["QWEN4_PICKS_OUT"], "w", encoding="utf-8") as fh:
                    json.dump(moe_common.picks_report(stats), fh)
            except Exception as e:  # noqa: BLE001
                say(stage="note", message=f"the expert pick counts could not be written: {e!r}")
    if run.get("stopped_at") is not None:  # the leg ended before the training did: no adapter folder yet, so nothing downstream takes a half-trained one for the finished one
        return {"ok": True, "finished": False, "step": run["stopped_at"], "of": trainer.state.max_steps, "started_at_step": run.get("start_step", 0),
                "checkpoints": ck_dir, "leg_seconds": round(time.time() - t1), "examples": len(data)}
    adapter = os.path.join(a.out, "adapter")
    trainer.model.save_pretrained(adapter)
    if tok is not None and hasattr(tok, "save_pretrained"):
        tok.save_pretrained(adapter)
    med = sorted(run["step_s"])[len(run["step_s"]) // 2] if run["step_s"] else 0.0
    med_b = sorted(run["batch_s"])[len(run["batch_s"]) // 2] if run["batch_s"] else 0.0
    peak_res = torch.cuda.max_memory_reserved() / 1e9 if cuda else 0.0
    spilled = spill_of(torch.cuda.max_memory_reserved(), torch.cuda.mem_get_info()[1]) if cuda else False
    if spilled:  # only the truth in the log: no refusal and no stop (the reserve figures are the orchestrator's to set from the measurement)
        say(stage="note", message=SPILL_NOTE)
    return {"ok": True, "finished": True, "started_at_step": run.get("start_step", 0), "adapter": adapter, "examples": len(data), "epochs": a.epochs, "steps": total_steps, "train_loss": round(out.training_loss, 4), "train_seconds": round(time.time() - t1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else 0.0, "card_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if cuda else 0.0,
            "resident": info["resident"], "visiting": info["visiting"], "copy_gb_per_step": round(run["copy_gb"], 1), "median_step_s": round(med, 1),
            "median_batch_s": round(med_b, 1), "copy_gb_per_batch": round(run["batch_copy_gb"], 1), "peak_reserved_gb": round(peak_res, 2), "spilled": bool(spilled), "cache_trims": run["trims"], "loader": loader_of(info)}


def prepare(model, a):
    """the same order as the measurement: no cache, per-layer checkpointing, inputs that need gradients, then the LoRA"""
    from peft import get_peft_model
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if getattr(a, "init_adapter", ""):  # standalone: carry on from the adapter that is in use, on the same base model
        from peft import PeftModel
        return PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    cfg = moe_common.lora_config(a.rank, getattr(a, "dropout", 0.05))
    if getattr(a, "alpha", 0):
        cfg.lora_alpha = a.alpha
    return get_peft_model(model, cfg)


# ---------------------------------------------------------------- the proofs (CPU, float32, a tiny random model; see evidence/task-277)
def _grads(pm):
    return {n: p.grad.detach().clone() for n, p in pm.named_parameters() if p.requires_grad and p.grad is not None}


def _lora_run(model, batch, seed=21):
    """LoRA with a fixed seed and a random B (so every gradient is non-zero), one forward and backward in train mode with checkpointing"""
    import torch
    from peft import get_peft_model
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.manual_seed(seed)
    pm = get_peft_model(model, moe_common.lora_config(4, 0.0))
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    pm.train()
    loss = pm(**batch).loss
    loss.backward()
    return pm, float(loss), _grads(pm)


def selftest():
    import copy
    import gc
    import tempfile
    import types
    import torch
    import transformers
    from safetensors.torch import save_file
    import install_moe

    # data and schedule are train_llm's own (imported); the step count is the Trainer's
    assert steps_for(6, 2, 1, 1) == 3 and steps_for(329, 1, 4, 2) == 166, "steps_for"
    # batches of more than one example: padded on the right, labels -100 on the padding, the attention mask set
    got = make_collate(7)([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}])
    assert got["input_ids"].tolist() == [[1, 2, 3], [4, 7, 7]] and got["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]] and got["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]], got
    batch = {"input_ids": torch.tensor([[5, 9, 3, 77, 100, 8, 2, 14], [7, 7, 31, 4, 55, 0, 0, 0]]), "attention_mask": torch.tensor([[1] * 8, [1] * 5 + [0] * 3])}
    batch["labels"] = torch.where(batch["attention_mask"] == 1, batch["input_ids"], torch.tensor(-100))
    one = {k: v[:1] for k, v in batch.items()}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        base, plain = os.path.join(d, "published"), os.path.join(d, "plain")
        ref = moe_common.make_tiny_base(base, layout="published", seed=1)
        moe_common.make_tiny_base(plain, layout="plain", seed=1)
        # ---- P2 both file layouts load (and equal the in-memory model the folders were written from)
        for folder in (base, plain):
            m, info = moe_common.build_rotating_model(folder, "cpu", torch.float32, resident=1)
            for n, p in m.named_parameters():
                assert torch.equal(p, dict(ref.named_parameters())[n]), ("the weights loaded from the files are the saved ones", folder, n)
            assert info["layers"] == 4 and info["resident"] == 1 and info["visiting"] == 3, info
            del m
        idx = moe_common.st_index(base)
        assert moe_common.file_key(idx, "model.layers.0.mlp.experts.down_proj") == "model.language_model.layers.0.mlp.experts.down_proj" and moe_common.file_key(idx, "lm_head.weight") == "lm_head.weight" and moe_common.file_key(idx, "model.layers.99.x") is None
        assert moe_common.file_key(moe_common.st_index(plain), "model.layers.0.mlp.experts.down_proj") == "model.layers.0.mlp.experts.down_proj"
        # ---- P1 rotated = plain: the same weights loaded the normal way and rotated (resident 0, 2, 4), one forward and backward
        for folder in (base, plain):
            normal = transformers.Qwen3_5MoeForCausalLM.from_pretrained(folder, dtype=torch.float32)
            for what, b in (("one example", one), ("a padded batch of two", batch)):
                _pm, loss0, g0 = _lora_run(normal, b)
                assert len(g0) > 0 and all(torch.isfinite(g).all() for g in g0.values()) and any(float(g.abs().max()) > 0 for g in g0.values()), "the reference has real gradients"
                for n_res in (0, 2, 4):
                    rot, info = moe_common.build_rotating_model(folder, "cpu", torch.float32, resident=n_res)
                    _pm2, loss1, g1 = _lora_run(rot, b)
                    assert abs(loss0 - loss1) <= 1e-6 + 1e-4 * abs(loss0), ("the loss agrees", folder, what, n_res, loss0, loss1)
                    assert set(g0) == set(g1), "the same LoRA tensors"
                    for n in g0:
                        assert torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-6), ("a LoRA gradient agrees", folder, what, n_res, n, float((g0[n] - g1[n]).abs().max()))
                    del rot, _pm2
                normal = transformers.Qwen3_5MoeForCausalLM.from_pretrained(folder, dtype=torch.float32)  # the LoRA wrapped the first copy
            del normal, _pm
        # the LoRA went on the attention projections only: 3 x (qkv, z, out_proj) + 4 = 13 modules, 26 tensors
        plan = moe_common.plan_only(base, 4)
        assert plan["lora_modules"] == 13 and plan["lora_tensors"] == 26 and plan["missing_count"] == 0 and plan["layers"] == 4, plan
        r = 4
        want = sum(r * (ref.get_submodule(n).in_features + ref.get_submodule(n).out_features) for n in {k.rsplit(".weight", 1)[0] for k, _ in ref.named_parameters() if k.endswith(tuple(f".{t}.weight" for t in moe_common.ATTENTION_TARGETS))})
        assert plan["trainable_params"] == want, (plan["trainable_params"], want)
        # ---- P3 the experts hold no gradient and are not parameters of the patched model; two copies a step for each visiting layer
        rot, info = moe_common.build_rotating_model(base, "cpu", torch.float32, resident=1)
        assert not any(moe_common.is_expert(n) for n, _ in rot.named_parameters()), "the experts are not parameters of the patched model"
        assert info["visiting"] == 3 and info["stats"]["xfers"] == 0
        pm = prepare(rot, types.SimpleNamespace(rank=4))
        pm.train()
        pm(**one).loss.backward()
        assert info["stats"]["xfers"] == 2 * info["visiting"], ("a copy count per step of 2 x the visiting layers", info["stats"])
        assert info["stats"]["xfer_gb"] > 0 and not any(p.grad is not None and moe_common.is_expert(n) for n, p in rot.named_parameters())
        for lay in rot.model.layers:
            assert "gate_up_proj" not in lay.mlp.experts.__dict__ and "down_proj" not in lay.mlp.experts.__dict__, "a layer's experts are dropped right after it runs"
        del rot, pm
        # a plain-layout key set missing a weight is refused by name
        broken = os.path.join(d, "broken")
        os.makedirs(broken)
        from safetensors import safe_open
        with safe_open(os.path.join(plain, "model-00001-of-00002.safetensors"), framework="pt") as f:
            part = {k: f.get_tensor(k) for k in f.keys() if "embed_tokens" not in k}
        save_file(part, os.path.join(broken, "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
        shutil_copy = __import__("shutil").copyfile
        for fn in ("model-00002-of-00002.safetensors", "config.json"):
            shutil_copy(os.path.join(plain, fn), os.path.join(broken, fn))
        try:
            moe_common.build_rotating_model(broken, "cpu", torch.float32)
            raise AssertionError("a model with a missing weight must be refused")
        except moe_common.MissingWeights as e:
            assert e.missing == ["model.embed_tokens.weight"] and e.count == 1, e.missing
        # the reserve formula: 11.8 GB at batch 1 and 2,048 tokens and 20.1 GB at batch 2 (measured needs 9.43 and 17.89), never below the floor
        assert abs(moe_common.reserve_gb_for(1, 2048) - 11.8) < 1e-9 and moe_common.reserve_gb_for(1, 256) == 6.0 and abs(moe_common.reserve_gb_for(2, 2048) - 20.1) < 1e-9
        # ---- P4 adapter round trip: train 3 steps through the real training code, merge, load the merged folder the normal way
        out = os.path.join(d, "run")
        rows = [{"text": ("the quick brown fox jumps over the lazy dog %d " % i) * 4} for i in range(6)]
        tok = FakeTok()
        data = render_all(tok, rows, 60)
        assert len(data) >= 6
        a = types.SimpleNamespace(out=out, batch=2, grad_accum=1, epochs=1, lr=5e-3, rank=4, seed=13, max_len=60)
        a.epochs = 3 * 2 * 1 / len(data)  # three steps whatever the number of windows
        rot, info = moe_common.build_rotating_model(base, "cpu", torch.float32, resident=1)
        pm = prepare(rot, a)
        res, lines = install_moe._capture(train, pm, data, a, 0, info, tok, "cpu", True)
        assert res["ok"] and res["steps"] == steps_for(len(data), 2, 1, a.epochs) and res["resident"] == 1 and res["visiting"] == 3 and res["loader"] == LOADER, res
        trn = [x for x in lines if x.get("stage") == "training"]
        assert len(trn) == res["steps"] and all({"step", "of", "loss", "eta_s", "progress", "step_s", "copy_s", "batch_s", "batch_copy_s"} <= set(x) for x in trn) and trn[-1]["step"] == res["steps"] and trn[0]["eta_s"] is None, ("the training lines are train_llm.py's, plus step_s and copy_s", trn)
        # per batch figures (the measurement was per batch): a step is grad_accum batches, so a batch is never longer than its step, and the result carries the medians
        assert all(0 <= x["batch_s"] <= x["step_s"] + 0.05 and 0 <= x["batch_copy_s"] <= x["batch_s"] + 0.05 for x in trn) and res["median_batch_s"] >= 0 and res["copy_gb_per_batch"] >= 0 and res["peak_reserved_gb"] == 0.0 and res["spilled"] is False, (trn, res)
        assert spill_of(35.0e9, 34.19e9) is True and spill_of(30.0e9, 34.19e9) is False and "lower maxLen or batch" in SPILL_NOTE and "shared memory" in SPILL_NOTE, "the spill rule and its note"
        assert cache_to_trim(15.0e9, 11.0e9) is True and cache_to_trim(12.5e9, 11.0e9) is False and cache_to_trim(11.0e9, 11.0e9) is False and CACHE_TRIM_GB == 2.0, "unused card memory above 2 GB is handed back between batches"
        assert [x["step"] for x in trn] == sorted(x["step"] for x in trn) and all(5 <= x["progress"] <= 95 for x in trn), trn
        assert os.path.exists(os.path.join(res["adapter"], "adapter_model.safetensors")), "the adapter is saved by peft"
        assert os.path.isdir(os.path.join(out, "checkpoints")) and any(n.startswith("checkpoint-") for n in os.listdir(os.path.join(out, "checkpoints"))), "a part-way save every epoch"
        pm.eval()
        ids = torch.tensor([[3, 9, 27, 81, 100, 2, 5, 7]])
        with torch.no_grad():
            trained = pm(input_ids=ids).logits.float()
        merged = os.path.join(d, "merged")
        install_moe.merge_adapter(base, res["adapter"], merged)
        mix = json.load(open(os.path.join(merged, install_moe.INDEX_NAME)))["weight_map"]
        assert mix and all(v.startswith("model-merged-") and os.path.exists(os.path.join(merged, v)) for v in mix.values()) and not any(f.startswith("model-0") for f in os.listdir(merged)), "the merged folder loads through the rewritten index (the old file names are gone)"
        loaded = transformers.Qwen3_5MoeForCausalLM.from_pretrained(merged, dtype=torch.float32).eval()
        with torch.no_grad():
            got = loaded(input_ids=ids).logits.float()
        plain_base = transformers.Qwen3_5MoeForCausalLM.from_pretrained(base, dtype=torch.float32).eval()
        with torch.no_grad():
            before = plain_base(input_ids=ids).logits.float()
        assert float((trained - before).abs().max()) > 1e-3, "training changed the model (the round trip is not trivial)"
        assert torch.allclose(trained, got, atol=1e-4), ("the merged model gives the trained model's logits", float((trained - got).abs().max()))
        del rot, pm, loaded, plain_base
        gc.collect()
        # ---- the command line, end to end (main(): template check, data, loaded, training lines, result) on the tiny model with a small real tokenizer
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
        special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        tk = Tokenizer(models.BPE(unk_token=None))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        tk.train_from_iterator(["the quick brown fox jumps over the lazy dog", "what is the tax year? the answer is April", "hello world user assistant"] * 20,
                               trainers.BpeTrainer(vocab_size=400, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
        fast.chat_template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        fast.save_pretrained(base)
        jl = os.path.join(d, "t.jsonl")
        with open(jl, "w", encoding="utf-8") as fh:
            for i in range(4):
                fh.write(json.dumps({"text": "the quick brown fox jumps over the lazy dog. " * 6}) + "\n")
                fh.write(json.dumps({"messages": [{"role": "user", "content": f"what is the tax year {i}?"}, {"role": "assistant", "content": "the answer is April"}]}) + "\n")
        out2 = os.path.join(d, "cli")
        import subprocess
        cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--base", base, "--train", jl, "--out", out2, "--device", "cpu", "--float32", "--resident", "1", "--epochs", "1", "--batch", "2",
                             "--grad-accum", "1", "--rank", "4", "--max-len", "96", "--lr", "1e-3"], capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}, timeout=170)
        cl = []
        for x in cp.stdout.splitlines():
            try:
                cl.append(json.loads(x))
            except ValueError:
                pass
        stages = [x.get("stage") for x in cl if "stage" in x]
        loaded = next(x for x in cl if x.get("stage") == "loaded")
        final = cl[-1]["result"]
        assert cp.returncode == 0 and stages[:3] == ["template", "data", "loaded"] and stages.count("training") == final["steps"] and final["ok"] and final["loader"] == LOADER, (cp.returncode, stages, cp.stderr[-500:])
        assert loaded["resident"] == 1 and loaded["visiting"] == 3 and loaded["lora_layers"] == 13 and loaded["steps"] == final["steps"] and loaded["core_gb"] >= 0 and loaded["per_layer_gb"] >= 0 and loaded["progress"] == 5, loaded
        assert {"adapter", "examples", "chat", "epochs", "steps", "train_loss", "train_seconds", "peak_gpu_gb", "card_gb", "resident", "visiting", "copy_gb_per_step", "median_step_s", "median_batch_s", "copy_gb_per_batch", "peak_reserved_gb", "spilled", "loader"} <= set(final) and final["chat"]["chat_used"] == 4 and final["chat"]["chat_rows"] == 4, final
        assert os.path.exists(os.path.join(final["adapter"], "adapter_model.safetensors")) and os.path.exists(os.path.join(final["adapter"], "tokenizer.json")), "the adapter and the tokenizer are saved"
        # ---- training in legs (28-Dec-2026): a leg whose time is up saves and stops with NO adapter folder; the next leg carries on from that save;
        #      the last leg ends at the same weights as the one unbroken run above (same seed, same data order)
        out3 = os.path.join(d, "legs")
        legs = []
        for _leg in range(final["steps"] + 1):
            cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--base", base, "--train", jl, "--out", out3, "--device", "cpu", "--float32", "--resident", "1", "--epochs", "1", "--batch", "2",
                                 "--grad-accum", "1", "--rank", "4", "--max-len", "96", "--lr", "1e-3", "--save-steps", "100", "--max-seconds", "0.000001", "--resume"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}, timeout=170)
            ll = []
            for x in cp.stdout.splitlines():
                try:
                    ll.append(json.loads(x))
                except ValueError:
                    pass
            assert cp.returncode == 0 and ll and "result" in ll[-1], (cp.returncode, cp.stdout[-400:], cp.stderr[-800:])
            legs.append((ll[-1]["result"], [x["step"] for x in ll if x.get("stage") == "training"]))
            if ll[-1]["result"].get("finished"):
                break
            assert not os.path.exists(os.path.join(out3, "adapter")), "a leg that stopped early leaves no adapter folder"
        n = final["steps"]
        assert len(legs) == n and [r["finished"] for r, _ in legs] == [False] * (n - 1) + [True], ("one step a leg, the last one finishes", [r for r, _ in legs])
        assert [r["started_at_step"] for r, _ in legs] == list(range(n)) and [r["step"] for r, _ in legs[:-1]] == list(range(1, n)) and [s for _, s in legs] == [[i + 1] for i in range(n)], ("each leg starts where the last one stopped", legs)
        from safetensors.torch import load_file
        one, many = load_file(os.path.join(final["adapter"], "adapter_model.safetensors")), load_file(os.path.join(legs[-1][0]["adapter"], "adapter_model.safetensors"))
        gap = max(float((one[k].float() - many[k].float()).abs().max()) for k in one)
        assert set(one) == set(many) and gap < 1e-5, ("training in legs ends at the weights of the unbroken run", gap)
    emit(result={"ok": True, "selftest": "train_moe"})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--train")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--save-steps", type=int, default=0, help="save part-way every this many steps (0 = at the end of each epoch only)")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop cleanly, with a save, at the first step end after this many seconds of training (0 = no limit)")
    ap.add_argument("--resume", action="store_true", help="carry on from the newest save in <out>/checkpoints when there is one")
    ap.add_argument("--experts", choices=("full", "compact"), default="full", help="compact = the frozen experts are held in 4 bits and unpacked a layer at a time (much less copying)")
    ap.add_argument("--kernels", choices=("auto", "off"), default="auto", help="auto = use the faster maths add-on for Qwen 4 / 3.5 when it is there and passes its test")
    ap.add_argument("--resident", type=int, default=-1, help="layers whose experts stay on the card; -1 = as many as fit")
    ap.add_argument("--reserve-gb", type=float, default=None, help="card memory left free of resident experts (default: the formula in moe_common.RESERVE)")
    ap.add_argument("--free-gb", type=float, default=None, help="--dry-run only: free card memory (decimal GB) to size the resident layers from")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--float32", action="store_true", help="compute in float32 (tests)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-template", action="store_true")
    eval_loss.add_args(ap)
    knobs.add_args(ap)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.check_template:  # loads the tokenizer only: no model, no GPU
        tok = load_tokenizer(a.base)
        emit(result={"ok": True, "check_template": os.path.basename(os.path.normpath(a.base)), **check_rendering(tok)})
        return 0
    if a.plan:  # the empty model: no weight is read, no GPU
        emit(result={"ok": True, "plan": True, **moe_common.plan_only(a.base, a.rank), "gpu_touched": False})
        return 0
    import trials
    if not a.dry_run and not a.plan:
        trials.tune(a, emit)
    rows = load_rows(a.train)
    n_text = sum(1 for r in rows if "text" in r)
    n_chat = sum(1 for r in rows if "messages" in r)
    if a.dry_run:
        steps = steps_for(len(rows), a.batch, a.grad_accum, a.epochs)
        family = moe_common.family_of(a.base)
        reserve = a.reserve_gb if a.reserve_gb is not None else moe_common.reserve_gb_for(a.batch, a.max_len, family)
        result = {"ok": True, "dry_run": True, "rows": len(rows), "text_rows": n_text, "chat_rows": n_chat, "epochs": a.epochs, "steps_estimate": steps, "rank": a.rank, "batch": a.batch, "grad_accum": a.grad_accum,
                  "resident": a.resident, "reserve_gb": round(reserve, 2), "base_exists": os.path.isdir(a.base or ""), "gpu_touched": False}
        if os.path.isdir(a.base or "") and (family == moe_common.QWEN4 or a.free_gb is not None):
            result.update(size_plan(a, reserve, family))
        emit(result=result)
        return 0

    os.makedirs(a.out, exist_ok=True)
    import torch
    from transformers import set_seed
    set_seed(a.seed)
    t0 = time.time()
    tok = load_tokenizer(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if n_chat:  # the family's template must pass the rendering checks before any chat row is trained on
        try:
            emit(stage="template", **check_rendering(tok), progress=1)
        except AssertionError:
            emit(result={"ok": False, "error": "TemplateCheckFailed"})
            return 1
    stats = new_stats()
    data = render_all(tok, rows, a.max_len, stats)
    emit(stage="data", examples=len(data), tokens=sum(len(i) for i, _ in data), **stats, progress=2)
    if stats["chat_rows"] and stats["chat_used"] < stats["chat_rows"]:
        emit(stage="note", message=f"{stats['chat_rows'] - stats['chat_used']} of {stats['chat_rows']} chat rows not used ({stats['malformed']} malformed, {stats['too_long']} too long, {stats['no_template']} with no chat template); {stats['reply_clipped']} replies clipped")
    if stats["turns_dropped"] or stats["reply_clipped"]:  # said plainly in the job log, never silent: what a training window of max_len tokens leaves out
        emit(stage="note", message=f"the training window is {a.max_len} tokens: {stats['turns_dropped']} older exchanges of long chats were left out WHOLE (never part of one), and {stats['reply_clipped']} replies longer than the window train on their first {a.max_len} tokens; raise maxLen to keep more")
    if not data:
        emit(result={"ok": False, "error": "NoUsableRows", "stats": stats})
        return 1

    compute = torch.float32 if a.float32 else torch.bfloat16
    if a.experts == "compact" and not moe_common.have_bnb():  # said before the model is loaded, never a failure half way
        emit(stage="note", message="the fast way needs the bitsandbytes library, which this Python does not have: using the exact (16-bit) way instead")
        a.experts = "full"
    fast, note = moe_common.fast_kernels(a.base, a.max_len, compute, a.device, a.kernels, say=lambda m: emit(stage="note", message=m))  # before the model's code is imported
    if note:
        emit(stage="note", message=note)
    try:
        model, info = moe_common.build_rotating_model(a.base, a.device, compute, resident=a.resident, reserve_gb=a.reserve_gb, batch=a.batch, max_len=a.max_len, compact=a.experts == "compact")
    except moe_common.MissingWeights as e:  # parameter names only, never a training example
        emit(result={"ok": False, "error": "MissingWeights", "missing": e.missing, "count": e.count})
        return 1
    model = prepare(model, a)
    if a.init_adapter:
        emit(stage="note", message=f"carrying on from the adapter in {a.init_adapter}; its rank and layers are kept")
    if a.eval and not (a.resume and os.path.exists(os.path.join(a.out, "eval-before.json"))):
        eval_loss.run("before", a, model, tok, render_all, new_stats, emit, a.device)
    lora_layers = len({n.split(".lora_")[0] for n, p in model.named_parameters() if p.requires_grad})
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_steps = steps_for(len(data), a.batch, a.grad_accum, a.epochs)
    emit(stage="loaded", loader=loader_of(info), seconds=round(time.time() - t0, 1), lora_layers=lora_layers, trainable_m=round(trainable / 1e6, 1), steps=total_steps, progress=5,
         resident=info["resident"], visiting=info["visiting"], core_gb=info["core_gb"], per_layer_gb=info["per_layer_gb"], experts=info["experts_form"], maths="add-on" if fast else "plain", **({"table_gb_off_card": info["table_gb"]} if "table_gb" in info else {}))
    live = knobs.live_score(a, model, tok, render_all, new_stats, a.device, emit)
    res = train(model, data, a, tok.pad_token_id, info, tok=tok, device=a.device, float32=a.float32, more_callbacks=[live] if live else [])
    if a.eval and res.get("finished"):
        res["scores"] = eval_loss.run("after", a, model, tok, render_all, new_stats, emit, a.device)
    res["chat"] = stats
    res["maths"] = "add-on" if fast else "plain"
    emit(result=res)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # the kind of error only: a message can quote a training example
        emit(result={"ok": False, "error": type(e).__name__})
        raise
