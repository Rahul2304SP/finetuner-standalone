"""Pretrain a small Llama-shaped model from scratch on packed tokens.

    python -I train.py --packed <dir> --tok <tok dir> --out <run dir> --size tiny|s50|s125|s350|s1b|custom
                       [--shape kind,hidden,layers,heads,inter,experts,perToken,expertInter]   (with --size custom)
                       [--precision auto|full|half] [--checkpointing auto|on|off] [--procs auto|N]
                       [--ctx 1024] [--batch 32] [--accum 1] [--lr 6e-4] [--warmup 1000]
                       [--max-steps N | --max-tokens N] [--save-every N] [--eval-every N] [--device cuda|cpu] [--resume]

With more than one card the model is split across them (spread.py) and --batch is per card. Across several machines,
run the same command on each under torchrun. A split run saves its weights and optimiser in pieces (ckpt-<step>/dcp);
the finished weights are written beside them when the run ends or is stopped.

The run folder gets run.json, log.jsonl (one line per log step and per evaluation) and ckpt-<step>/ folders
(the last 2 and the best by held-back loss are kept). Put a file named STOP in the run folder to end the run
at the next log step with a checkpoint. --resume goes on from the newest complete checkpoint.
The batches of step N depend only on the seed and N, so a resumed run sees what an unbroken run would see.
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import spread  # noqa: E402

# may not change on --resume
FIXED = ("size", "shape", "ctx", "batch", "accum", "seed", "cards", "packed_meta_sha256")
# what a run started before these settings existed had
BEFORE = {"shape": "", "cards": 1, "precision": "full"}


def build_config(shape, vocab, ctx, bos=1, eos=2):
    """shape: common.shape_of(...)"""
    from transformers import LlamaConfig, Qwen3MoeConfig

    hidden, heads = shape["hidden"], shape["heads"]
    shared = {"vocab_size": vocab, "hidden_size": hidden, "num_hidden_layers": shape["layers"], "num_attention_heads": heads,
              "num_key_value_heads": heads, "max_position_embeddings": ctx, "bos_token_id": bos, "eos_token_id": eos,
              "pad_token_id": 3 if bos == 1 and eos == 2 else eos, "use_cache": False, "tie_word_embeddings": common.TIE_EMBEDDINGS}
    if shape["kind"] == "moe":  # mixture of experts: a router sends each token to a few of many small networks
        return Qwen3MoeConfig(head_dim=hidden // heads, intermediate_size=shape["inter"], moe_intermediate_size=shape["expert_inter"],
                              num_experts=shape["experts"], num_experts_per_tok=shape["per_token"], decoder_sparse_step=1, **shared)
    return LlamaConfig(intermediate_size=shape["inter"], **shared)


def build_model(shape, vocab, ctx, bos=1, eos=2):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_config(build_config(shape, vocab, ctx, bos, eos))


class Windows:
    """Random windows of ctx+1 tokens over the memory-mapped training files."""

    def __init__(self, paths, ctx, dtype="uint16"):
        import numpy as np

        self.ctx = ctx
        width = 2 if dtype == "uint16" else 4
        self.maps = [np.memmap(p, dtype=dtype, mode="r") for p in paths if os.path.getsize(p) // width > ctx]
        if not self.maps:
            raise common.Fail("no training file holds a window of %d tokens" % (ctx + 1))
        self.cum = np.cumsum([len(m) - ctx for m in self.maps])

    def batch(self, rng, n):
        import numpy as np

        picks = rng.integers(0, int(self.cum[-1]), size=n)
        rows = np.empty((n, self.ctx + 1), dtype=np.int64)
        for row, pick in enumerate(picks):
            f = int(np.searchsorted(self.cum, pick, side="right"))
            start = int(pick - (self.cum[f - 1] if f else 0))
            rows[row] = self.maps[f][start:start + self.ctx + 1]
        return rows


def lr_factor(step, warmup, max_steps, schedule="cosine", floor=0.1):
    """Multiplier for step 1, 2, ...: linear warm-up, then down to `floor` at max_steps (or level, for "constant")."""
    if warmup > 0 and step <= warmup:
        return step / warmup
    done = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    if schedule == "constant":
        return 1.0
    if schedule == "linear":
        return floor + (1.0 - floor) * (1.0 - done)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * done))


def checkpoints(out):
    """{step: path} of the complete checkpoints (state.json is written last, then the folder is renamed)."""
    found = {}
    for name in os.listdir(out) if os.path.isdir(out) else []:
        m = re.fullmatch(r"ckpt-(\d+)", name)
        path = os.path.join(out, name)
        saved = os.path.exists(os.path.join(path, "trainer.pt")) or os.path.exists(os.path.join(path, "dcp", ".metadata"))
        if m and saved and all(os.path.exists(os.path.join(path, f)) for f in ("state.json", "config.json")):
            found[int(m.group(1))] = path
    return found


def prune(out):
    found = checkpoints(out)
    if not found:
        return
    keep = set(sorted(found)[-2:])
    keep.add(min(found, key=lambda s: (common.read_json(os.path.join(found[s], "state.json"))["held_loss"], -s)))
    for step, path in found.items():
        if step not in keep:
            shutil.rmtree(path, ignore_errors=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", required=True, choices=[*common.SIZES, "custom"])
    ap.add_argument("--shape", default="", help="with --size custom: kind,hidden,layers,heads,inter,experts,perToken,expertInter")
    ap.add_argument("--precision", choices=["auto", "full", "half"], default="auto",
                    help="half keeps weights and optimiser in 16-bit, using half the memory; auto does so from 10 billion parameters, or when 32-bit does not fit")
    ap.add_argument("--checkpointing", choices=["auto", "on", "off"], default="auto",
                    help="work some things out twice to hold much less on the card; auto: on from 2 billion parameters")
    ap.add_argument("--procs", default="auto", help="processes on this machine, one per card")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--schedule", choices=["cosine", "linear", "constant"], default="cosine")
    ap.add_argument("--lr-floor", type=float, default=0.1, help="the lowest learning rate, as a share of --lr")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    stop = ap.add_mutually_exclusive_group()
    stop.add_argument("--max-steps", type=int)
    stop.add_argument("--max-tokens", type=int, help="if neither is given: one pass over the training tokens")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-windows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", choices=["cuda", "cpu"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop cleanly, with a checkpoint, after this long (0 = no limit)")
    return ap


def main():
    a = parser().parse_args()
    began = time.time()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise common.Fail("no graphics card is visible", 2)
    meta_path = os.path.join(a.packed, "meta.json")
    meta = common.read_json(meta_path)
    if common.sha256_file(common.tok_file(a.tok)) != meta["tokenizer_sha256"]:
        raise common.Fail("this tokenizer is not the one the data was packed with", 2)
    vocab = meta["vocab_size"]
    shape = common.shape_of(a.size, a.shape)
    params_due = common.param_count(shape, vocab)
    cards, me = spread.world(), spread.rank()
    first = me == 0
    dtype = meta.get("dtype", "uint16")
    data = Windows([os.path.join(a.packed, f["name"]) for f in meta["files"] if f["split"] == "train"], a.ctx, dtype)
    held = np.memmap(os.path.join(a.packed, "held.bin"), dtype=dtype, mode="r")
    held_starts = common.fixed_window_starts(len(held), a.ctx, a.eval_windows)
    per_step = a.batch * cards * a.accum * a.ctx
    if a.max_steps:
        max_steps = a.max_steps
    else:
        max_steps = max(1, math.ceil((a.max_tokens or meta["train_tokens"]) / per_step))
    warnings = []
    if a.warmup >= max_steps:
        warnings.append("warm-up (%d steps) is not shorter than the run (%d steps): the learning rate never reaches "
                        "--lr; pass a smaller --warmup" % (a.warmup, max_steps))
        if first:
            common.note(warnings[-1])

    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "log.jsonl")
    run_path = os.path.join(a.out, "run.json")
    stop_path = os.path.join(a.out, "STOP")
    found = checkpoints(a.out)
    newest = found[max(found)] if a.resume and found else None
    # split across cards, or carrying on a run that was saved in pieces
    split = cards > 1 or "MASTER_ADDR" in os.environ and "WORLD_SIZE" in os.environ or bool(newest and os.path.isdir(spread.checkpoint_dir(newest)))
    precision = a.precision if a.precision != "auto" else ("half" if params_due >= 1e10 else "full")
    have = 0
    if device == "cuda":
        have = torch.cuda.get_device_properties(int(os.environ.get("LOCAL_RANK", 0))).total_memory * 0.92 - 1.5e9
        # cards that cannot hold the 32-bit figures but can hold 16-bit ones take those
        if a.precision == "auto" and params_due * 16 / cards > have >= params_due * 8 / cards:
            precision = "half"
    if a.resume and os.path.exists(run_path):
        precision = common.read_json(run_path).get("precision", BEFORE["precision"]) if a.precision == "auto" else precision
    half = precision == "half"
    checkpointing = a.checkpointing == "on" or (a.checkpointing == "auto" and params_due >= 2e9)
    if device == "cuda":
        # weights, gradients and the optimiser's two figures: 16 bytes a parameter in full, 8 in half
        need = params_due * (8 if half else 16)
        if need / cards > have:
            raise common.Fail("this model has %.3g billion parameters and needs about %d cards of this size; %d is here"
                              % (params_due / 1e9, math.ceil(need / have), cards), 2)
    settings = {"size": a.size, "shape": a.shape if a.size == "custom" else "", "cards": cards, "precision": precision, "ctx": a.ctx, "batch": a.batch, "accum": a.accum, "lr": a.lr, "warmup": a.warmup,
                "max_steps": max_steps, "max_tokens": a.max_tokens, "save_every": a.save_every,
                "eval_every": a.eval_every, "log_every": a.log_every, "eval_windows": a.eval_windows,
                "seed": a.seed, "device": device, "packed": a.packed, "tok": a.tok,
                "packed_meta_sha256": common.sha256_file(meta_path), "vocab_size": vocab,
                "tie_word_embeddings": common.TIE_EMBEDDINGS}

    torch.manual_seed(a.seed)
    step = 0
    config = build_config(shape, vocab, a.ctx, meta.get("bos", 1), meta.get("eos", 2))
    weights_dtype = torch.bfloat16 if half else torch.float32
    if a.resume:
        if not found:
            raise common.Fail("--resume: no complete checkpoint in %s" % a.out, 2)
        old = common.read_json(run_path)
        changed = [k for k in FIXED if old.get(k, BEFORE.get(k)) != settings[k]]
        if changed:
            raise common.Fail("--resume: these settings differ from the run so far: %s" % ", ".join(changed), 2)
        if not split and not os.path.exists(os.path.join(newest, "trainer.pt")):
            raise common.Fail("--resume: this save was written in pieces and cannot be read this way", 2)
        if split and not os.path.isdir(spread.checkpoint_dir(newest)):
            raise common.Fail("--resume: this run was saved on one card: carry it on with one card", 2)
    else:
        if found:
            raise common.Fail("%s already holds checkpoints: pass --resume or use a new folder" % a.out, 2)
        if first and os.path.exists(log_path):
            os.remove(log_path)
    if split:
        spread.start(device)
        model = spread.build(config, device, half, a.seed)
    elif a.resume:
        model = AutoModelForCausalLM.from_pretrained(newest, dtype=weights_dtype).to(device)
    else:
        model = build_model(shape, vocab, a.ctx, meta.get("bos", 1), meta.get("eos", 2)).to(weights_dtype).to(device)
    if checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    params = sum(p.numel() for p in model.parameters())  # of a split weight this is its whole size
    if first:
        print("parameters: %d (%.1f million), size %s, device %s, %d card%s, %d steps" %
              (params, params / 1e6, a.size, device, cards, "" if cards == 1 else "s", max_steps), flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    curve = (a.schedule, a.lr_floor)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda done: lr_factor(done + 1, a.warmup, max_steps, *curve))
    if a.resume:
        if split:
            spread.load(model, opt, newest)
            saved = torch.load(os.path.join(newest, "progress.pt"), map_location="cpu", weights_only=True)
        else:
            saved = torch.load(os.path.join(newest, "trainer.pt"), map_location="cpu", weights_only=True)
            opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        step = saved["step"]
        # the stored rate belongs to the old --max-steps: set the one this run's schedule gives the next step
        rates = [a.lr * lr_factor(step + 1, a.warmup, max_steps, *curve)] * len(opt.param_groups)
        for group, rate in zip(opt.param_groups, rates):
            group["lr"] = rate
        sched.last_epoch = step
        sched._last_lr = rates
        torch.set_rng_state(saved["rng_cpu"])
        if device == "cuda" and saved.get("rng_cuda") is not None and not split:
            torch.cuda.set_rng_state_all(saved["rng_cuda"])
        # lines past the checkpoint will be written again
        if first and os.path.exists(log_path):
            kept = []
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        if json.loads(line)["step"] <= step:
                            kept.append(line)
                    except (ValueError, KeyError):
                        pass
            with open(log_path, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(kept)
        if os.path.exists(stop_path):
            if first:
                os.remove(stop_path)
    history = common.read_json(run_path).get("resumed_at", []) + [step] if a.resume else []
    if first:
        common.write_json(run_path, {**settings, "parameters": params, "resumed_at": history})
    spread.barrier()

    log_file = open(log_path, "a", encoding="utf-8", newline="\n") if first else None

    def log(row):
        if not first:
            return
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()
        print(json.dumps({**row, "stage": "training" if row.get("type") == "train" else "score", "of": max_steps}), flush=True)  # standalone: the dashboard reads this

    state = {"held_loss": None, "held_step": None, "train_loss": None}

    def evaluate():
        if state["held_step"] != step:
            loss = common.window_loss(model, held, held_starts, a.ctx, a.batch, device, me, cards)
            state.update(held_loss=loss, held_step=step)
            log({"type": "eval", "step": step, "tokens": step * per_step, "held_loss": loss,
                 "ppl": math.exp(min(loss, 700))})
            if first:
                common.note("step %d held-back loss %.4f" % (step, loss))
        return state["held_loss"]

    def describe(folder, loss):
        for name in common.TOKENIZER_FILES:
            if os.path.exists(os.path.join(a.tok, name)):  # a ready-made tokenizer has no tokenizer.model
                shutil.copyfile(os.path.join(a.tok, name), os.path.join(folder, name))
        common.write_json(os.path.join(folder, "state.json"), {"step": step, "tokens": step * per_step, "held_loss": loss})

    progress = lambda: {"scheduler": sched.state_dict(), "step": step, "tokens": step * per_step, "rng_cpu": torch.get_rng_state()}

    def save():
        loss = evaluate()
        final = os.path.join(a.out, "ckpt-%d" % step)
        tmp = final + ".tmp"
        if first:
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
        spread.barrier()
        if split:  # every process writes its share of the weights and of the optimiser
            spread.save(model, opt, tmp)
        if first:
            if split:
                config.save_pretrained(tmp)
                torch.save(progress(), os.path.join(tmp, "progress.pt"))
            else:
                model.save_pretrained(tmp)
                torch.save({"optimizer": opt.state_dict(), "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None,
                            **progress()}, os.path.join(tmp, "trainer.pt"))
            describe(tmp, loss)
            shutil.rmtree(final, ignore_errors=True)
            common.replace(tmp, final)
            prune(a.out)
        spread.barrier()
        return final

    stopped, saved_at, last_ckpt = False, step if a.resume else None, newest if a.resume else None
    since_tokens, since_time, train_time, first_step = 0, 0.0, 0.0, step
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while step < max_steps:
        started = time.perf_counter()
        step += 1
        rate = opt.param_groups[0]["lr"]
        rng = np.random.default_rng([a.seed, step])
        total = 0.0
        for _ in range(a.accum):
            # one batch for all the cards is drawn, and each takes its own rows of it
            x = torch.from_numpy(data.batch(rng, a.batch * cards)[me * a.batch:(me + 1) * a.batch]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(input_ids=x[:, :-1], use_cache=False).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1)) / a.accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        spent = time.perf_counter() - started
        since_time += spent
        train_time += spent
        since_tokens += per_step
        total = spread.average(total, device)
        state["train_loss"] = total
        if not math.isfinite(total):
            raise common.Fail("the training loss is no longer a number at step %d" % step, step=step)

        log_step = step == 1 or step % a.log_every == 0 or step == max_steps
        if log_step:
            row = {"type": "train", "step": step, "tokens": step * per_step, "loss": total, "lr": rate,
                   "tokens_per_s": since_tokens / max(since_time, 1e-9)}
            if device == "cuda":
                row["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
            log(row)
            if first:
                common.note("step %d/%d loss %.4f lr %.2e %.0f tok/s" % (step, max_steps, total, rate, row["tokens_per_s"]))
            since_tokens, since_time = 0, 0.0
        stopping = log_step and spread.from_first(os.path.exists(stop_path) or bool(a.max_seconds and time.time() - began >= a.max_seconds))
        if (a.eval_every and step % a.eval_every == 0) or step == max_steps:
            evaluate()
        if stopping or step == max_steps or (a.save_every and step % a.save_every == 0):
            last_ckpt = save()
            saved_at = step
        if stopping:
            stopped = True
            break
    if saved_at != step:
        last_ckpt = save()
    if split:  # the finished weights, in the layout every other program reads
        spread.export(model, config, last_ckpt, half)
    if log_file:
        log_file.close()
    held_loss = common.read_json(os.path.join(last_ckpt, "state.json"))["held_loss"]
    spread.barrier()
    spread.stop()
    return {"out": a.out, "cards": cards, "stopped": stopped, "step": step, "max_steps": max_steps, "tokens_seen": step * per_step,
            "train_loss": state["train_loss"], "held_loss": held_loss, "ppl": math.exp(min(held_loss, 700)),
            "tokens_per_s": (step - first_step) * per_step / train_time if train_time else None,
            "parameters": params, "device": device, "checkpoint": last_ckpt, "warnings": warnings}


if __name__ == "__main__":
    args = parser().parse_args()
    if args.device != "cpu" or args.procs != "auto":
        spread.relaunch(args.procs)
    common.run_main("train", main)
