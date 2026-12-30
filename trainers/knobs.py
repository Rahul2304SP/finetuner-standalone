"""knobs.py: the expert settings both fine-tuning trainers take, so the two cannot drift apart.

Every one of them is listed on the page (app/plans.mjs) and changes something here. The defaults are what the trainers
did before these settings existed, so a run that does not touch them trains as it always has.
"""
import os
import json
import math
import time


def add_args(ap):
    ap.add_argument("--trials", type=int, default=0)
    ap.add_argument("--trial-steps", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.0, help="LoRA alpha; 0 = twice the rank")
    ap.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout")
    ap.add_argument("--warmup", type=float, default=0.05, help="share of the updates spent warming the learning rate up (0 to 0.5)")
    ap.add_argument("--schedule", choices=["cosine", "linear", "constant"], default="cosine")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--eval-steps", type=int, default=0, help="score the first --eval file every this many updates while training (0 = only before and after)")


def training_kwargs(a):
    """the TrainingArguments these settings stand for"""
    schedule = {"cosine": "cosine", "linear": "linear", "constant": "constant_with_warmup"}[a.schedule]
    return {**({"max_steps": a.trial_steps} if getattr(a, "trial_steps", 0) else {}), "lr_scheduler_type": schedule, "warmup_steps": float(a.warmup), "weight_decay": float(a.weight_decay)}


def live_score(a, model_ref, tok, render_all, new_stats, device, emit):
    """a TrainerCallback that draws the held-back loss while training, or None when it is off"""
    if a.patience and not a.eval_steps:
        a.eval_steps = 10
    if not a.eval_steps or not a.eval:
        return None
    from transformers import TrainerCallback
    import eval_loss

    files, _missing = eval_loss.parse(a.eval)
    if not files:
        return None
    name, path = files[0]
    data = render_all(tok, eval_loss.load_rows(path, a.eval_examples), min(a.max_len, a.eval_max_len), new_stats())[:a.eval_examples * 2]
    if not data:
        raise ValueError("No validation windows. Provide longer held-back examples or increase the evaluation sample.")

    ledger = os.path.join(a.out, "selection.json")

    class Live(TrainerCallback):
        best = None
        stale = 0

        def on_train_begin(self, args, state, control, **kw):
            if a.resume and os.path.exists(ledger):
                with open(ledger, encoding="utf8") as f:
                    saved = json.load(f)
                if saved["step"] <= state.global_step:
                    self.best, self.stale = saved["best"], saved["stale"]

        def on_step_end(self, args, state, control, **kw):
            if (state.global_step % a.eval_steps == 0 or state.global_step == state.max_steps) and not os.path.exists(os.path.join(a.out, "STOP")):
                got = eval_loss.score(model_ref, data, tok.pad_token_id, device, a.eval_batch)
                if got["loss"] is not None:
                    loss = got["loss"]
                    if not math.isfinite(loss):
                        raise ValueError("Validation loss is not finite")
                    if self.best is None or loss < self.best["loss"]:
                        self.best = dict(loss=loss, step=state.global_step)
                        self.stale = 0
                        folder = os.path.join(a.out, "best")
                        model_ref.save_pretrained(folder)
                        tok.save_pretrained(folder)
                    else:
                        self.stale += 1
                    stopped = bool(a.patience and self.stale >= a.patience)
                    with open(ledger + ".tmp", "w", encoding="utf8") as f:
                        json.dump(dict(step=state.global_step, best=self.best, stale=self.stale, stopped=stopped), f)
                    os.replace(ledger + ".tmp", ledger)
                    emit(type="eval", step=state.global_step, held_loss=round(loss, 5), best=self.best)
                    if stopped:
                        control.should_training_stop = True
                        control.should_save = True
                        emit(stage="note", message="Early stop. Best validation checkpoint at update %d." % self.best["step"])

    return Live()
