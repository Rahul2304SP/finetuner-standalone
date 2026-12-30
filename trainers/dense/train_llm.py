"""TASK-271 (text recipe D1): a LoRA on a chat model, from documents (continued training on text chunks) and/or chat rows (loss on the
reply only, with the base model's own chat template), based on lib/factory/train_lora.py.

16-bit LoRA when the model is small (the recipe sets --bits 16 for up to about 10B parameters: Qwen3.5-9B bf16 uses about 22 GB), QLoRA
(nf4 on load) otherwise. LoRA on every Linear layer of the language model, never the vision tower. gradient checkpointing, cosine
schedule, a part-way save every epoch (the last two are kept in <out>/checkpoints). The time estimate comes from the first 10 steps.
No web call is ever made (the recipe sets the offline switches). Prints one JSON object per line.

    python train_llm.py --base DIR --train train.jsonl --out DIR [--bits 16|4] [--epochs 2] [--lr 2e-4] [--rank 16] [--max-len 2048]
                        [--batch 1] [--grad-accum 8] [--seed 13]
    python train_llm.py ... --dry-run     reads the data and prints the plan; loads no model, touches no GPU
    python train_llm.py --selftest        checks the data rendering and the layer choice on a fake tokenizer; no model, no GPU
    python train_llm.py --base DIR --check-template   runs the same rendering checks on the model's own tokenizer; no model, no GPU

Chat rows go through the base model's own template whole, so each family's end marker is the one it uses (never a guessed one). A
conversation too long for --max-len loses whole older exchanges; the system message and the prompt are never cut. Rows that cannot be
used are counted and printed with the data step.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_common import select_lora_targets  # noqa: E402
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # standalone: trainers/eval_loss.py
import eval_loss  # noqa: E402
import knobs  # noqa: E402


def emit(**kw):
    print(json.dumps(kw), flush=True)


def steps_for(n, batch, grad_accum, epochs):
    # the Trainer's own count: optimiser steps per epoch round up on their own (ceil of batches over grad_accum), then times the epochs.
    # The old ceil(n * epochs / (batch * grad_accum)) came out one short for hmrcq (84/83 on the page, 26-Nov).
    return max(1, math.ceil(epochs * math.ceil(math.ceil(n / max(1, batch)) / max(1, grad_accum))))


def load_tokenizer(base):
    """the base model's own tokenizer: from its folder, or from inside its GGUF file"""
    from transformers import AutoTokenizer
    if str(base).lower().endswith(".gguf"):
        return AutoTokenizer.from_pretrained(os.path.dirname(os.path.abspath(base)), gguf_file=os.path.basename(base))
    return AutoTokenizer.from_pretrained(base)


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def new_stats():
    """what happened to the chat rows; printed with the data step so a lost reply is never silent"""
    return {"chat_rows": 0, "chat_used": 0, "malformed": 0, "no_template": 0, "too_long": 0, "turns_dropped": 0, "reply_clipped": 0, "template_fallback": 0}


def chat_text(tok, msgs, gen):
    """the base model's own chat template, thinking off where the template has that switch"""
    kw = {"tokenize": False, "add_generation_prompt": gen}
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, **kw)


def reply_end(tok):
    """what the template writes after a reply (Qwen: "<|im_end|>\\n"), learnt from a dummy exchange; the eos token if it writes nothing"""
    mark = "REPLY_MARK_271"
    try:
        full = chat_text(tok, [{"role": "user", "content": "Q"}, {"role": "assistant", "content": mark}], False)
        i = full.rfind(mark)
        if i >= 0 and full[i + len(mark):].strip():
            return full[i + len(mark):]
    except Exception:
        pass
    return getattr(tok, "eos_token", None) or ""


def split_turns(tok, msgs):
    """(prompt text, reply text, fallback): the whole conversation goes through the template, and the reply is what the template writes
    after the prompt the model sees at inference, end marker included. A template that rewrites earlier turns (so the prompt is not a
    prefix of the whole) falls back to the reply plus the template's own end marker."""
    prompt = chat_text(tok, msgs[:-1], True)
    full = chat_text(tok, msgs, False)
    content = msgs[-1]["content"]
    if full.startswith(prompt) and content.strip() and content.strip() in full[len(prompt):]:
        reply = full[len(prompt):]
        if reply.rstrip().endswith(content.rstrip()):  # the template wrote no end marker: add the eos so the model learns to stop
            reply += getattr(tok, "eos_token", None) or ""
        return prompt, reply, False
    return prompt, content + reply_end(tok), True


def _drop_oldest_turn(msgs):
    """drops the oldest exchange that is neither a system message nor the last exchange; False when there is none to drop"""
    idx = next((i for i, m in enumerate(msgs[:-2]) if m["role"] != "system"), None)
    if idx is None:
        return False
    del msgs[idx]
    while idx < len(msgs) - 2 and msgs[idx]["role"] == "assistant":  # never leave an answer with no question before it
        del msgs[idx]
    return True


def render_messages(tok, messages, max_len, stats=None):
    """(input_ids, labels), or None for a row that cannot be used. The loss covers only the reply. A conversation too long for max_len
    loses whole older exchanges (system messages and the last exchange stay); if the last exchange alone is still too long, the reply is
    clipped when the prompt fits with room to spare, and the row is skipped otherwise. The prompt is never cut, so instructions survive."""
    stats = stats if stats is not None else new_stats()
    stats["chat_rows"] += 1
    ok_roles = ("system", "user", "assistant")
    if (not isinstance(messages, list) or len(messages) < 2 or not all(isinstance(m, dict) and m.get("role") in ok_roles and isinstance(m.get("content"), str) for m in messages)
            or messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip() or not any(m["role"] == "user" for m in messages[:-1])):
        stats["malformed"] += 1
        return None
    if not getattr(tok, "chat_template", None):
        stats["no_template"] += 1
        return None
    msgs = [dict(role=m["role"], content=m["content"]) for m in messages]
    while True:
        try:
            prompt, reply, fallback = split_turns(tok, msgs)
        except Exception:  # the template refused this conversation (for example roles out of order)
            stats["malformed"] += 1
            return None
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        r_ids = tok(reply, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(r_ids) <= max_len or not _drop_oldest_turn(msgs):
            break
        stats["turns_dropped"] += 1
    if len(p_ids) + len(r_ids) > max_len:
        if len(p_ids) > max_len - 16:
            stats["too_long"] += 1
            return None
        r_ids = r_ids[: max_len - len(p_ids)]
        stats["reply_clipped"] += 1
    stats["chat_used"] += 1
    if fallback:
        stats["template_fallback"] += 1
    return p_ids + r_ids, [-100] * len(p_ids) + r_ids


def render_text(tok, text, max_len):
    """continued training on a chunk: every token is a target; a chunk longer than max_len is split into windows"""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    eos = getattr(tok, "eos_token_id", None)
    if eos is not None:
        ids = ids + [eos]
    return [(ids[i:i + max_len], ids[i:i + max_len]) for i in range(0, len(ids), max_len) if len(ids[i:i + max_len]) > 8]


def render_all(tok, rows, max_len, stats=None):
    stats = stats if stats is not None else new_stats()
    out = []
    for r in rows:
        if "messages" in r:
            got = render_messages(tok, r["messages"], max_len, stats)
            if got is not None:
                out.append(got)
        elif "text" in r:
            out.extend(render_text(tok, r["text"], max_len))
    return out


class FakeTok:
    """a tokenizer for the selftest: one token per character; a template that writes <role>content</s> for each turn"""
    chat_template = "fake"
    eos_token = "</s>"
    eos_token_id = 0

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        return "".join(f"<{m['role']}>{m['content']}</s>" for m in msgs) + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 250 + 1 for c in text]}

    def decode(self, ids):
        return "".join(chr(i - 1) for i in ids)  # the test texts are ASCII, so the mapping above inverts


class RewritingTok(FakeTok):
    """a template whose generation prompt is not how it writes a finished reply (an empty thinking block only in the prompt), so the
    prompt is no prefix of the whole conversation"""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        return "".join(f"<{m['role']}>{m['content']}</s>" for m in msgs) + ("<assistant><think></think>" if add_generation_prompt else "")


def _reply_text(tok, got):
    """(the reply the loss covers, the prompt before it), decoded"""
    ids, lab = got
    n_prompt = sum(1 for x in lab if x == -100)
    return tok.decode(lab[n_prompt:]), tok.decode(ids[:n_prompt])


def check_rendering(tok):
    """the checks a real tokenizer must pass before training (the selftest runs them on the fake ones, --check-template on a model)"""
    conv = [{"role": "system", "content": "SYSTEM RULES"}, {"role": "user", "content": "first question"}, {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"}, {"role": "assistant", "content": "the second answer"}]
    st = new_stats()
    got = render_messages(tok, conv, 4096, st)
    assert got is not None, ("a well-formed conversation was refused", st)
    reply, prompt = _reply_text(tok, got)
    end = reply_end(tok)
    # the reply may open with the template's own header (gpt-oss writes "<|channel|>final<|message|>" before it), which the model must learn too
    head = reply.split("the second answer")[0] if "the second answer" in reply else None
    assert head is not None and len(head) < 64 and reply.rstrip().endswith(end.strip()) and end.strip(), ("the loss covers the last reply and its end marker", reply, end)
    assert "second question" in prompt and "second question" not in reply and "first answer" not in reply, ("no prompt token is a target", prompt, reply)
    assert "SYSTEM RULES" in prompt or "SYSTEM RULES" in tok.decode(got[0]), ("the system message reaches the model", prompt)
    return {"reply_end": end, "template_fallback": st["template_fallback"] == 1, "prompt_tokens": sum(1 for x in got[1] if x == -100), "reply_tokens": sum(1 for x in got[1] if x != -100)}


def selftest():
    tok = FakeTok()
    ids, lab = render_messages(tok, [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}], 100)
    n_prompt = len(tok.apply_chat_template([{"role": "user", "content": "hello"}]))
    assert len(ids) == len(lab) and lab[:n_prompt] == [-100] * n_prompt and all(x != -100 for x in lab[n_prompt:]), "the loss must cover the reply only"
    assert _reply_text(tok, (ids, lab))[0] == "world</s>", "the reply ends with the template's own end marker, not a guessed one"
    r = check_rendering(tok)
    assert r["reply_end"] == "</s>" and not r["template_fallback"], r
    rt = RewritingTok()
    r2 = check_rendering(rt)
    assert r2["template_fallback"] and r2["reply_end"] == "</s>", r2
    got = render_messages(rt, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], 100)
    assert _reply_text(rt, got) == ("yo</s>", "<user>hi</s><assistant><think></think>"), "the fallback trains on what the model sees at inference: the generation prompt, then the reply"
    # too long: older exchanges go whole, the system message stays, the prompt is never cut
    st = new_stats()
    long_conv = [{"role": "system", "content": "RULES"}] + [m for k in range(3) for m in ({"role": "user", "content": f"q{k}" + "x" * 40}, {"role": "assistant", "content": f"a{k}" + "y" * 40})]
    got = render_messages(tok, long_conv, 140, st)
    reply, prompt = _reply_text(tok, got)
    assert got and len(got[0]) <= 140 and prompt.startswith("<system>RULES</s>") and "q2" in prompt and "q0" not in prompt and reply.startswith("a2") and reply.endswith("</s>"), (prompt, reply)
    assert st["turns_dropped"] == 2 and st["reply_clipped"] == 0 and st["chat_used"] == 1, st
    # the last exchange alone too long: a short prompt keeps it with the reply clipped (counted); a prompt over the limit skips the row
    st = new_stats()
    got = render_messages(tok, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "y" * 500}], 100, st)
    assert got and len(got[0]) == 100 and st["reply_clipped"] == 1, st
    assert render_messages(tok, [{"role": "user", "content": "x" * 500}, {"role": "assistant", "content": "y"}], 100, st) is None and st["too_long"] == 1, st
    # malformed rows are refused and counted, never trained on
    for bad in ([{"role": "user", "content": "q"}], [{"role": "user", "content": "q"}, {"role": "user", "content": "q"}], [{"role": "assistant", "content": "a"}, {"role": "assistant", "content": "a"}],
                [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}], [{"role": "tool", "content": "q"}, {"role": "assistant", "content": "a"}], "not a list"):
        assert render_messages(tok, bad, 100, st) is None, bad
    assert st["malformed"] == 6, st
    nt = FakeTok()
    nt.chat_template = None
    assert render_messages(nt, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], 100, st) is None and st["no_template"] == 1, st
    wins = render_text(tok, "z" * 250, 100)
    assert [len(w[0]) for w in wins] == [100, 100, 51] and wins[0][0] == wins[0][1], wins
    mods = [("model.language_model.layers.0.linear_attn.in_proj_qkv", True), ("model.language_model.layers.0.linear_attn.in_proj_z", True), ("model.language_model.layers.0.linear_attn.in_proj_b", True),
            ("model.language_model.layers.0.linear_attn.in_proj_a", True), ("model.language_model.layers.0.linear_attn.out_proj", True), ("model.language_model.layers.3.self_attn.q_proj", True),
            ("model.language_model.layers.3.mlp.down_proj", True), ("model.language_model.layers.3.input_layernorm", False), ("model.visual.blocks.0.attn.qkv", True), ("model.visual.merger.mlp.0", True),
            ("model.language_model.embed_tokens", True), ("lm_head", True)]
    got = select_lora_targets(mods)
    assert len(got) == 7 and all("visual" not in g and "lm_head" not in g and "embed" not in g for g in got), got
    for needed in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
        assert any(g.endswith(needed) for g in got), needed
    # the step count is the Trainer's: hmrcq 329 examples, batch 1, accumulate 8, 2 epochs = 42 a epoch = 84, as it ran (the old rule said 83)
    assert steps_for(329, 1, 8, 2) == 84 and steps_for(320, 1, 8, 2) == 80 and steps_for(5, 2, 8, 3) == 3 and steps_for(0, 1, 8, 1) == 1, "steps_for"
    emit(result={"ok": True, "selftest": "train_llm"})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--train")
    ap.add_argument("--out")
    ap.add_argument("--bits", type=int, default=16, choices=[4, 16])
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-template", action="store_true")
    ap.add_argument("--save-steps", type=int, default=0, help="save part-way every this many steps (0 = every epoch)")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop cleanly, with a save, after this long (0 = no limit)")
    ap.add_argument("--resume", action="store_true", help="carry on from the newest save in <out>/checkpoints")
    ap.add_argument("--device", default="cuda")
    eval_loss.add_args(ap)
    knobs.add_args(ap)
    ap.add_argument("--targets", choices=["all", "attention", "mlp"], default="all", help="which layers get a LoRA")
    ap.add_argument("--full", action="store_true", help="train every language weight instead of a LoRA; the result is a whole model in <out>/full")
    ap.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default="adamw")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.check_template:  # loads the tokenizer only: no model, no GPU
        tok = load_tokenizer(a.base)
        emit(result={"ok": True, "check_template": os.path.basename(os.path.normpath(a.base)), **check_rendering(tok)})
        return 0
    import trials
    if not a.dry_run:
        trials.tune(a, emit)
    rows = load_rows(a.train)
    n_text = sum(1 for r in rows if "text" in r)
    n_chat = sum(1 for r in rows if "messages" in r)
    if a.dry_run:
        steps = steps_for(len(rows), a.batch, a.grad_accum, a.epochs)
        emit(result={"ok": True, "dry_run": True, "rows": len(rows), "text_rows": n_text, "chat_rows": n_chat, "bits": a.bits, "epochs": a.epochs, "steps_estimate": steps, "base_exists": os.path.isdir(a.base or ""), "gpu_touched": False})
        return 0

    os.makedirs(a.out, exist_ok=True)
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from llm_common import load_text_model, linear_modules, target_regex, NOT_LANGUAGE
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
    if stats["turns_dropped"] or stats["reply_clipped"]:  # said plainly in the job log, never silent (27-Nov, NEVER TRUNCATE): what a training window of max_len tokens leaves out
        emit(stage="note", message=f"the training window is {a.max_len} tokens: {stats['turns_dropped']} older exchanges of long chats were left out WHOLE (never part of one), and {stats['reply_clipped']} replies longer than the window train on their first {a.max_len} tokens; raise maxLen to keep more")
    if not data:
        emit(result={"ok": False, "error": "NoUsableRows", "stats": stats})
        return 1

    stopped_at = {}

    if a.curriculum:
        data.sort(key=lambda item: (len(item[0]), len(set(item[0]))))

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(data)

        def __getitem__(self, i):
            ids, lab = data[i]
            return {"input_ids": ids, "labels": lab}

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    if a.full and a.bits == 4:
        emit(result={"ok": False, "error": "full training cannot be done in 4-bit"})
        return 1
    if a.bits == 4:
        emit(stage="note", message="4-bit training is not recommended for the Qwen3.5/3.6/3.8 family by Unsloth; results may be weaker")
    on_card = a.device.startswith("cuda") and torch.cuda.is_available()  # standalone: --device cpu exists for the tests
    model, cls = load_text_model(a.base, bits=a.bits, device_map={"": 0 if on_card else "cpu"}, dtype=None if on_card else torch.float32)
    if a.bits == 4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if a.full:
        if a.init_adapter:  # carry on from what is in use: its add-on is folded into the weights first
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, a.init_adapter).merge_and_unload()
            emit(stage="note", message=f"the add-on in {a.init_adapter} was folded into the weights first")
        for name, p in model.named_parameters():  # a picture or sound tower gets nothing from text, so it is left as it is
            p.requires_grad = not any(part in name for part in NOT_LANGUAGE)
        targets = []
    elif a.init_adapter:  # standalone: carry on from the adapter that is in use, on the same base model
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        targets = sorted({n.split(".lora_")[0] for n, p in model.named_parameters() if p.requires_grad})
        emit(stage="note", message=f"carrying on from the adapter in {a.init_adapter}; its rank and layers are kept")
    else:
        targets = select_lora_targets(linear_modules(model))
        if a.targets != "all":
            want = ("attn", "attention") if a.targets == "attention" else ("mlp", "feed_forward", "block_sparse_moe")
            targets = [t for t in targets if any(w in part for part in t.split(".") for w in want)]
            if not targets:
                emit(result={"ok": False, "error": "this model has no %s layers by name; choose all layers" % a.targets})
                return 1
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha or a.rank * 2, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM", target_modules=target_regex(targets)))
    if a.eval and not (a.resume and os.path.exists(os.path.join(a.out, "eval-before.json"))):
        eval_loss.run("before", a, model, tok, render_all, new_stats, emit, a.device if on_card else "cpu")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_steps = steps_for(len(data), a.batch, a.grad_accum, a.epochs)
    emit(stage="loaded", loader=cls, seconds=round(time.time() - t0, 1), lora_layers=len(targets), full=a.full, trainable_m=round(trainable / 1e6, 1), steps=total_steps, progress=5)

    average_tokens = sum(len(x) for x, _ in data) / len(data)

    class Progress(TrainerCallback):
        def __init__(self):
            self.t0 = None

        def on_train_begin(self, args, state, control, **kw):
            self.t0 = time.time()
            self.s0 = state.global_step

        def on_step_end(self, args, state, control, **kw):  # standalone: a leg can end early, with a save, and carry on later
            asked = os.path.exists(os.path.join(a.out, "STOP"))
            if (asked or (a.max_seconds and time.time() - self.t0 >= a.max_seconds)) and state.global_step < state.max_steps:
                control.should_save = True
                control.should_training_stop = True
                stopped_at["step"], stopped_at["of"] = state.global_step, state.max_steps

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
            seconds = (time.time() - self.t0) / max(1, done)
            emit(stage="training", step=min(step, of), step_s=round(seconds, 5),
                 tokens_per_s=round(average_tokens * a.batch * a.grad_accum / max(seconds, 1e-6)), of=of, loss=round(logs["loss"], 4), eta_s=eta, progress=round(5 + 90 * min(step, of) / of))

    args = TrainingArguments(
        output_dir=os.path.join(a.out, "checkpoints"), per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, learning_rate=a.lr, **knobs.training_kwargs(a), logging_steps=1,
        save_strategy="steps" if a.save_steps else "epoch", save_steps=a.save_steps or 500, save_total_limit=1 if a.full else 2, max_grad_norm=1.0, bf16=on_card, use_cpu=not on_card, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if a.bits == 4 else "adamw_bnb_8bit" if a.optimizer == "adamw8bit" else "adamw_torch", report_to=[], dataloader_num_workers=0, remove_unused_columns=False, seed=a.seed, disable_tqdm=True)
    live = knobs.live_score(a, model, tok, render_all, new_stats, a.device if on_card else "cpu", emit)
    trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate, callbacks=[Progress()] + ([live] if live else []))
    if a.curriculum:
        trainer._get_train_sampler = lambda *args, **kwargs: torch.utils.data.SequentialSampler(trainer.train_dataset)
    if on_card:
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    last = None
    ck_dir = os.path.join(a.out, "checkpoints")
    if a.resume and os.path.isdir(ck_dir):  # trainer_state.json is the last file of a save: a save cut short is never picked
        cks = sorted(int(n.split("-")[1]) for n in os.listdir(ck_dir) if n.startswith("checkpoint-") and n.split("-")[1].isdigit() and os.path.exists(os.path.join(ck_dir, n, "trainer_state.json")))
        if cks:
            last = os.path.join(ck_dir, f"checkpoint-{cks[-1]}")
            emit(stage="note", message=f"carrying on from the save at step {cks[-1]}")
    out = trainer.train(resume_from_checkpoint=last)
    if stopped_at:  # no adapter folder yet, so nothing takes a half-trained one for the finished one
        emit(result={"ok": True, "finished": False, "step": stopped_at["step"], "of": stopped_at["of"], "checkpoints": ck_dir})
        return 0
    if a.trial_steps:
        eval_loss.run("after", a, model, tok, render_all, new_stats, emit, a.device if on_card else "cpu")
        return 0
    adapter = os.path.join(a.out, "full" if a.full else "adapter")
    trainer.model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    if a.full:  # the small files of the original that the weights do not carry
        import shutil
        for name in os.listdir(a.base):
            if name.endswith((".json", ".jinja", ".model", ".txt")) and not os.path.exists(os.path.join(adapter, name)) and "index" not in name:
                shutil.copyfile(os.path.join(a.base, name), os.path.join(adapter, name))
    elif a.base.lower().endswith(".gguf"):  # llama.cpp's adapter converter needs a folder with the base model's config, which a GGUF has not
        model.config.save_pretrained(os.path.join(a.out, "base-config"))
        tok.save_pretrained(os.path.join(a.out, "base-config"))
    scores = eval_loss.run("after", a, model, tok, render_all, new_stats, emit, a.device if on_card else "cpu") if a.eval else {}
    emit(result={"ok": True, "finished": True, ("full" if a.full else "adapter"): adapter, "examples": len(data), "chat": stats, "epochs": a.epochs, "steps": total_steps, "train_loss": round(out.training_loss, 4), "train_seconds": round(time.time() - t1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if on_card else 0.0, "loader": cls, "bits": a.bits, "scores": scores})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # the kind of error only: a message can quote a training example
        emit(result={"ok": False, "error": type(e).__name__ if not isinstance(e, RuntimeError) else str(e)[:300]})
        raise
