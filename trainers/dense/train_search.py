"""train_search.py: teach a search model (embedding) or a re-ranker on a corpus.

These models do not write, so they are not taught to continue text. They are taught to find the right passage for a
question. The pairs come from the material itself: one sentence is taken out of a passage and used as the question, and
the passage it came from is the answer; a chat row gives a real question and its reply. The other passages in the same
group are the wrong answers.

    python train_search.py --kind embed|rerank --base DIR --train train.jsonl --out DIR [--eval held=F --eval ordinary=F]

Writes <out>/adapter (the LoRA), <merged> (a whole model folder that any program can load), eval-before.json and
eval-after.json. The score is how wrong the model is at picking the right passage (lower is better), with the share it
picks first time beside it. The same questions and passages are used before and after.
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import time

INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
BGE_QUERY = "Represent this sentence for searching relevant passages: "
RERANK_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. '
                 'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TEMPERATURE = 0.05


def emit(**kw):
    print(json.dumps(kw), flush=True)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def passages(text, chars):
    """paragraphs joined into pieces of about `chars` characters"""
    out, part = [], ""
    for s in sentences(text):
        if part and len(part) + len(s) > chars:
            out.append(part)
            part = ""
        part = f"{part} {s[:chars]}".strip()
    if part:
        out.append(part)
    return out


def pairs_from(path, chars, seed, limit=0):
    """-> [(question, passage)]"""
    rng = random.Random(seed)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if messages:  # a real question and its answer
                asked = [m["content"] for m in messages if m.get("role") == "user"]
                told = [m["content"] for m in messages if m.get("role") == "assistant"]
                if asked and told and told[-1].strip():
                    out.append((asked[-1].strip()[:500], told[-1].strip()[:chars]))
            else:
                for piece in passages(str(row.get("text") or ""), chars):
                    parts = sentences(piece)
                    good = [i for i, s in enumerate(parts) if 30 <= len(s) <= 300]
                    if len(parts) < 3 or not good:
                        continue
                    i = rng.choice(good)
                    out.append((parts[i], " ".join(parts[:i] + parts[i + 1:])))
            if limit and len(out) >= limit:
                return out[:limit]
    return out


def pooling_of(base):
    try:
        with open(os.path.join(base, "1_Pooling", "config.json"), encoding="utf-8") as f:
            c = json.load(f)
    except OSError:
        return "cls"
    if c.get("pooling_mode_lasttoken") or c.get("pooling_mode") == "lasttoken":
        return "last"
    if c.get("pooling_mode_mean_tokens") or c.get("pooling_mode") == "mean":
        return "mean"
    return "cls"


def query_prefix(base, pooling):
    try:
        with open(os.path.join(base, "config_sentence_transformers.json"), encoding="utf-8") as f:
            said = json.load(f).get("prompts", {}).get("query")
        if said:
            return said
    except OSError:
        pass
    return BGE_QUERY if re.search(r"bge", base, re.I) else ""


class Embedder:
    def __init__(self, base, device, max_len):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(base)
        self.pooling = pooling_of(base)
        self.tok.padding_side = "left" if self.pooling == "last" else "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.prefix = query_prefix(base, self.pooling)
        self.model = AutoModel.from_pretrained(base, dtype="auto").to(device)
        self.device = device
        self.max_len = min(max_len, int(getattr(self.model.config, "max_position_embeddings", max_len)))

    def vectors(self, texts):
        import torch
        import torch.nn.functional as F
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
        hidden = self.model(**enc).last_hidden_state.float()
        if self.pooling == "cls":
            out = hidden[:, 0]
        elif self.pooling == "last":
            out = hidden[:, -1]
        else:
            mask = enc["attention_mask"].unsqueeze(-1)
            out = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return F.normalize(torch.nan_to_num(out), dim=-1)

    def scores(self, queries, docs):
        """a table: how close each question is to each passage"""
        return self.vectors([self.prefix + q for q in queries]) @ self.vectors(docs).T / TEMPERATURE

    def batch_loss(self, batch, rng):
        import torch
        import torch.nn.functional as F
        s = self.scores([q for q, _ in batch], [p for _, p in batch])
        return F.cross_entropy(s, torch.arange(len(batch), device=s.device))

    def held(self, pairs, batch):
        """each question against every held passage"""
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            q = torch.cat([self.vectors([self.prefix + x for x, _ in pairs[i:i + batch]]) for i in range(0, len(pairs), batch)])
            d = torch.cat([self.vectors([x for _, x in pairs[i:i + batch]]) for i in range(0, len(pairs), batch)])
            s = q @ d.T / TEMPERATURE
            want = torch.arange(len(pairs), device=s.device)
            return float(F.cross_entropy(s, want)), float((s.argmax(1) == want).float().mean())


class Reranker:
    wrong = 3  # wrong passages beside each right one while training; 7 for the score

    def __init__(self, base, device, max_len):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(base)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.head = self.tok.encode(RERANK_PREFIX, add_special_tokens=False)
        self.tail = self.tok.encode(RERANK_SUFFIX, add_special_tokens=False)
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.model = AutoModelForCausalLM.from_pretrained(base, dtype="auto").to(device)
        self.device = device
        self.max_len = min(max_len, int(getattr(self.model.config, "max_position_embeddings", max_len)))

    def logits(self, rows):
        """rows: [(question, passage)] -> the margin of "yes" over "no" for each"""
        import torch
        room = max(16, self.max_len - len(self.head) - len(self.tail))
        ids = [self.head + self.tok(f"<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {d}", add_special_tokens=False, truncation=True, max_length=room)["input_ids"] + self.tail for q, d in rows]
        n = max(len(x) for x in ids)
        pad = self.tok.pad_token_id
        x = torch.tensor([[pad] * (n - len(i)) + i for i in ids], device=self.device)
        mask = torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in ids], device=self.device)
        position = (mask.cumsum(-1) - 1).clamp(min=0)
        out = self.model(input_ids=x, attention_mask=mask, position_ids=position, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return out[:, self.yes] - out[:, self.no]

    def group(self, i, pool, wrong, rng):
        others = rng.sample([j for j in range(len(pool)) if j != i], min(wrong, len(pool) - 1))
        q = pool[i][0]
        return [(q, pool[i][1])] + [(q, pool[j][1]) for j in others]

    def batch_loss(self, batch, rng):
        import torch
        import torch.nn.functional as F
        loss = 0.0
        for i in range(len(batch)):
            rows = self.group(i, batch, self.wrong, rng)
            margin = self.logits(rows)
            want = torch.zeros_like(margin)
            want[0] = 1
            loss = loss + F.binary_cross_entropy_with_logits(margin, want)
        return loss / len(batch)

    def held(self, pairs, batch):
        import torch
        import torch.nn.functional as F
        rng = random.Random(7)  # the same wrong passages before and after
        total, right = 0.0, 0
        with torch.no_grad():
            for i in range(len(pairs)):
                rows = self.group(i, pairs, 7, rng)
                margin = torch.cat([self.logits(rows[k:k + batch]) for k in range(0, len(rows), batch)])
                total += float(F.cross_entropy(margin.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=margin.device)))
                right += int(margin.argmax() == 0)
        return total / len(pairs), right / len(pairs)


def score(when, teacher, files, a):
    out = {}
    was = teacher.model.training
    teacher.model.eval()
    for name, rows in files.items():
        loss, first = teacher.held(rows, max(2, a.eval_batch * 4))
        out[name] = {"loss": round(loss, 5), "picked_first": round(first, 4), "examples": len(rows)}
        emit(stage="eval", when=when, name=name, loss=out[name]["loss"], picked_first=out[name]["picked_first"])
    if was:
        teacher.model.train()
    with open(os.path.join(a.out, f"eval-{when}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


def copy_side_files(base, to):
    """what the search programs read beside the weights (pooling, prompts): copied from the base model"""
    for entry in os.scandir(base):
        if entry.is_dir() and re.match(r"^\d+_", entry.name):
            shutil.copytree(entry.path, os.path.join(to, entry.name), dirs_exist_ok=True)
        elif entry.is_file() and entry.name in ("modules.json", "config_sentence_transformers.json", "sentence_bert_config.json", "vocab.txt", "chat_template.jinja"):
            shutil.copy2(entry.path, os.path.join(to, entry.name))


def newest(folder):
    if not os.path.isdir(folder):
        return None
    found = [(int(m.group(1)), os.path.join(folder, n)) for n in os.listdir(folder) if (m := re.match(r"^checkpoint-(\d+)$", n))]
    return max(found) if found else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["embed", "rerank"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merged", help="where the whole taught model is written (default <out>/merged)")
    ap.add_argument("--eval", action="append", default=[])
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16, help="pairs compared together")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-adapter")
    ap.add_argument("--eval-examples", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    device = a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    emit(stage="load", message="loading the model and the pairs")

    chars = max(300, a.max_len * 3)
    data = pairs_from(a.train, chars, a.seed)
    if len(data) < 4:
        emit(result={"ok": False, "error": "too little material to make question and passage pairs: add more documents"})
        return
    files = {}
    for spec in a.eval:
        name, _, path = spec.partition("=")
        rows = pairs_from(path, chars, 7, a.eval_examples) if path and os.path.exists(path) else []
        if len(rows) >= 2:
            files[name] = rows
    teacher = (Embedder if a.kind == "embed" else Reranker)(a.base, device, a.max_len)
    teacher.model = teacher.model.float()  # small models: trained in full precision
    if a.init_adapter:
        teacher.model = PeftModel.from_pretrained(teacher.model, a.init_adapter, is_trainable=True)
    else:
        teacher.model = get_peft_model(teacher.model, LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=a.dropout, target_modules="all-linear"))

    batch = max(2, min(a.batch, len(data)))
    per_epoch = max(1, len(data) // batch)
    total = max(1, math.ceil(per_epoch * a.epochs / a.grad_accum))
    checkpoints = os.path.join(a.out, "checkpoints")
    params = [p for p in teacher.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    warm = max(1, int(total * a.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))

    step = 0
    last = newest(checkpoints) if a.resume else None
    before_file = os.path.join(a.out, "eval-before.json")
    if last:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = torch.load(os.path.join(last[1], "state.pt"), map_location="cpu", weights_only=True)
        set_peft_model_state_dict(teacher.model, load_file(os.path.join(last[1], "adapter_model.safetensors")))
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step = state["step"]
    if last and os.path.exists(before_file):
        with open(before_file, encoding="utf-8") as f:
            before = json.load(f)
    else:
        before = score("before", teacher, files, a)

    def save(folder):
        os.makedirs(folder, exist_ok=True)
        teacher.model.save_pretrained(folder)

    # the order of the pairs depends only on the seed and the epoch, so a resumed run carries on where it was
    def order(epoch):
        picks = list(range(len(data)))
        random.Random(a.seed * 1000 + epoch).shuffle(picks)
        return picks

    teacher.model.train()
    start, shown, running = time.time(), time.time(), None
    stop = os.path.join(a.out, "STOP")
    epoch, picks = -1, []
    while step < total:
        opt.zero_grad(set_to_none=True)
        for k in range(a.grad_accum):
            at = step * a.grad_accum + k
            if at // per_epoch != epoch:
                epoch = at // per_epoch
                picks = order(epoch)
            i = (at % per_epoch) * batch
            loss = teacher.batch_loss([data[j] for j in picks[i:i + batch]], rng) / a.grad_accum
            loss.backward()
            running = float(loss) * a.grad_accum if running is None else 0.9 * running + 0.1 * float(loss) * a.grad_accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 5 == 0 or step == total or time.time() - shown > 20:
            shown = time.time()
            emit(type="train", step=step, loss=round(running, 5), lr=sched.get_last_lr()[0])
            emit(stage="train", step=step, of=total, loss=round(running, 5), eta_s=round((time.time() - start) / max(1, step) * (total - step)))
        asked = os.path.exists(stop)
        late = a.max_seconds and time.time() - start > a.max_seconds
        if asked or late or (a.save_steps and step % a.save_steps == 0 and step < total):
            folder = os.path.join(checkpoints, f"checkpoint-{step}")
            save(folder)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, os.path.join(folder, "state.pt"))
            for old in sorted(int(n.split("-")[1]) for n in os.listdir(checkpoints) if n.startswith("checkpoint-"))[:-2]:
                shutil.rmtree(os.path.join(checkpoints, f"checkpoint-{old}"), ignore_errors=True)
        if (asked or late) and step < total:
            if asked:
                os.remove(stop)
            emit(result={"ok": True, "finished": False, "step": step, "of": total, "checkpoints": checkpoints})
            return

    after = score("after", teacher, files, a)
    adapter = os.path.join(a.out, "adapter")
    save(adapter)
    teacher.tok.save_pretrained(adapter)
    emit(stage="save", message="writing the taught model")
    merged = a.merged or os.path.join(a.out, "merged")
    whole = teacher.model.merge_and_unload()
    whole.save_pretrained(merged)
    teacher.tok.save_pretrained(merged)
    copy_side_files(a.base, merged)
    emit(result={"ok": True, "finished": True, "adapter": adapter, "merged": merged, "kind": a.kind, "pairs": len(data), "steps": total, "scores": {"before": before, "after": after}})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        emit(result={"ok": False, "error": f"{type(e).__name__}: {e}"[:400]})
        raise
