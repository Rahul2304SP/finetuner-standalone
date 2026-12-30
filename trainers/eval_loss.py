"""eval_loss.py: the score used by "Use this one": the average loss per token on texts the model never trains on.

Lower is better. Both trainers score the same files before they start (the model you train from) and after they finish
(the new model), with the same texts and the same window, so the two numbers can be compared.
"""
import json
import os


def parse(specs):
    """["held=path", "ordinary=path"] -> [("held", path), ...]; a file that is not there is left out and said"""
    out, missing = [], []
    for spec in specs or []:
        name, _, path = spec.partition("=")
        (out if path and os.path.exists(path) else missing).append((name, path))
    return out, missing


def load_rows(path, limit):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    break
    return rows


def score(model, data, pad_id, device, batch=4):
    """data: [(input_ids, labels)] as the trainers render them. -> {"loss", "tokens", "examples"}"""
    import torch
    import torch.nn.functional as F
    was = model.training
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(data), batch):
            part = data[i:i + batch]
            n = max(len(ids) for ids, _ in part)
            ids = torch.full((len(part), n), pad_id, dtype=torch.long)
            lab = torch.full((len(part), n), -100, dtype=torch.long)
            att = torch.zeros((len(part), n), dtype=torch.long)
            for r, (x, y) in enumerate(part):
                ids[r, :len(x)], lab[r, :len(y)], att[r, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device), use_cache=False).logits
            target = lab[:, 1:].to(logits.device)
            keep = target != -100
            if int(keep.sum()):
                total += F.cross_entropy(logits[:, :-1][keep].float(), target[keep], reduction="sum").item()
                count += int(keep.sum())
    if was:
        model.train()
    return {"loss": total / count if count else None, "tokens": count, "examples": len(data)}


def run(when, a, model, tok, render_all, new_stats, emit, device):
    """score every --eval file and keep the result in <out>/eval-<when>.json"""
    files, missing = parse(a.eval)
    for name, path in missing:
        emit(stage="note", message=f"no score for '{name}': the file {path} is not there")
    result = {}
    max_len = min(a.max_len, a.eval_max_len)
    for name, path in files:
        data = render_all(tok, load_rows(path, a.eval_examples), max_len, new_stats())[:a.eval_examples * 2]
        if not data:
            continue
        result[name] = score(model, data, tok.pad_token_id, device, a.eval_batch)
        emit(stage="eval", when=when, name=name, loss=None if result[name]["loss"] is None else round(result[name]["loss"], 4), tokens=result[name]["tokens"])
    if result:
        with open(os.path.join(a.out, f"eval-{when}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f)
    return result


def add_args(ap):
    ap.add_argument("--init-adapter", default="", help="start from this LoRA adapter folder (the model in use) instead of from the bare base model")
    ap.add_argument("--eval", action="append", default=[], help="name=file.jsonl, scored before and after; may be given more than once")
    ap.add_argument("--eval-examples", type=int, default=32)
    ap.add_argument("--eval-max-len", type=int, default=1024)
    ap.add_argument("--eval-batch", type=int, default=4)
