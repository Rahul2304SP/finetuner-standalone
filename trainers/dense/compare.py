"""Greedy held-out prompt evaluation. Load one model at a time and keep replies local."""
import argparse
import gc
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_llm import chat_text, load_tokenizer


def assess(answer, case):
    norm = lambda s: " ".join(re.findall(r"\w+", s.casefold()))
    body = " " + norm(answer) + " "
    def has(term):
        return " " + norm(term) + " " in body
    missing = [s for s in case["required"] if not has(s)]
    errors = [s for s in case["forbidden"] if has(s)]
    return dict(answer=answer, missing=missing, errors=errors, passed=not (missing or errors) if case["required"] or case["forbidden"] else None)


def responses(spec, cases, label):
    import torch
    from llm_common import load_text_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(spec["base"])
    model, _ = load_text_model(spec["base"], bits=spec["bits"] if device == "cuda" else 16,
                               device_map={"": 0 if device == "cuda" else "cpu"}, dtype=None if device == "cuda" else torch.float32)
    if spec.get("adapter"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, spec["adapter"])
    model.eval()
    result = []
    for i, case in enumerate(cases):
        history = []
        for message in case["prompt"].split("\n"):
            if not message.strip():
                continue
            history.append({"role": "user", "content": message})
            text = chat_text(tok, history, True) if tok.chat_template else "\n".join(m["content"] for m in history)
            x = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
            available = getattr(model.config, "max_position_embeddings", 2048) - x.input_ids.shape[-1]
            if available < 1:
                raise ValueError("Conversation exceeds the model context. Shorten the prompt.")
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=min(128, available), do_sample=False, pad_token_id=tok.eos_token_id)
            answer = tok.decode(y[0, x.input_ids.shape[-1]:], skip_special_tokens=True)
            history.append({"role": "assistant", "content": answer})
        result.append(dict(**assess(answer, case), history=history))
        print(json.dumps(dict(stage=label, step=i+1, of=len(cases))), flush=True)
    return result


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    args = ap.parse_args()
    with open(args.file, encoding="utf8") as f:
        plan = json.load(f)
    rows = plan["cases"]
    for label in ("before", "after"):
        results = responses(plan[label], rows, label)
        for row, result in zip(rows, results):
            row[label] = result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    totals = {label: sum(r[label]["passed"] is True for r in rows) for label in ("before", "after")}
    totals["scored"] = sum(r["after"]["passed"] is not None for r in rows)
    totals["regressions"] = sum(r["before"]["passed"] and not r["after"]["passed"] for r in rows if r["before"]["passed"] is not None)
    with open(os.path.join(os.path.dirname(args.file), "report.json"), "w", encoding="utf8") as f:
        json.dump(dict(rows=rows, totals=totals), f, ensure_ascii=False, indent=2)
    print(json.dumps({"result": {"ok": True, **totals}}))


if __name__ == "__main__":
    main()
