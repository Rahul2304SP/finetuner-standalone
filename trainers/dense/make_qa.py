"""Writes candidate question and answer pairs from passages of the corpus, with a chat model on this computer.

    python make_qa.py --writer DIR --passages passages.jsonl --out pairs.jsonl [--per 3] [--bits 16|4|0]
    python make_qa.py --server http://127.0.0.1:1234/v1 --model NAME --passages passages.jsonl --out pairs.jsonl

The first loads a model folder itself; the second asks a model server that is already running on this computer.

passages.jsonl holds {"id", "text", "licensed"} a line. Nothing made here is trained on until the owner has read it and
approved it on the page. No web call is made. Prints one JSON object per line.
"""
import argparse
import json
import os
import re
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ASK = ("Below is a passage from a document. Write %d questions that a person working in this field might ask, each answered "
       "fully and only by what the passage says. The reader of your question will not see the passage, so never write "
       "'the passage', 'the text' or 'the document', and name what you are asking about. Answer in the language of the passage. "
       "Reply with a JSON list only, like [{\"question\": \"...\", \"answer\": \"...\"}]. If the passage holds nothing worth "
       "asking about (a contents page, a list of names, broken text), reply with [].\n\nPassage:\n%s")


def emit(**kw):
    print(json.dumps(kw), flush=True)


def pairs_in(reply, per):
    """the pairs in a model's reply; an empty list when it did not write a readable one"""
    reply = re.sub(r"(?s)<think>.*?</think>", "", reply)
    out = []
    start = reply.find("[")
    if start >= 0:
        try:
            got, _ = json.JSONDecoder().raw_decode(reply[start:])
        except ValueError:
            got = []
        for p in got if isinstance(got, list) else []:
            if isinstance(p, dict) and isinstance(p.get("question"), str) and isinstance(p.get("answer"), str):
                q, a = p["question"].strip(), p["answer"].strip()
                if len(q) > 8 and a and not re.search(r"\b(the|this) (passage|text|excerpt)\b", q, re.I):
                    out.append((q, a))
    return out[:per]


def local(url):
    """only a server on this computer is ever asked: the passages are the owner's documents"""
    return urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")


def server_writer(url, model):
    if not local(url):
        raise RuntimeError("only a model server on this computer is asked")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy

    def write(prompt):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3, "max_tokens": 1800,
                "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with opener.open(req, timeout=900) as r:
            return json.load(r)["choices"][0]["message"].get("content") or ""

    return write


def folder_writer(folder, bits, device):
    import torch
    from llm_common import load_text_model
    from train_llm import chat_text, load_tokenizer

    tok = load_tokenizer(folder)
    if not getattr(tok, "chat_template", None):
        raise RuntimeError("this model has no chat template, so it cannot be asked anything: choose a chat model")
    on_card = device.startswith("cuda") and torch.cuda.is_available()
    if not bits:  # 16-bit if the weights leave room to work, 4-bit otherwise
        size = sum(os.path.getsize(os.path.join(folder, n)) for n in os.listdir(folder) if n.endswith(".safetensors")) if os.path.isdir(folder) else 0
        bits = 4 if on_card and size > torch.cuda.mem_get_info()[0] - 4e9 else 16
    emit(stage="loading the writer", progress=1)
    model, _ = load_text_model(folder, bits=bits, device_map={"": 0 if on_card else "cpu"}, dtype=None if on_card else torch.float32)
    model.eval()

    def write(prompt):
        ids = tok(chat_text(tok, [{"role": "user", "content": prompt}], True), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            got = model.generate(**ids, max_new_tokens=900, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(got[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    return write


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--writer", default="")
    ap.add_argument("--server", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--passages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--distil", action="store_true")
    ap.add_argument("--per", type=int, default=3)
    ap.add_argument("--bits", type=int, default=0, choices=[0, 4, 16])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if bool(a.writer) == bool(a.server):
        ap.error("give one of --writer (a model folder) or --server (a model server)")

    with open(a.passages, encoding="utf-8") as f:
        passages = [json.loads(line) for line in f if line.strip()]
    write = server_writer(a.server, a.model) if a.server else folder_writer(a.writer, a.bits, a.device)
    made = unreadable = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for i, p in enumerate(passages):
            if os.path.exists(a.out + ".STOP"):
                break
            if a.distil:
                answer = write(p["question"]).strip()
                got = [(p["question"], answer)] if answer else []
            else:
                got = pairs_in(write(ASK % (a.per, p["text"])), a.per)
            unreadable += not got
            for q, ans in got:
                out.write(json.dumps({"question": q, "answer": ans, "source": p.get("id"), "licensed": bool(p.get("licensed")), "passage": p.get("text")}, ensure_ascii=False) + "\n")
                made += 1
            out.flush()
            emit(stage="writing questions", step=i + 1, of=len(passages), progress=round(5 + 95 * (i + 1) / len(passages)))
    emit(result={"ok": True, "pairs": made, "passages": len(passages), "nothing_from": unreadable})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # the kind of error only: a message can quote a document
        emit(result={"ok": False, "error": type(e).__name__ if not isinstance(e, RuntimeError) else str(e)[:300]})
        raise
