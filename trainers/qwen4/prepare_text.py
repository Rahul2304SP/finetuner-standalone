"""TASK-271 (text recipe, CPU only): the uploaded documents become training rows.

Input  --inputs inputs.json: {"files": [{"path", "name", "kind": "documents"|"chat"}], "chunkChars": 3000}
Output --out train.jsonl: one JSON row per line, {"text": "<a chunk of a document>"} or {"messages": [...]} (a chat row whose last
message is the assistant's reply). Documents are read with what lib/factory/ingest.py already does (txt, md, html, pdf, docx); rtf is
stripped here. A document is cut into chunks at paragraph ends, never across two documents. Nothing leaves this PC.
The printed result is content-blind: counts only (never a file name or any text).
    python prepare_text.py --inputs inputs.json --out train.jsonl [--chunk-chars 3000]
    python prepare_text.py --selftest
"""
import argparse
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "factory"))


def emit(**kw):
    print(json.dumps(kw), flush=True)


def rtf_text(raw):
    raw = re.sub(r"\\par[d]?", "\n", raw)
    raw = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252", "replace"), raw)
    raw = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", raw)
    raw = re.sub(r"[{}]", "", raw)
    return raw


def text_of(path):
    """(text, flag) with flag None, or a short reason the text is missing"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".rtf":
        with open(path, "rb") as f:
            return rtf_text(f.read().decode("cp1252", "replace")), None
    from ingest import extract  # lib/factory/ingest.py: txt, md, html, pdf, docx
    text, _title, _kind, flag = extract(path)
    return text or "", flag


def chat_rows(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                m = json.loads(line).get("messages")
            except Exception:
                bad += 1
                continue
            if isinstance(m, list) and len(m) >= 2 and isinstance(m[-1], dict) and m[-1].get("role") == "assistant" and all(isinstance(x, dict) and isinstance(x.get("content"), str) for x in m):
                rows.append({"messages": [{"role": x.get("role", "user"), "content": x["content"]} for x in m]})
            else:
                bad += 1
    return rows, bad


def build(files, chunk_chars, out_path):
    from ingest import clean, passages
    n_docs = n_chunks = n_chat = n_bad = n_flag = chars = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for f in files:
            if f.get("kind") == "chat":
                rows, bad = chat_rows(f["path"])
                n_bad += bad
                for r in rows:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_chat += len(rows)
                continue
            try:
                text, flag = text_of(f["path"])
            except Exception:
                n_flag += 1
                continue
            text = clean(text)
            if flag or not text.strip():
                n_flag += 1
                continue
            n_docs += 1
            for chunk in passages(text, chunk_chars):
                if len(chunk.strip()) < 40:
                    continue
                out.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
                n_chunks += 1
                chars += len(chunk)
    return {"documents": n_docs, "chunks": n_chunks, "chat_rows": n_chat, "bad_chat_rows": n_bad, "unreadable": n_flag, "characters": chars}


def selftest():
    with tempfile.TemporaryDirectory() as d:
        p = lambda n, t: (open(os.path.join(d, n), "w", encoding="utf-8").write(t), os.path.join(d, n))[1]
        long_text = "\n\n".join(f"Paragraph {i}. " + "The quick brown fox jumps over the lazy dog. " * 8 for i in range(12))
        files = [
            {"path": p("a.txt", long_text), "kind": "documents"},
            {"path": p("b.md", "# Title\n\nSome notes that are long enough to keep as a chunk of text for the test."), "kind": "documents"},
            {"path": p("c.html", "<html><head><title>x</title></head><body><p>HTML paragraph that is long enough to be kept as a chunk.</p></body></html>"), "kind": "documents"},
            {"path": p("d.rtf", r"{\rtf1\ansi Hello from rtf that is long enough to be kept as a chunk of text.\par}"), "kind": "documents"},
            {"path": p("e.jsonl", json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}) + "\nnot json\n" + json.dumps({"messages": [{"role": "user", "content": "x"}]}) + "\n"), "kind": "chat"},
        ]
        out = os.path.join(d, "train.jsonl")
        r = build(files, 600, out)
        rows = [json.loads(l) for l in open(out, encoding="utf-8")]
        assert r["documents"] == 4 and r["chat_rows"] == 1 and r["bad_chat_rows"] == 2, r
        assert sum(1 for x in rows if "text" in x) == r["chunks"] and r["chunks"] >= 5, r
        assert sum(1 for x in rows if "messages" in x) == 1
        assert all(len(x["text"]) <= 1000 for x in rows if "text" in x)
        assert any("Hello from rtf" in x.get("text", "") for x in rows)
    emit(result={"ok": True, "selftest": "prepare_text"})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs")
    ap.add_argument("--out")
    ap.add_argument("--chunk-chars", type=int, default=3000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    spec = json.load(open(a.inputs, encoding="utf-8"))
    emit(stage="reading", progress=5)
    r = build(spec["files"], a.chunk_chars or spec.get("chunkChars", 3000), a.out)
    emit(stage="read", progress=100, **r)
    if r["chunks"] + r["chat_rows"] == 0:
        emit(result={"ok": False, "error": "no training text could be read from these files", **r})
        return 1
    emit(result={"ok": True, **r})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        emit(result={"ok": False, "error": type(e).__name__})
        raise
