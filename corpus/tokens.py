"""tokens.py: the tokenizer library's two jobs that need Python.

  python -I tokens.py encode --folder DIR [--folder DIR ...]   text on stdin -> how each tokenizer cuts it up
  python -I tokens.py extract --gguf FILE --out DIR            the tokenizer stored inside a GGUF file, saved as files

The last line printed is one JSON object. No code from a tokenizer folder is ever run.
"""
import argparse
import json
import os
import sys


def load(folder):
    path = os.path.join(folder, "tokenizer.json")
    if os.path.exists(path):
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(path)
        tk.no_truncation()
        tk.no_padding()
        return tk.encode, None
    from transformers import AutoTokenizer
    return None, AutoTokenizer.from_pretrained(folder, trust_remote_code=False)


def encode(folders, text):
    out = []
    for folder in folders:
        try:
            fast, hf = load(folder)
            if fast:
                e = fast(text, add_special_tokens=False)
                ids, spans = e.ids, e.offsets
            elif getattr(hf, "is_fast", False):
                e = hf(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
                ids, spans = e["input_ids"], e["offset_mapping"]
            else:
                ids, spans = hf(text, add_special_tokens=False, verbose=False)["input_ids"], None
            pieces = []
            if spans is not None:  # cut the original text where the tokenizer did (a character split over tokens is shown once)
                done = 0
                for (a, b) in spans[:1500]:
                    pieces.append(text[max(a, done):max(b, done)])
                    done = max(done, b)
            else:
                pieces = [hf.decode([i]) for i in ids[:1500]]
            out.append({"folder": folder, "count": len(ids), "ids": ids[:1500], "pieces": pieces})
        except Exception as e:  # noqa: BLE001
            out.append({"folder": folder, "error": "%s: %s" % (type(e).__name__, str(e)[:200])})
    return {"ok": True, "results": out}


def extract(gguf, out):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(os.path.dirname(os.path.abspath(gguf)), gguf_file=os.path.basename(gguf))
    os.makedirs(out, exist_ok=True)
    tk.save_pretrained(out)
    return {"ok": True, "vocab": len(tk)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("encode", "extract"))
    ap.add_argument("--folder", action="append", default=[])
    ap.add_argument("--gguf")
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        if a.command == "encode":
            result = encode(a.folder, sys.stdin.buffer.read().decode("utf-8", "replace"))
        else:
            result = extract(a.gguf, a.out)
    except Exception as e:  # noqa: BLE001
        result = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
    sys.stdout.write(json.dumps(result, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
