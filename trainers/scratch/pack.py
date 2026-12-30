"""Tokenise a dataset into flat uint16 files: every document as bos + tokens + eos.

    python -I pack.py --data <dataset dir> --tok <tok dir> --out <packed dir> [--workers N]

Writes train-000.bin ..., held.bin and meta.json. One .bin per dataset file; a finished one is kept on a
second run (resume file by file). Exit 2 if the vocabulary does not fit in 16 bits.
"""
import argparse
import glob
import gzip
import json
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

BATCH_CHARS = 2_000_000
TK = None


def start_worker(folder):
    global TK
    TK = common.Tok(folder)


def encode(texts):
    import numpy as np

    out = []
    for ids in TK.encode(texts):
        out.append(TK.bos)
        out.extend(ids)
        out.append(TK.eos)
    return np.asarray(out, dtype=common.dtype_for(TK.size)).tobytes(), len(texts)


def batches(path, expected):
    """The texts of one dataset file, grouped by size; `expected` holds the running document count."""
    group, size = [], 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            group.append(text)
            size += len(text)
            expected[0] += 1
            if size >= BATCH_CHARS or len(group) >= 64:
                yield group
                group, size = [], 0
    if group:
        yield group


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=common.default_workers())
    a = ap.parse_args()
    tk = common.Tok(a.tok)
    vocab, width = tk.size, 2 if common.dtype_for(tk.size) == "uint16" else 4
    tok_sha = common.sha256_file(common.tok_file(a.tok))
    manifest_path = os.path.join(a.data, "manifest.json")
    manifest = common.read_json(manifest_path)
    train = sorted(glob.glob(glob.escape(a.data) + "/train-[0-9]*.jsonl.gz"))
    plan = [(p, "train-%03d.bin" % i, "train") for i, p in enumerate(train)]
    plan.append((os.path.join(a.data, "held.jsonl.gz"), "held.bin", "held"))
    os.makedirs(a.out, exist_ok=True)

    files, reused, pool = [], 0, None
    try:
        for source, name, split in plan:
            target = os.path.join(a.out, name)
            side = target + ".json"
            want = {"input_sha256": manifest["files"][os.path.basename(source)], "tokenizer_sha256": tok_sha}
            if os.path.exists(target) and os.path.exists(side):
                old = common.read_json(side)
                if all(old.get(k) == v for k, v in want.items()) and os.path.getsize(target) == old["tokens"] * width:
                    files.append({"name": name, "split": split, "tokens": old["tokens"], "docs": old["docs"]})
                    reused += 1
                    continue
            if common.sha256_file(source) != want["input_sha256"]:
                raise common.Fail("%s does not match the dataset manifest" % os.path.basename(source))
            common.note("packing %s" % name)
            if pool is None and a.workers > 1:
                pool = multiprocessing.Pool(a.workers, initializer=start_worker, initargs=(a.tok,))
            if pool is None:
                start_worker(a.tok)
            expected, tokens, docs = [0], 0, 0
            work = batches(source, expected)
            results = pool.imap(encode, work, chunksize=1) if pool else map(encode, work)
            with open(target + ".tmp", "wb") as out:
                for data, count in results:
                    out.write(data)
                    tokens += len(data) // width
                    docs += count
            if docs != expected[0]:
                raise common.Fail("%s: %d of %d documents were packed" % (name, docs, expected[0]))
            common.replace(target + ".tmp", target)
            common.write_json(side, {**want, "tokens": tokens, "docs": docs})
            files.append({"name": name, "split": split, "tokens": tokens, "docs": docs})
    finally:
        if pool:
            pool.close()
            pool.join()

    totals = {s: sum(f["tokens"] for f in files if f["split"] == s) for s in ("train", "held")}
    meta = {"vocab_size": vocab, "dtype": common.dtype_for(vocab), "bos": tk.bos, "eos": tk.eos, "tokenizer_sha256": tok_sha,
            "manifest_sha256": common.sha256_file(manifest_path), "train_tokens": totals["train"],
            "held_tokens": totals["held"], "files": files}
    common.write_json(os.path.join(a.out, "meta.json"), meta)
    return {"out": a.out, "vocab": vocab, "train_tokens": totals["train"], "held_tokens": totals["held"],
            "files": len(files), "reused": reused}


if __name__ == "__main__":
    common.run_main("pack", main)
