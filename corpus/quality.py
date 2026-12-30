"""Local quality audit. Stream document bodies, keep the similarity index on disk."""
import collections
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catalogue as cat


def profile(text):
    lines = [s.strip().casefold() for s in text.splitlines() if s.strip()]
    words = re.findall(r"\w+", text.casefold())
    bad = len(cat.BAD_CHARS.findall(text)) / max(1, len(text))
    isolated = sum(len(w) == 1 and w.isalpha() and w.isascii() for w in words) / max(1, len(words))
    repeat = 1 - len(set(lines)) / max(1, len(lines))
    if len(words) >= 30:
        grams = set(zip(words, words[1:], words[2:], words[3:]))
        repeat = max(repeat, 1 - len(grams) / (len(words) - 3))
    flags = []
    if bad > .002 or (len(words) > 30 and isolated > .5):
        flags.append("possible OCR damage")
    if repeat > .35:
        flags.append("repetition")
    score = max(0, round(100 - min(65, bad * 5000) - 50 * max(0, isolated - .25) - 75 * repeat))
    return score, flags, words


def embedding(folder):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(folder, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()

    @torch.inference_mode()
    def encode(text):
        x = tok(text[:16000], return_tensors="pt", truncation=True, max_length=256)
        vec = model(**x).last_hidden_state[0].float().mean(0)
        return torch.nn.functional.normalize(vec, dim=0).numpy()
    return encode


class Similarity:
    """Approximate nearest neighbours via random hyperplanes, verified with cosine."""
    def __init__(self, db, folder):
        import numpy as np
        self.np = np
        self.encode = embedding(folder) if folder else None
        self.planes = None
        self.db = db
        db.executescript("CREATE TABLE vectors(k TEXT PRIMARY KEY,v BLOB);"
                         "CREATE TABLE buckets(b INTEGER,k TEXT); CREATE INDEX bucket ON buckets(b);")

    def find(self, key, text, words):
        np = self.np
        if self.encode:
            vec = self.encode(text)
        else:
            vec = np.zeros(2048, dtype=np.float32)
            for a, b in zip(words[:4096], words[1:4097]):
                n = int(cat.h(a + ' ' + b, 4), 16)
                vec[n % len(vec)] += 1 if n >> 31 else -1
            vec /= max(1, np.linalg.norm(vec))
        if self.planes is None:
            self.planes = np.random.default_rng(13).standard_normal((128, len(vec)), dtype=np.float32)
        buckets = [i * 256 + int(v) for i, v in enumerate(np.packbits(np.einsum('ij,j->i', self.planes, vec) > 0))]
        best, match = 0, None
        for k, raw in self.db.execute("SELECT k,v FROM vectors WHERE k IN (SELECT k FROM buckets WHERE b IN ("
                                      + ",".join("?" * len(buckets)) + ") GROUP BY k ORDER BY count(*) DESC,k LIMIT 32)", buckets):
            similarity = float(vec @ np.frombuffer(raw, dtype=np.float32))
            if similarity > best:
                best, match = similarity, k
        if best >= (.94 if self.encode else .90):
            return match, round(best, 4)
        self.db.execute("INSERT INTO vectors VALUES (?,?)", (key, vec.tobytes()))
        self.db.executemany("INSERT INTO buckets VALUES (?,?)", ((b, key) for b in buckets))
        return None, None


def audit(c, a):
    db, _ = cat.connect(c, a)
    if not db:
        raise SystemExit("Scan the corpus first.")
    frm, key, held, args = cat.usable_sql(c, cat.version_choice(c, a, db))
    subject = "coalesce(nullif(p.field,''), p.src)" if c["kind"] == "papers" else "p.src"
    db.execute("CREATE TEMP TABLE audit AS SELECT %s k,%s subject,%s held FROM %s" % (key, subject, held, frm), args)
    db.execute("CREATE UNIQUE INDEX ak ON audit(k)")
    count = db.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
    if not count:
        raise SystemExit("No usable documents to measure.")
    path = Path(a.data)
    tmp = path / ("quality-%d.tmp" % os.getpid())
    out = sqlite3.connect(tmp)
    out.execute("CREATE TABLE quality(k TEXT PRIMARY KEY, subject TEXT, score INTEGER, tokens INTEGER, flags TEXT, duplicate TEXT, similarity REAL)")
    index = Similarity(out, a.encoder)
    tokenize = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tokenize = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True, trust_remote_code=False)
    scores, sizes, flags, subjects = (collections.Counter() for _ in range(4))
    samples, total, n = [], 0, 0
    # Index held data first so filtering always favours a held example over a training copy.
    for split in (1, 0):
        def keys():
            for record in db.execute("SELECT k FROM audit WHERE held=?", (split,)):
                yield record[0]
        for k, row in cat.read_docs(c, db, keys()):
            text = row.get("text") or "\n".join(str(m["content"]) for m in row.get("messages", []))
            score, issues, words = profile(text)
            dup, sim = index.find(k, text, words)
            if dup:
                issues.append("similar text")
            topic = db.execute("SELECT subject FROM audit WHERE k=?", (k,)).fetchone()[0] or "Other"
            tokens = len(tokenize.encode(text, add_special_tokens=False)) if tokenize else (len(text) + 3) // 4
            total += tokens
            subjects[topic] += tokens
            scores["80–100" if score >= 80 else "50–79" if score >= 50 else "0–49"] += 1
            sizes["<512" if tokens < 512 else "512?2047" if tokens < 2048 else "2048?8191" if tokens < 8192 else "8192+"] += 1
            flags.update(issues)
            if issues and len(samples) < 50:
                samples.append(dict(key=k, score=score, flags=issues, duplicate=dup, similarity=sim))
            out.execute("INSERT INTO quality VALUES(?,?,?,?,?,?,?)", (k, topic, score, tokens, ", ".join(issues), dup, sim))
            n += 1
            if n % 100 == 0:
                cat.say(stage="quality", step=n, of=count)
    out.executescript("DROP TABLE buckets; DROP TABLE vectors;")
    out.execute("VACUUM")
    out.close()
    os.replace(tmp, path / "quality.db")
    report = dict(documents=n, tokens=total, exact=bool(tokenize), semantic=bool(a.encoder), scores=scores,
                  sizes=sizes, flags=flags, subjects=dict(subjects.most_common(20)), samples=samples)
    tmp.write_text(json.dumps(report), encoding="utf8")
    os.replace(tmp, path / "quality.json")
    return dict(ok=True, documents=n, tokens=total)
