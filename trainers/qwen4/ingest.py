"""TASK-054 stage 1, ingest: a client's files become clean text passages, split by document into train / dev / test.

Reads txt, md, html, csv, tsv, json, eml, pdf, docx, xlsx. A PDF with (almost) no text layer is a scan: it is flagged as
needing OCR, not guessed at. Exact duplicates are kept once. Each document is cut into passages of about --chunk-chars
characters at paragraph boundaries, and the whole document goes to one split (never some passages in train and some in test,
which would let a test question be answered from memory of the same page).

Confidential output (inside the client's work folder only): docs.jsonl, chunks.jsonl, failed.jsonl.
The printed result is content-blind: counts, sizes, languages and reasons only; no file names, titles or text.
    python ingest.py <corpus-dir> <work-dir> [--chunk-chars 1600] [--seed 13]
"""
import argparse
import csv
import email
import email.policy
import hashlib
import io
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from html.parser import HTMLParser


def emit(**kw):
    print(json.dumps(kw), flush=True)


# ---------------------------------------------------------------- text from each kind of file
class _Html(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol", "section", "article", "blockquote", "pre", "dt", "dd"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "head"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "head"):
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_text(raw):
    p = _Html()
    p.feed(raw)
    return "".join(p.out)


def html_title(raw):
    m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S) or re.search(r"<h1[^>]*>(.*?)</h1>", raw, re.I | re.S)
    return re.sub(r"<[^>]+>", "", m.group(1)).strip() if m else ""


def read_text_file(path):
    data = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            if enc == "utf-16" and not data[:2] in (b"\xff\xfe", b"\xfe\xff"):
                continue
            return text
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


def extract(path):
    """(text, title, kind, flag). flag: None, or a reason the text is missing ('needs_ocr', 'encrypted', 'empty')."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md", ".rst", ".log"):
        return read_text_file(path), "", "text", None
    if ext in (".html", ".htm", ".xhtml"):
        raw = read_text_file(path)
        return html_text(raw), html_title(raw), "html", None
    if ext in (".csv", ".tsv"):
        raw = read_text_file(path)
        rows = list(csv.reader(io.StringIO(raw), delimiter="\t" if ext == ".tsv" else ","))
        return "\n".join(" | ".join(c.strip() for c in r if c.strip()) for r in rows), "", "table", None
    if ext == ".json":
        strings = []

        def walk(v):
            if isinstance(v, str) and v.strip():
                strings.append(v.strip())
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
            elif isinstance(v, list):
                for x in v:
                    walk(x)
        walk(json.loads(read_text_file(path)))
        return "\n".join(strings), "", "json", None
    if ext == ".eml":
        with open(path, "rb") as f:
            msg = email.message_from_binary_file(f, policy=email.policy.default)
        head = "\n".join(f"{h}: {msg[h]}" for h in ("Subject", "From", "To", "Date") if msg[h])
        body = msg.get_body(preferencelist=("plain", "html"))
        text = body.get_content() if body else ""
        if body is not None and body.get_content_type() == "text/html":
            text = html_text(text)
        return f"{head}\n\n{text}", str(msg["Subject"] or ""), "email", None
    if ext == ".pdf":
        from pypdf import PdfReader
        r = PdfReader(path)
        if r.is_encrypted:
            try:
                r.decrypt("")
            except Exception:
                return "", "", "pdf", "encrypted"
        pages = [(p.extract_text() or "") for p in r.pages]
        chars = sum(len(p.strip()) for p in pages)
        if not pages or chars / max(1, len(pages)) < 40:
            return "", "", "pdf", "needs_ocr"
        title = (r.metadata.title if r.metadata and r.metadata.title else "") or ""
        return "\n\n".join(pages), str(title), "pdf", None
    if ext == ".docx":
        import docx
        d = docx.Document(path)
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells if c.text.strip()))
        title = d.core_properties.title or ""
        return "\n".join(parts), str(title), "docx", None
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        parts = []
        for ws in wb.worksheets:
            parts.append(f"Sheet: {ws.title}")
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i >= 5000:
                    break
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if cells:
                    parts.append(" | ".join(cells))
        wb.close()
        return "\n".join(parts), "", "spreadsheet", None
    return None, "", ext or "(none)", "unsupported"


# ---------------------------------------------------------------- cleaning, language, passages
def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


STOP = {
    "en": {"the", "and", "of", "to", "is", "in", "for", "that", "with", "are", "this", "be", "or", "as", "by"},
    "cy": {"y", "yr", "ac", "a", "i", "o", "yn", "ar", "eich", "mae", "neu", "bod", "chi", "os", "ydych"},
    "fr": {"le", "la", "les", "et", "des", "est", "une", "pour", "que", "dans"},
    "de": {"der", "die", "und", "das", "ist", "nicht", "mit", "den", "ein", "zu"},
}


def language(text):
    words = re.findall(r"[a-zA-ZÀ-ſ]+", text[:20000].lower())
    if len(words) < 20:
        return "unknown"
    hits = {lang: sum(1 for w in words if w in s) for lang, s in STOP.items()}
    lang, n = max(hits.items(), key=lambda kv: kv[1])
    return lang if n / len(words) > 0.05 else "other"


def passages(text, target, hard=None):
    hard = hard or int(target * 1.5)
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9][^\n]{0,80}\n)", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        while len(p) > hard:  # a very long paragraph is cut at a sentence end near the target
            cut = max(p.rfind(". ", 0, target), p.rfind("\n", 0, target))
            cut = cut + 1 if cut > target // 3 else target
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if cur and len(cur) + len(p) + 2 > target:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        if out and len(cur) < target // 4 and len(out[-1]) + len(cur) < hard:
            out[-1] = f"{out[-1]}\n\n{cur}"
        else:
            out.append(cur)
    return [c for c in out if len(c) >= 40]


def split_of(key, seed):
    h = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "dev" if h < 90 else "test"


def pct(values, q):
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("work")
    ap.add_argument("--chunk-chars", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    files = []
    for base, dirs, names in os.walk(a.corpus):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for n in names:
            if n.startswith(".") or n.startswith("~$") or n.upper() in ("NOTICE.TXT", "THUMBS.DB", "DESKTOP.INI"):
                continue
            files.append(os.path.join(base, n))
    files.sort()
    emit(stage="found", files=len(files), progress=2)
    by_type, failed, langs = Counter(), Counter(), Counter()
    seen_sha, dup = set(), 0
    docs, chunk_lens = [], []
    split_docs, split_chunks = Counter(), Counter()
    with open(os.path.join(a.work, "docs.jsonl"), "w", encoding="utf-8") as fd, \
            open(os.path.join(a.work, "chunks.jsonl"), "w", encoding="utf-8") as fc, \
            open(os.path.join(a.work, "failed.jsonl"), "w", encoding="utf-8") as ff:
        for i, path in enumerate(files):
            rel = os.path.relpath(path, a.corpus)
            ext = os.path.splitext(path)[1].lower() or "(none)"
            by_type[ext] += 1
            try:
                text, title, kind, flag = extract(path)
            except Exception as e:  # the reason's class only, never the message (it can quote the file)
                text, title, kind, flag = None, "", ext, f"error:{type(e).__name__}"
            if flag or text is None or not clean(text or ""):
                reason = flag or "empty"
                failed[reason] += 1
                ff.write(json.dumps({"rel": rel, "reason": reason}) + "\n")
                continue
            text = clean(text)
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if sha in seen_sha:
                dup += 1
                continue
            seen_sha.add(sha)
            doc_id = f"d{len(docs) + 1:05d}"
            split = split_of(sha, a.seed)
            lang = language(text)
            langs[lang] += 1
            title = clean(title or text.split("\n", 1)[0])
            parts = passages(text, a.chunk_chars)
            docs.append(doc_id)
            split_docs[split] += 1
            fd.write(json.dumps({"doc_id": doc_id, "rel": rel, "kind": kind, "chars": len(text), "lang": lang, "split": split, "sha": sha, "title": title}, ensure_ascii=False) + "\n")
            for n, c in enumerate(parts):
                fc.write(json.dumps({"chunk_id": f"{doc_id}-c{n + 1:03d}", "doc_id": doc_id, "split": split, "title": title, "text": c}, ensure_ascii=False) + "\n")
                chunk_lens.append(len(c))
                split_chunks[split] += 1
            if (i + 1) % 20 == 0:
                emit(stage="reading", done=i + 1, of=len(files), progress=round(2 + 96 * (i + 1) / max(1, len(files))))
    total_chars = sum(chunk_lens)
    emit(result=dict(ok=True, files=len(files), by_type=dict(by_type), documents=len(docs), duplicates=dup, failed=dict(failed),
                     languages=dict(langs), passages=len(chunk_lens), characters=total_chars, approx_tokens=round(total_chars / 4),
                     passage_chars={"p10": pct(chunk_lens, 0.1), "p50": pct(chunk_lens, 0.5), "p90": pct(chunk_lens, 0.9)},
                     split_documents=dict(split_docs), split_passages=dict(split_chunks)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        emit(result=dict(ok=False, error=f"{type(e).__name__}"))
        sys.exit(1)
