"""prepare.py: makes the paper corpus ready to train on WITHOUT a second copy of the text (28-Dec-2026).

It never changes or deletes a downloaded file. It writes, under science\\prepared:
  index\\...      one small line per paper (no text): id, date, field, licence, size, quality, language, a content fingerprint
  catalogue.db   one table of every paper with the decision: keep or not (and why), duplicate of what, train or held-back
  report.json    the counts
Cleaning happens when text is READ (`cut`), by the rules in this file, so there is one copy of every paper on disk.

  python -I prepare.py index            read every source file that has no index yet (safe to stop and start; STOP file: prepared\\STOP)
  python -I prepare.py merge            decide: quality, one copy per paper, held-back portion; writes catalogue.db and report.json
  python -I prepare.py report           print report.json
  python -I prepare.py find "words of a title"
  python -I prepare.py cut --out DIR --source arxivpdf --since 2026-04 --max-papers 1000 ...   write cleaned text to train on

Duplicates: the same paper from two sources rarely has the same opening (one starts at the title, one at the introduction, one at a
details block), so a prefix hash misses them. The fingerprint is the 8 smallest hashes of the 5-word runs in the first 40,000
characters; two papers that share 5 of the 8 (or 3 and the title) are the same paper. A hash seen in more than 30 papers is
boilerplate and is ignored; a text made mostly of such hashes is a publisher's standard page and is set aside.
The best copy is kept: publisher XML, then LaTeX, then a cleaned PDF set, then our own PDF text, then an abstract.
Held-back: 1 paper in 100, picked by a hash of its id, so the choice never changes when the corpus grows.
"""
import argparse
import glob
import gzip
import heapq
import io
import json
import os
import random
import re
import sqlite3
import sys
import time
import zlib
from hashlib import blake2b

PREP_VERSION = 1
ROOT = os.environ.get("PAPER_ROOT", r"data/papers")
# name, pattern under ROOT, rank (lower = better copy), kind
SOURCES = [
    ("pmc", "live/pmc/text/*/*.jsonl.gz", 0, "full"),
    ("pubmed", "ready-made/pubmed_filtered/*.json.gz", 1, "full"),
    ("arxivtex", "ready-made/arxiv_papers_filtered/*.json.gz", 2, "full"),
    ("doab", "ready-made/doab_filtered/*.json.gz", 2, "book"),
    ("pes2o", "ready-made/peS2o/data/v3/*.zst", 3, "full"),
    ("arxivpdf", "live/arxiv/text/*/*.jsonl.gz", 4, "full"),
    ("arxivabs", "ready-made/arxiv_abstracts_filtered/*.json.gz", 6, "abstract"),
    ("arxivmeta", "live/arxiv/meta/*/*.jsonl.gz", 7, "abstract"),
    ("biorxiv", "live/biorxiv/abstracts/*/*.jsonl.gz", 7, "abstract"),
    ("medrxiv", "live/medrxiv/abstracts/*/*.jsonl.gz", 7, "abstract"),
]
RANK = {s[0]: s[2] for s in SOURCES}
MIN_FULL_CHARS = 2000
HELD_BACK_ONE_IN = 100
PREFIX = 45000        # characters looked at for quality, language and the fingerprint
SKETCH_CHARS = 40000
SKETCH_K = 8
ML_CATS = ("cs.LG", "stat.ML", "cs.AI", "cs.CL", "cs.CV", "cs.NE")   # the arXiv categories of papers about making and training models
SKETCH_SHARED = 3     # with the same title
SKETCH_STRICT = 5     # whatever the title
BOILERPLATE = 30


# ---------------------------------------------------------------------------------------------------------------- reading
def opener(path):
    if path.endswith(".zst"):
        try:
            import zstandard
            stream = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        except ImportError:  # (from the standalone Finetuner's copy) a PC without the zstandard package can read .zst through pyarrow
            import pyarrow
            stream = pyarrow.input_stream(path, compression="zstd")
        return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
    return gzip.open(path, "rt", encoding="utf-8", errors="replace")


def records(path):
    """(line number, record) for every readable line; a file still being written ends quietly at its last whole line"""
    try:
        with opener(path) as h:
            for n, line in enumerate(h):
                try:
                    yield n, json.loads(line)
                except ValueError:
                    continue
    except (EOFError, OSError, zlib.error):
        return


# ---------------------------------------------------------------------------------------------------------------- labels
def licence_class(raw):
    s = (raw or "").lower().replace("_", "-")
    if not s.strip() or s.strip() in ("none", "na", "null"):
        return "none"
    if "by-nc" in s or "noncommercial" in s or "non-commercial" in s or "ccbync" in s:
        return "nc"
    if "by-nd" in s or "noderiv" in s or "ccbynd" in s:
        return "nd"
    if "by-sa" in s or "sharealike" in s or "share-alike" in s or "share alike" in s or "ccbysa" in s:
        return "cc-by-sa"
    if "zero" in s or "cc0" in s or "public domain" in s or "publicdomain" in s:
        return "cc0"
    if "cc by" in s or "cc-by" in s or "ccby" in s or "licenses/by/" in s or "attribution" in s:
        return "cc-by"
    if "nonexclusive-distrib" in s:
        return "arxiv-default"
    if "text mining" in s or "tdm" in s:
        return "tdm-only"
    return "other"


OPEN = ("cc0", "cc-by", "cc-by-sa")   # reuse allowed, also in a model that is sold
ARXIV_FIELD = (("cs.", "Computer Science"), ("math-ph", "Physics"), ("math.", "Mathematics"), ("stat.", "Statistics"), ("q-bio", "Biology"), ("q-fin", "Finance"),
               ("econ.", "Economics"), ("eess.", "Engineering"), ("astro-ph", "Physics"), ("cond-mat", "Physics"), ("gr-qc", "Physics"), ("hep-", "Physics"),
               ("nucl-", "Physics"), ("quant-ph", "Physics"), ("nlin", "Physics"), ("physics", "Physics"))
OLD_ARXIV = {"alg-geom": "Mathematics", "dg-ga": "Mathematics", "funct-an": "Mathematics", "q-alg": "Mathematics", "cmp-lg": "Computer Science", "chao-dyn": "Physics",
             "solv-int": "Physics", "patt-sol": "Physics", "adap-org": "Physics", "comp-gas": "Physics", "chem-ph": "Physics", "mtrl-th": "Physics", "supr-con": "Physics",
             "atom-ph": "Physics", "acc-phys": "Physics", "plasm-ph": "Physics", "ao-sci": "Physics", "bayes-an": "Statistics"}


def field_of(src, cats):
    if src in ("pmc", "pubmed"):
        return "Biomedicine"
    if src == "biorxiv":
        return "Biology"
    if src == "medrxiv":
        return "Medicine"
    if src == "doab":
        return "Books"
    c = (cats or "").strip()
    if not c:
        return ""
    if src == "pes2o":
        return c.split("|")[0].strip().replace(" And ", " and ")   # 29-Dec-2026: peS2o writes one field name with two capitalisations
    first = c.split()[0]
    for pre, name in ARXIV_FIELD:
        if first.startswith(pre):
            return name
    return OLD_ARXIV.get(first.split("/")[0], "")


MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
R_CIT_DATE = re.compile(r"\b((?:19|20)\d{2})(?: (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*)?(?: (\d{1,2}))?")
R_ISO = re.compile(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?")


def iso_date(s):
    m = R_ISO.match(str(s or ""))
    if not m or not ("1500" <= m.group(1) <= "2100"):
        return ""
    return "-".join(x for x in m.groups() if x)


def citation_date(c):
    m = R_CIT_DATE.search(c or "")
    if not m:
        return ""
    out = m.group(1)
    if m.group(2):
        out += "-%02d" % MONTHS[m.group(2).lower()]
        if m.group(3):
            out += "-%02d" % int(m.group(3))
    return out


def normalise(src, r):
    """one shape for every source: id, version, date, categories, licence (as written), title, kind, text"""
    md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
    kind = next(s[3] for s in SOURCES if s[0] == src)
    rid, ver, date, cats, lic, title, text = str(r.get("id") or ""), 0, "", "", "", "", r.get("text") or ""
    if src == "pmc":
        cid, ver, date, lic, title = "pmc:" + rid, int(r.get("version") or 0), citation_date(r.get("citation")), r.get("licence") or "", r.get("title") or ""
    elif src == "pubmed":
        cid, date, lic, cats = "pmc:" + rid, iso_date(r.get("created")), md.get("license") or "", md.get("journal") or ""
    elif src == "arxivtex":
        cid, date, lic = "arxiv:" + rid, iso_date(r.get("created")), md.get("license") or ""
        m = re.match(r"\s*#\s+([^\n]{1,400}(?:\n[^\n#]{1,200})?)", text)
        title = " ".join(m.group(1).split()) if m else ""
    elif src == "doab":
        cid, lic, title, cats = "doab:" + rid, md.get("license") or "", md.get("title") or "", md.get("publisher") or ""
    elif src == "pes2o":
        cid, date, lic = "s2:" + rid, iso_date(r.get("created")) or str(md.get("year") or ""), md.get("oa_license") or ""
        cats = "|".join(dict.fromkeys(str(x) for x in (md.get("s2fieldsofstudy") or []) + (md.get("extfieldsofstudy") or []) if x))
        title = text.split("\n", 1)[0][:400]
        if str(r.get("source") or "").endswith("s2ag"):
            kind = "abstract"
    elif src == "arxivabs":
        cid, date, lic = "arxiv:" + rid, iso_date(r.get("created")), md.get("license") or ""
    elif src in ("arxivpdf", "arxivmeta"):
        cid, ver, date, cats, lic, title = "arxiv:" + rid, int(r.get("version") or 0), iso_date(r.get("created")), r.get("categories") or "", r.get("licence") or "", r.get("title") or ""
        if src == "arxivmeta":
            text = (title + "\n\n" + (r.get("abstract") or "")).strip()
    else:  # biorxiv, medrxiv
        cid, ver, date, cats, lic, title = "doi:" + rid, int(r.get("version") or 0), iso_date(r.get("created")), r.get("categories") or "", r.get("licence") or "", r.get("title") or ""
        text = (title + "\n\n" + (r.get("abstract") or "")).strip()
    flags = [k for k in ("is_retracted", "is_historical_ocr", "is_manuscript") if r.get(k)]
    return {"cid": cid, "v": ver, "d": date, "c": cats, "l": lic, "t": " ".join(str(title).split())[:200], "k": kind, "text": text, "f": flags}


# ---------------------------------------------------------------------------------------------------------------- cleaning
LIG = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st", "\u00ad": ""})
R_STAMP = re.compile(r"^arXiv:\S+\s+(?:\[[^\]]+\]\s+)?\d{1,2} \w{3} \d{4}\s*$")
R_PAGENO = re.compile(r"^\s*(?:\d{1,4}|[ivxlc]{1,7}|- ?\d{1,4} ?-|page \d{1,4}(?: of \d{1,4})?)\s*$", re.I)
R_REFS = re.compile(r"^[ \t]*(?:\d{1,2}\.?[ \t]+|[IVX]{1,4}\.[ \t]+|#{1,4}[ \t]*)?(?:references|bibliography|references and notes|literature cited|references cited)[ \t]*:?[ \t]*$", re.I | re.M)
R_SEP = re.compile(r"^[ \t\x80-\x9f]*={20,}[ \t\x80-\x9f]*$", re.M)   # the third ruled line sits between two control characters
R_C1 = re.compile(r"[\x80-\x9f]")
R_IMG = re.compile(r"!\[[^\]\n]{0,300}\]\([^)\n]{0,300}\)")
R_LINK = re.compile(r"\[([^\]\n]{0,120})\]\(#[^)\n]{0,120}\)")
R_ATTR = re.compile(r"\{(?:#|\.|ref-type=)[^}\n]{0,160}\}")
R_CITE = re.compile(r"[ \t]*\[@[^\]\n]{0,300}\]")
R_ESC = re.compile(r"\\([\[\]<>'\"*_$#%&~^|])")
R_EMPTY = re.compile(r"[ \t]*\([ \t;,]*\)")
R_WIDE = re.compile(r"   +")   # the padding of wide tables
R_BLANKS = re.compile(r"\n{3,}")
R_SCRUB = re.compile(r"[ \t]*<(?:EMAIL_ADDRESS|PHONE_NUMBER)>[ \t]*")   # the set's privacy filter took citation keys for e-mail addresses
R_HOLLOW = re.compile(r"[ \t]*\[[ \t,;\u2013-]*\]")                    # what is left of a bracket of citations: [,] [-] []
R_CLICK = re.compile(r"^Click here for (?:file|additional data file\.?)[ \t]*$\n?", re.M)
R_DASH = re.compile(r"(?<=\d)--(?=\d)")
# the same rules as one pattern, so a text is walked once: picture, link (its words stay), anchor, citation key, escape (its character stays), scrubbed key
R_MD = re.compile(r"!\[[^\]\n]{0,300}\]\([^)\n]{0,300}\)|\[(?P<lt>[^\]\n]{0,120})\]\(#[^)\n]{0,120}\)|\{(?:#|\.|ref-type=)[^}\n]{0,160}\}|\[@[^\]\n]{0,300}\]"
                  r"|\\(?P<esc>[\[\]<>'\"*_$#%&~^|])|(?P<scrub><(?:EMAIL_ADDRESS|PHONE_NUMBER)>)")
R_LEFT = re.compile(r"\[[ \t,;\u2013-]*\]|\([ \t;,]*\)")


def _md(m):
    if m.group("lt") is not None:
        return m.group("lt")
    if m.group("esc") is not None:
        return m.group("esc")
    return " " if m.group("scrub") else ""


def broken_layout(text):
    """a PDF whose text came out a word a line (measured 25-Dec: 3 to 9 in 100 arXiv papers, more in the old ones)"""
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) < 20:
        return False
    avg = sum(len(l) for l in lines) / len(lines)
    one = sum(1 for l in lines if len(l.split()) <= 1) / len(lines)
    return avg < 15 or one > 0.6


def clean_arxiv_pdf(text, careful=False):
    """PDF text: one visual line a line, page numbers, picture labels. Out: the stamp, page numbers and label debris; hyphen breaks joined;
    full-width lines joined into paragraphs (a line clearly shorter than the page's lines ends a paragraph or is a heading).
    careful (29-Dec-2026, used when a training set is cut, not when indexing, so the fingerprints stay as they are): a hyphen at a line
    end is kept when the paper itself writes the word with a hyphen elsewhere ("five-card") and not as one word ("fivecard")."""
    lines = text.translate(LIG).split("\n")
    words = set(w.lower() for w in R_HWORD.findall(text)) if careful else ()
    keep, run = [], []

    def flush():
        if len(run) < 5:   # five or more very short lines in a row are picture labels or a formula in pieces
            keep.extend(run)
        run.clear()

    for i, l in enumerate(lines):
        s = l.strip()
        if (i < 3 and R_STAMP.match(s)) or (len(s) <= 16 and R_PAGENO.match(s)):
            continue
        if s and len(s) <= 12:
            run.append(l)
            continue
        flush()
        keep.append(l)
    flush()
    lens = sorted(len(l.rstrip()) for l in keep if len(l.rstrip()) > 20)
    if not lens:
        return "\n".join(keep).strip()
    full = 0.72 * lens[int(len(lens) * 0.9)]
    out, buf = [], ""
    for l in keep:
        s = l.strip()
        if not s:
            if buf:
                out.append(buf)
                buf = ""
            continue
        if not buf:
            buf = s
        elif buf.endswith("-") and len(buf) > 1 and buf[-2].isalpha() and s[:1].islower():
            left, right = (R_TAILWORD.search(buf[:-1]), R_HEADWORD.match(s)) if careful else (None, None)
            if left and right and (left.group(0) + "-" + right.group(0)).lower() in words and (left.group(0) + right.group(0)).lower() not in words:
                buf = buf + s          # the paper writes it with a hyphen elsewhere: the hyphen is real
            else:
                buf = buf[:-1] + s
        else:
            buf = buf + " " + s
        if len(l.rstrip()) < full:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return "\n".join(out).strip()


def clean_pmc(text, title):
    """out: the journal and article details block (everything up to the third ruled line); the title goes on top"""
    seps = [m for m in R_SEP.finditer(text[:30000])]
    if len(seps) >= 3:
        text = text[seps[2].end():]
    return ((title + "\n\n") if title else "") + R_C1.sub("", text).strip()


def clean_pubmed_md(text):
    """the PubMed set is Markdown made from XML: out go the anchors, citation keys, picture links and backslash escapes"""
    t = R_MD.sub(_md, text)
    t = R_LEFT.sub("", t)
    if "Click here" in t:
        t = R_CLICK.sub("", t)
    if "--" in t:
        t = R_DASH.sub("\u2013", t)
    for ch in (",", ".", ";"):   # a removed key leaves its space in front of the punctuation
        t = t.replace(" " + ch, ch)
    return R_WIDE.sub("  ", t).strip()


R_HWORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)+|[A-Za-z]+")
R_TAILWORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*$")
R_HEADWORD = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
R_ABSTRACT = re.compile(r"^[ \t]*(?:abstract|a b s t r a c t)\b", re.I | re.M)
R_EMAIL = re.compile(r"[\w.+{},|-]+@[\w-]+(?:\.[\w-]+)+")


def drop_author_block(t, title=""):
    """29-Dec-2026, when a training set is cut: the names, affiliations and e-mail addresses between the title and the abstract go
    (noise, and personal detail a model has no need to learn). -> (text, changed)"""
    changed = False
    head = t[:5000]
    m = R_ABSTRACT.search(head)
    if m and m.start() > 0:
        first = " ".join((title or "").split()) or head[:m.start()].strip().split("\n")[0]
        t, changed = (first + "\n\n" if first else "") + t[m.start():], True
    # what is still near the top (no abstract heading, or a footnote under it): a short line with an address goes, and an address inside
    # a paragraph is taken out of it
    at = t.rfind("\n", 0, 5000)
    if at > 0 and "@" in t[:at]:
        kept = []
        for l in t[:at].split("\n"):
            if R_EMAIL.search(l):
                if len(l) < 200:
                    continue
                l = R_EMAIL.sub("", l)
            kept.append(l)
        t, changed = "\n".join(kept) + t[at:], True
    return t, changed


def cut_references(text):
    """the reference list is cut at its heading when the heading is in the second half (what follows it, an appendix, goes too)"""
    last = None
    for m in R_REFS.finditer(text):
        last = m
    if last is not None and last.start() > 0.5 * len(text):
        return text[:last.start()].rstrip(), True
    return text, False


def clean(src, text, title="", references=False, careful=False):
    """careful=True is for cutting a training set (kept hyphens, no author block); the index pass uses careful=False"""
    if src == "arxivpdf":
        t = clean_arxiv_pdf(text, careful)
    elif src == "pmc":
        t = clean_pmc(text, title)
    elif src == "pubmed":
        t = clean_pubmed_md(text)
    else:
        t = text.translate(LIG).strip()
    if not references and src in ("arxivpdf", "pmc", "pubmed", "pes2o", "arxivtex"):
        t = cut_references(t)[0]
    if careful and src in ("arxivpdf", "arxivtex", "pes2o"):
        t = drop_author_block(t, title)[0]
    return R_BLANKS.sub("\n\n", t)


# ---------------------------------------------------------------------------------------------------------------- measures
R_WORD = re.compile(r"[a-z]+")
R_LETTERS = re.compile(r"[^\W\d_]+")
R_HYPHEN_BREAK = re.compile(r"-\n(?=[a-z])")
R_W4 = re.compile(r"[a-z]{4,}")
STOP = frozenset("the of and in to a is that for with as are on by this be we from".split())
STOP_OTHER = frozenset("de la que el los del las les des et der die und das da dos em para com uma os na il di che per una um nao est sont pour dans avec".split())
_PICK = {}


def language(prefix):
    ws = R_WORD.findall(prefix[:10000].lower())
    if len(ws) < 50:
        return "?"
    en = sum(map(STOP.__contains__, ws)) / len(ws)
    if en >= 0.12:
        return "en"
    ot = sum(map(STOP_OTHER.__contains__, ws)) / len(ws)
    if ot >= 0.06 and ot > en:
        return "other"
    p = prefix[:20000]
    letters = sum(1 for c in p if c.isalpha())
    if letters and sum(1 for c in p if c.isalpha() and ord(c) > 0x24F) / letters > 0.3:   # mostly another script
        return "other"
    return "en"   # few common words but no other language either: formulas and tables


def letters_share(prefix):
    p = "".join(prefix[:10000].split())
    return (1.0 - len(R_LETTERS.sub("", p)) / len(p)) if p else 0.0


def sketch(cleaned):
    """the 8 smallest 64-bit hashes of the 5-word runs (words of 4+ letters) that start at a picked word; the same in every extraction of a paper"""
    ws = R_W4.findall(cleaned[:SKETCH_CHARS].lower())
    if len(ws) < 60:
        return []
    if len(_PICK) > 2000000:
        _PICK.clear()
    pick = _PICK
    for w in set(ws).difference(pick):
        pick[w] = (zlib.crc32(w.encode()) & 15) == 0
    seen = {" ".join(ws[i:i + 5]) for i in range(len(ws) - 4) if pick[ws[i]]}
    hs = [int.from_bytes(blake2b(g.encode(), digest_size=8).digest(), "little") for g in seen]
    return heapq.nsmallest(SKETCH_K, hs)


def measure(src, n):
    """the index line of one normalised record (no text in it)"""
    text = n["text"]
    raw = text[:PREFIX]
    q = "ok"
    if "is_retracted" in n["f"]:
        q = "retracted"
    elif not text.strip():
        q = "empty"
    elif src == "arxivpdf" and broken_layout(raw):
        q = "broken_layout"
    if q != "ok":
        cl = ""
    elif src == "arxivpdf":   # for measuring, the two things that change words are enough (the full clean-up is done when the text is cut)
        cl = R_HYPHEN_BREAK.sub("", raw.translate(LIG))
    else:
        cl = clean(src, raw, n["t"], references=True)
    if q == "ok":
        if n["k"] != "abstract" and len(text) < MIN_FULL_CHARS:
            q = "short"
        elif n["k"] == "abstract" and len(text) < 200:
            q = "short"
        elif letters_share(cl) < 0.5:
            q = "not_text"
    return {"id": n["cid"], "v": n["v"], "d": n["d"], "c": n["c"][:120], "l": licence_class(n["l"]), "t": n["t"], "k": n["k"], "ch": len(text), "q": q,
            "g": language(cl) if q == "ok" else "?", "s": sketch(cl) if (q == "ok" and n["k"] != "abstract") else [], "f": n["f"]}


# ---------------------------------------------------------------------------------------------------------------- index
def low_priority():
    """below-normal processor, very low disk and memory priority: a training run that keeps the model in the file cache is not pushed out"""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        p.ionice(psutil.IOPRIO_VERYLOW)
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        v = ctypes.c_ulong(1)   # MEMORY_PRIORITY_VERY_LOW
        k.SetProcessInformation(k.GetCurrentProcess(), 0, ctypes.byref(v), ctypes.sizeof(v))   # 0 = ProcessMemoryPriority
    except Exception:  # noqa: BLE001
        pass


def index_path(prep, rel):
    return os.path.join(prep, "index", rel.replace("/", os.sep) + ".idx.jsonl.gz")


def index_one(job):
    src, path, rel, prep, limit = job
    low_priority()
    if os.path.exists(os.path.join(prep, "STOP")):
        return rel, -1, 0.0
    out = index_path(prep, rel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    st = os.stat(path)
    t0, count, last = time.time(), 0, -1
    tmp = out + ".tmp%d" % os.getpid()
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as w:
        w.write(json.dumps({"head": 1, "src": src, "file": rel, "size": st.st_size, "mtime": int(st.st_mtime), "prep": PREP_VERSION, "limit": limit}) + "\n")
        for n, r in records(path):
            try:
                m = measure(src, normalise(src, r))
            except Exception as e:  # noqa: BLE001  (one odd record never stops a file)
                m = {"id": "", "q": "unreadable", "err": repr(e)[:120]}
            m["n"] = n
            w.write(json.dumps(m, ensure_ascii=False, separators=(",", ":")) + "\n")
            count, last = count + 1, n
            if limit and count >= limit:
                break
            if count % 2000 == 0 and os.path.exists(os.path.join(prep, "STOP")):
                w.close()
                os.remove(tmp)
                return rel, -1, time.time() - t0
    os.replace(tmp, out)
    return rel, count, time.time() - t0


def source_files(only=None):
    for src, pat, _rank, _kind in SOURCES:
        if only and src not in only:
            continue
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            yield src, p, os.path.relpath(p, ROOT).replace(os.sep, "/")


def index_head(out):
    try:
        with gzip.open(out, "rt", encoding="utf-8") as h:
            return json.loads(h.readline())
    except Exception:  # noqa: BLE001
        return None


def cmd_index(a):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    prep = a.prep
    os.makedirs(prep, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    jobs, have = [], 0
    for src, p, rel in source_files(only):
        st = os.stat(p)
        if time.time() - st.st_mtime < 900:   # a file the feed may still be writing waits for the next run
            continue
        h = index_head(index_path(prep, rel)) if os.path.exists(index_path(prep, rel)) else None
        if h and h.get("size") == st.st_size and h.get("mtime") == int(st.st_mtime) and h.get("prep") == PREP_VERSION and not h.get("limit") and not a.limit_records:
            have += 1
            continue
        jobs.append((src, p, rel, prep, a.limit_records))
    if a.limit_files:
        per = {}
        jobs = [j for j in jobs if per.setdefault(j[0], []).append(1) or len(per[j[0]]) <= a.limit_files]
    jobs.sort(key=lambda j: os.path.getsize(j[1]))   # the small files first: work is kept per finished file, so a stop or a reboot loses little
    log = os.path.join(prep, "index.log")

    def say(s):
        print(s, flush=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + s + "\n")
    say(f"index: {len(jobs)} files to read, {have} already indexed, {a.workers} workers")
    done = recs = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(index_one, j) for j in jobs]
        for f in as_completed(futs):
            rel, count, secs = f.result()
            done += 1
            if count < 0:
                continue
            recs += count
            if done % 25 == 0 or secs > 600:
                say(f"index: {done} of {len(jobs)} files, {recs} papers, {round((time.time() - t0) / 60)} min; last {rel} ({count} in {round(secs)} s)")
    stopped = os.path.exists(os.path.join(prep, "STOP"))
    say(f"index: {'STOPPED by the STOP file' if stopped else 'DONE'}: {recs} papers from {done} files in {round((time.time() - t0) / 60)} min")
    return 0


# ---------------------------------------------------------------------------------------------------------------- merge
def cmd_merge(a):
    import numpy as np
    prep = a.prep
    db_tmp = os.path.join(prep, "catalogue.db.tmp")
    for p in (db_tmp, db_tmp + "-journal"):
        if os.path.exists(p):
            os.remove(p)
    db = sqlite3.connect(db_tmp)
    db.executescript("""PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-2000000;
        CREATE TABLE files(fid INTEGER PRIMARY KEY, src TEXT, path TEXT);
        CREATE TABLE papers(rid INTEGER PRIMARY KEY, fid INT, line INT, src TEXT, cid TEXT, version INT, date TEXT, cats TEXT, field TEXT, licence TEXT, open INT,
                            kind TEXT, chars INT, lang TEXT, quality TEXT, title TEXT, flags TEXT, keep INT DEFAULT 0, why TEXT DEFAULT '', dup_of INT, split TEXT DEFAULT '');
        CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);""")
    t0 = time.time()
    say = lambda s: print(time.strftime("%H:%M:%SZ ", time.gmtime()) + s, flush=True)
    shards = sorted(glob.glob(os.path.join(prep, "index", "**", "*.idx.jsonl.gz"), recursive=True))
    from array import array   # compact: tens of millions of Python ints in lists would take many GB
    cols = {"idh": array("Q"), "rank": array("b"), "ver": array("q"), "chars": array("q"), "ok": array("b"), "th": array("Q")}
    h64 = lambda s: int.from_bytes(blake2b(s.encode(), digest_size=8).digest(), "little")
    sk_rows, sk_vals = array("q"), array("Q")
    rid = 0
    for fid, sh in enumerate(shards):
        with gzip.open(sh, "rt", encoding="utf-8") as h:
            head = json.loads(h.readline())
            src = head["src"]
            db.execute("INSERT INTO files VALUES(?,?,?)", (fid, src, head["file"]))
            rows = []
            for line in h:
                m = json.loads(line)
                if not m.get("id"):
                    continue
                rows.append((rid, fid, m["n"], src, m["id"], m["v"], m["d"], m["c"], field_of(src, m["c"]), m["l"], 1 if m["l"] in OPEN else 0, m["k"], m["ch"], m["g"], m["q"], m["t"], ",".join(m["f"])))
                cols["idh"].append(int.from_bytes(blake2b(m["id"].encode(), digest_size=8).digest(), "little"))
                cols["rank"].append(RANK[src] if m["k"] != "abstract" else max(RANK[src], 6))
                cols["ver"].append(m["v"])
                cols["chars"].append(min(m["ch"], 2**31 - 1))
                cols["ok"].append(1 if m["q"] == "ok" else 0)
                tn = re.sub(r"[^a-z0-9]", "", m["t"].lower())
                cols["th"].append(h64(tn) if len(tn) >= 12 else 0)
                if m["s"]:
                    sk_rows.extend([rid] * len(m["s"]))
                    sk_vals.extend(m["s"])
                rid += 1
            db.executemany("INSERT INTO papers(rid,fid,line,src,cid,version,date,cats,field,licence,open,kind,chars,lang,quality,title,flags) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        if fid % 200 == 0:
            say(f"merge: read {fid + 1} of {len(shards)} index files, {rid} papers")
    N = rid
    idh = np.frombuffer(cols["idh"], dtype=np.uint64).copy()
    rank = np.frombuffer(cols["rank"], dtype=np.int8).astype(np.int64)
    ver = np.frombuffer(cols["ver"], dtype=np.int64).copy()
    chars = np.frombuffer(cols["chars"], dtype=np.int64).copy()
    ok = np.frombuffer(cols["ok"], dtype=np.int8).astype(bool)
    th = np.frombuffer(cols["th"], dtype=np.uint64).copy()
    cols.clear()
    say(f"merge: {N} papers loaded in {round(time.time() - t0)} s; filling arXiv fields from the arXiv records")
    db.execute("CREATE INDEX p_cid ON papers(cid)")
    db.create_function("field_of", 2, field_of)
    db.execute("""UPDATE papers SET cats = m.cats, date = CASE WHEN papers.date = '' THEN m.date ELSE papers.date END, title = CASE WHEN papers.title = '' THEN m.title ELSE papers.title END
                  FROM (SELECT cid, cats, date, title, MAX(version) FROM papers WHERE src = 'arxivmeta' GROUP BY cid) m
                  WHERE papers.cid = m.cid AND papers.src IN ('arxivtex', 'arxivabs') """)
    db.execute("UPDATE papers SET field = field_of('arxivmeta', cats) WHERE src IN ('arxivtex', 'arxivabs')")

    # ---- one copy per id: the best readable one (rank, then the newest version, then the longest)
    keep = ok.copy()
    why = np.zeros(N, dtype=np.int8)        # 0 none, 1 same id, 2 near duplicate, 3 boilerplate
    dup_of = np.full(N, -1, dtype=np.int64)
    order = np.lexsort((-chars, -ver, rank, ~ok, idh))
    sid = idh[order]
    first = np.ones(N, dtype=bool)
    first[1:] = sid[1:] != sid[:-1]
    head_pos = np.maximum.accumulate(np.where(first, np.arange(N), 0))
    best = order[head_pos]
    loser = order[~first]
    was_ok = keep[loser]
    keep[loser] = False
    why[loser[was_ok]] = 1
    dup_of[loser] = best[~first]
    say(f"merge: same id: {int(was_ok.sum())} extra copies set aside; {int(keep.sum())} papers left")

    # ---- the same paper under two ids: shared fingerprint hashes
    R = np.frombuffer(sk_rows, dtype=np.int64).copy()
    H = np.frombuffer(sk_vals, dtype=np.uint64).copy()
    del sk_rows, sk_vals
    m = keep[R]
    R, H = R[m], H[m]
    o = np.argsort(H, kind="stable")
    R, H = R[o], H[o]
    start = np.ones(len(H), dtype=bool)
    start[1:] = H[1:] != H[:-1]
    starts = np.flatnonzero(start)
    lens = np.diff(np.append(starts, len(H)))
    boiler = int((lens > BOILERPLATE).sum())
    # a text whose fingerprint is mostly hashes seen in more than 30 papers is a publisher's standard page, not a paper
    brow = np.repeat(lens > BOILERPLATE, lens)
    bcount = np.bincount(R[brow], minlength=N)
    page = bcount >= 5
    keep[page] = False
    why[page] = 3
    pairs = []
    for L in range(2, BOILERPLATE + 1):
        s = starts[lens == L]
        if not len(s):
            continue
        for i in range(L):
            for j in range(i + 1, L):
                x, y = R[s + i], R[s + j]
                pairs.append(np.minimum(x, y).astype(np.uint64) << np.uint64(32) | np.maximum(x, y).astype(np.uint64))
    parent = np.arange(N, dtype=np.int64)
    n_pairs = 0
    if pairs:
        pc, cnt = np.unique(np.concatenate(pairs), return_counts=True)
        A, B = (pc >> np.uint64(32)).astype(np.int64), (pc & np.uint64(0xFFFFFFFF)).astype(np.int64)
        # the same paper: 5 of the 8 hashes shared, or 3 of the 8 and the same title (two papers by one author can share a long passage)
        # 29-Dec-2026: not when one text is more than twice as long as the other and the titles differ. The first merge set whole books
        # aside for one paper inside them (37,034 pairs of this kind, 1.0 billion characters lost); now both are kept.
        same_title = (th[A] == th[B]) & (th[A] != 0)
        close = np.minimum(chars[A], chars[B]) * 2 >= np.maximum(chars[A], chars[B])
        same = ((cnt >= SKETCH_STRICT) & (close | same_title)) | ((cnt >= SKETCH_SHARED) & same_title)
        same &= keep[A] & keep[B]
        A, B = A[same], B[same]
        n_pairs = len(A)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for x, y in zip(A.tolist(), B.tolist()):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)
        members = np.unique(np.concatenate([A, B])) if n_pairs else np.zeros(0, dtype=np.int64)
        roots = np.array([find(int(x)) for x in members], dtype=np.int64)
        o2 = np.lexsort((-chars[members], -ver[members], rank[members], roots))
        mem, rts = members[o2], roots[o2]
        f2 = np.ones(len(mem), dtype=bool)
        f2[1:] = rts[1:] != rts[:-1]
        hp = np.maximum.accumulate(np.where(f2, np.arange(len(mem)), 0))
        lose = mem[~f2]
        keep[lose] = False
        why[lose] = 2
        dup_of[lose] = mem[hp][~f2]
        sample = np.random.default_rng(7).choice(len(lose), size=min(60, len(lose)), replace=False) if len(lose) else []
        with open(os.path.join(prep, "duplicates_sample.txt"), "w", encoding="utf-8") as fh:
            fh.write("60 pairs picked at random from the papers set aside as the same paper under another id (set aside | kept)\n\n")
            for i in sample:
                x, y = int(lose[i]), int(mem[hp][~f2][i])
                rx = db.execute("SELECT src, cid, chars, title FROM papers WHERE rid=?", (x,)).fetchone()
                ry = db.execute("SELECT src, cid, chars, title FROM papers WHERE rid=?", (y,)).fetchone()
                fh.write(f"{rx}\n{ry}\n\n")
    say(f"merge: same paper under another id: {int((why == 2).sum())} set aside from {n_pairs} matching pairs ({boiler} boilerplate hashes ignored); {int(keep.sum())} papers kept")

    # ---- held-back: 1 in 100 by the id's hash, the same for ever
    held = (idh % np.uint64(HELD_BACK_ONE_IN)) == 0
    WHY = ("", "same_id", "near_duplicate", "boilerplate")
    kl, wl, dl, hl = keep.tolist(), why.tolist(), dup_of.tolist(), held.tolist()
    db.executemany("UPDATE papers SET keep=?, why=?, dup_of=?, split=? WHERE rid=?",
                   ((1 if kl[i] else 0, WHY[wl[i]], (dl[i] if dl[i] >= 0 else None), ("heldout" if hl[i] else "train"), i) for i in range(N)))
    db.execute("UPDATE papers SET why = quality WHERE quality != 'ok'")
    db.executescript("CREATE INDEX p_pick ON papers(keep, kind, src, date); CREATE INDEX p_field ON papers(keep, field, date); CREATE INDEX p_fid ON papers(fid);")
    rep = {"made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prep_version": PREP_VERSION, "papers_indexed": N, "kept": int(keep.sum()), "index_files": len(shards)}
    q = lambda sql: [list(r) for r in db.execute(sql)]
    rep["by_source"] = q("SELECT src, kind, COUNT(*), SUM(keep), SUM(CASE WHEN keep THEN chars ELSE 0 END) FROM papers GROUP BY src, kind ORDER BY src")
    rep["not_kept_why"] = q("SELECT why, COUNT(*) FROM papers WHERE keep=0 GROUP BY why ORDER BY 2 DESC")
    rep["kept_full_by_field"] = q("SELECT field, COUNT(*), SUM(chars) FROM papers WHERE keep=1 AND kind!='abstract' GROUP BY field ORDER BY 2 DESC")
    rep["kept_full_by_licence"] = q("SELECT licence, COUNT(*) FROM papers WHERE keep=1 AND kind!='abstract' GROUP BY licence ORDER BY 2 DESC")
    rep["kept_full_by_year"] = q("SELECT substr(date,1,4), COUNT(*) FROM papers WHERE keep=1 AND kind!='abstract' GROUP BY 1 ORDER BY 1")
    rep["kept_full_by_language"] = q("SELECT lang, COUNT(*) FROM papers WHERE keep=1 AND kind!='abstract' GROUP BY lang ORDER BY 2 DESC")
    rep["kept_by_split"] = q("SELECT split, kind, COUNT(*) FROM papers WHERE keep=1 GROUP BY split, kind")
    db.execute("INSERT INTO meta VALUES('report', ?)", (json.dumps(rep),))
    db.commit()
    db.close()
    final = os.path.join(prep, "catalogue.db")
    os.replace(db_tmp, final)
    json.dump(rep, open(os.path.join(prep, "report.json"), "w", encoding="utf-8"), indent=1)
    say(f"merge: DONE in {round((time.time() - t0) / 60)} min: {final}")
    return 0


# ---------------------------------------------------------------------------------------------------------------- use
def cmd_report(a):
    print(open(os.path.join(a.prep, "report.json"), encoding="utf-8").read())
    return 0


def cmd_find(a):
    db = sqlite3.connect(os.path.join(a.prep, "catalogue.db"))
    words = [w for w in re.findall(r"\w+", a.title.lower()) if w]
    sql = "SELECT src, cid, version, date, chars, keep, why, split, title FROM papers WHERE " + " AND ".join("lower(title) LIKE ?" for _ in words) + " LIMIT 40"
    for r in db.execute(sql, ["%" + w + "%" for w in words]):
        print(r)
    return 0


def cmd_cut(a):
    db = sqlite3.connect(os.path.join(a.prep, "catalogue.db"))
    where, args = ["p.keep=1", "p.kind=?", "p.split=?", "p.chars>=?"], [a.kind, a.split, a.min_chars]
    for col, val in (("src", a.source), ("field", a.field), ("lang", a.lang)):
        if val:
            vs = val.split(",")
            where.append(f"p.{col} IN ({','.join('?' * len(vs))})")
            args += vs
    if a.since:
        where.append("p.date>=?")
        args.append(a.since)
    if a.until:
        where.append("p.date<? AND p.date!=''")
        args.append(a.until)
    if a.licence == "open":
        where.append("p.open=1")
    # 29-Dec-2026: by arXiv category (any of the paper's categories). --topic ml is the set for papers about making models.
    cats = [c for c in (a.cats or "").split(",") if c] + (list(ML_CATS) if a.topic == "ml" else [])
    if cats:
        where.append("p.src IN ('arxivpdf','arxivtex') AND (" + " OR ".join(["(' ' || p.cats || ' ') LIKE ?"] * len(cats)) + ")")
        args += [f"% {c} %" for c in cats]
    rows = db.execute("SELECT p.rid, f.path, p.line, p.src, p.cid, p.title, p.date, p.field, p.licence FROM papers p JOIN files f ON f.fid = p.fid WHERE " + " AND ".join(where), args).fetchall()
    total = len(rows)
    if a.max_papers and total > a.max_papers:
        rows = random.Random(a.seed).sample(sorted(rows), a.max_papers)
    by = {}
    for r in rows:
        by.setdefault(r[1], {})[r[2]] = r
    os.makedirs(a.out, exist_ok=True)
    jl = gzip.open(os.path.join(a.out, "papers.jsonl.gz"), "wt", encoding="utf-8") if a.format == "jsonl" else None
    n = chars = 0
    man = []
    for path, want in sorted(by.items()):
        last = max(want)
        for ln, r in records(os.path.join(ROOT, path)):
            if ln in want:
                _rid, _p, _l, src, cid, title, date, field, lic = want[ln]
                nm = normalise(src, r)
                t = clean(src, nm["text"], nm["t"] or title, references=a.keep_references, careful=True)
                if a.max_chars and len(t) > a.max_chars:   # cut at the end of a paragraph when there is one in the second half
                    at = t.rfind("\n", a.max_chars // 2, a.max_chars)
                    t = t[:at if at > 0 else a.max_chars]
                if jl:
                    jl.write(json.dumps({"id": cid, "title": title, "date": date, "field": field, "licence": lic, "text": t}, ensure_ascii=False) + "\n")
                else:
                    with open(os.path.join(a.out, re.sub(r"[^A-Za-z0-9._-]", "_", cid) + ".txt"), "w", encoding="utf-8") as fh:
                        fh.write(t)
                man.append({"id": cid, "title": title, "date": date, "field": field, "licence": lic, "chars": len(t)})
                n, chars = n + 1, chars + len(t)
            if ln >= last:
                break
    if jl:
        jl.close()
    json.dump({"made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prep_version": PREP_VERSION, "asked": vars(a), "matching": total, "written": n, "chars": chars, "papers": man},
              open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({"matching": total, "written": n, "chars": chars, "out": a.out}))
    return 0


# ---------------------------------------------------------------------------------------------------------------- insights
# 29-Dec-2026, for the owner: "it's quite useful to know what your data set is about before running it". One file, prepared\insights.json,
# that a program (the standalone Finetuner) or a model can read: what is in the corpus, by source, field, year and licence; the subject
# sets worth training on (machine learning first); what a sample of the text looks like after cleaning, good and bad; how long it takes
# to train on at a measured speed. Nothing here changes the catalogue.
WHY_MEANS = {"same_id": "a second copy of the same paper id (the best copy is kept)", "near_duplicate": "the same paper under another id",
             "short": "too short to be a paper", "broken_layout": "the text came out of the PDF in pieces", "boilerplate": "a publisher's standard page, not a paper",
             "empty": "no text", "retracted": "retracted by its journal", "not_text": "mostly not words"}
TOPICS = [{"id": "ml", "name": "Machine learning (making and training models)", "cats": ML_CATS,
           "how": "arXiv full texts filed under any of: " + ", ".join(ML_CATS)}]
# measured on one RTX 5090 with Qwen 4 35B, pieces of 2,048 tokens, batch 1 x 4: the 200-paper proof (6,364,915 characters in 326 steps of
# 63.5 s) and, on 29-Dec, the same 200 papers and settings with 4-bit experts in the standalone Finetuner (326 steps in 5,496 s of training,
# other programs using the PC part of the time). A program with its own measurement should use that.
SPEED_REF = {"model": "Qwen 4 35B", "card": "one RTX 5090 (32 GB)", "measured": "2026-12-28", "measured_4bit": "2026-12-29",
             "chars_per_hour_16bit": round(6364915 / (326 * 63.5 / 3600)), "chars_per_hour_4bit": round(6364915 / (5496 / 3600)),
             "quality_4bit": {"what": "perplexity of the finished model (lower is better), same 200 papers, same settings, both models shrunk to Q4_K_M",
                              "untrained": {"seen": 7.4294, "unseen": 7.5165, "control": 6.0794},
                              "trained_16bit": {"seen": 6.5414, "unseen": 6.7900, "control": 5.5900},
                              "trained_4bit": {"seen": 6.5506, "unseen": 6.7927, "control": 5.6122},
                              "margin_of_each_figure": "0.07 to 0.09", "verdict": "no difference that can be measured"},
             "note": "the 4-bit figure is from a full run of 326 steps; the finished model scores the same as the one trained with 16-bit experts"}
R_SYMBOL_LINE = re.compile(r"[A-Za-z]")


def year_bucket(y):
    if not y:
        return "no date"
    if not y.isdigit() or int(y) > time.gmtime().tm_year + 1:
        return "impossible date"
    n = int(y)
    return "before 1990" if n < 1990 else (f"{n // 10 * 10}-{n // 10 * 10 + 9}" if n < 2010 else ("2010-2014" if n < 2015 else y))


def year_order(kv):   # oldest first, the two odd groups last
    k = kv[0]
    return (0, "") if k == "before 1990" else ((2, k) if k in ("no date", "impossible date") else (1, k))


def text_check(db, per_source=120, files_each=30, seed=13):
    """reads a sample of kept full papers the way cut does and measures what is left in the text"""
    rnd, out = random.Random(seed), []
    # the papers of one file sit next to each other in the catalogue, in line order: where each file starts is read once (one pass over
    # the table, or at once when the catalogue has the p_fid index), and each file's first papers are then fetched by row number
    first = dict(db.execute("SELECT fid, MIN(rid) FROM papers GROUP BY fid"))
    for src in ("arxivtex", "arxivpdf", "pes2o", "pmc", "pubmed"):
        files = [r for r in db.execute("SELECT fid, path FROM files WHERE src=?", (src,))]
        rnd.shuffle(files)
        got = []
        for fid, path in files[:files_each]:
            if fid not in first:
                continue
            want = {r[0]: r[1] for r in db.execute("SELECT line, title FROM papers WHERE rid>=? AND rid<? AND fid=? AND keep=1 AND kind='full' AND line<400 ORDER BY rid LIMIT ?",
                                                    (first[fid], first[fid] + 400, fid, max(1, per_source // files_each)))}
            if not want:
                continue
            last = max(want)
            try:
                for ln, r in records(os.path.join(ROOT, path)):
                    if ln in want:
                        nm = normalise(src, r)
                        title = nm["t"] or want[ln]
                        base = clean(src, nm["text"], title)
                        t = clean(src, nm["text"], title, careful=True)
                        lines = [l for l in t.split("\n") if l.strip()]
                        got.append({"chars": len(t), "refs_left": bool(R_REFS.search(t)), "email_top": bool(R_EMAIL.search(t[:3000])),
                                    "block_removed": src in ("arxivpdf", "arxivtex", "pes2o") and drop_author_block(base, title)[1],
                                    "hyphen": len(re.findall(r"[a-z]-\n[a-z]", t)), "short": sum(1 for l in lines if len(l.strip()) <= 12),
                                    "symbol": sum(1 for l in lines if len(l.strip()) > 12 and len(R_SYMBOL_LINE.findall(l)) < 0.5 * len(l.replace(" ", ""))),
                                    "short_ch": sum(len(l.strip()) for l in lines if len(l.strip()) <= 12),
                                    "symbol_ch": sum(len(l.strip()) for l in lines if len(l.strip()) > 12 and len(R_SYMBOL_LINE.findall(l)) < 0.5 * len(l.replace(" ", ""))),
                                    "lines": len(lines)})
                    if ln >= last:
                        break
            except Exception as e:   # one unreadable file must not stop the report
                out.append({"source": src, "error": f"{type(e).__name__} in {path}"})
        if not got:
            continue
        n, ch, ls = len(got), sum(g["chars"] for g in got), sum(g["lines"] for g in got)
        pct = lambda k: round(100.0 * sum(1 for g in got if g[k]) / n, 1)
        out.append({"source": src, "sampled": n, "median_chars": sorted(g["chars"] for g in got)[n // 2],
                    "reference_list_left_pct": pct("refs_left"), "author_block_removed_pct": pct("block_removed"), "email_near_top_left_pct": pct("email_top"),
                    "hyphen_breaks_left_per_10k_chars": round(1e4 * sum(g["hyphen"] for g in got) / max(1, ch), 2),
                    "very_short_lines_pct": round(100.0 * sum(g["short"] for g in got) / max(1, ls), 1),
                    "mostly_symbol_lines_pct": round(100.0 * sum(g["symbol"] for g in got) / max(1, ls), 1),
                    # the same two as a share of the characters, which is what a model is taught on
                    "very_short_text_pct": round(100.0 * sum(g["short_ch"] for g in got) / max(1, ch), 2),
                    "mostly_symbol_text_pct": round(100.0 * sum(g["symbol_ch"] for g in got) / max(1, ch), 2)})
    return out


def cmd_insights(a):
    t0 = time.time()
    db = sqlite3.connect("file:" + os.path.join(a.prep, "catalogue.db").replace("\\", "/") + "?mode=ro", uri=True)
    rep = json.loads(db.execute("SELECT v FROM meta WHERE k='report'").fetchone()[0])
    kinds = {}
    for src, kind, n, kept, chars in rep["by_source"]:
        k = kinds.setdefault(kind, [0, 0])
        k[0], k[1] = k[0] + (kept or 0), k[1] + (chars or 0)
    held = {k: n for s, k, n in rep["kept_by_split"] if s == "heldout"}
    full_n, full_ch = kinds.get("full", [0, 0])
    out = {"what": "corpus insights", "schema": 1, "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "corpus": "science", "root": ROOT,
           "prep_version": PREP_VERSION, "catalogue_made": rep["made"],
           "totals": {"records_indexed": rep["papers_indexed"], "records_kept": rep["kept"], "full_papers": full_n, "books": kinds.get("book", [0, 0])[0],
                      "abstracts_only": kinds.get("abstract", [0, 0])[0], "full_paper_chars": full_ch, "full_paper_tokens_estimate": full_ch // 4,
                      "held_back_full_papers": held.get("full", 0), "held_back_share": f"1 in {HELD_BACK_ONE_IN}"},
           "by_source": [{"source": s, "kind": k, "indexed": n, "kept": kept or 0, "chars": chars or 0} for s, k, n, kept, chars in rep["by_source"]],
           "by_field": [{"field": f or "(none)", "papers": n, "chars": c} for f, n, c in rep["kept_full_by_field"]],
           "by_licence": [{"licence": l, "papers": n, "may_be_reused_in_a_sold_model": l in OPEN} for l, n in rep["kept_full_by_licence"]],
           "by_language": [{"language": l, "papers": n} for l, n in rep["kept_full_by_language"]],
           "set_aside": [{"why": w, "papers": n, "meaning": WHY_MEANS.get(w, "")} for w, n in rep["not_kept_why"]]}
    yb = {}
    for y, n in rep["kept_full_by_year"]:
        yb[year_bucket(y)] = yb.get(year_bucket(y), 0) + n
    out["by_year"] = [{"year": y, "papers": n} for y, n in sorted(yb.items(), key=year_order)]
    # the subject sets and the arXiv categories: one pass over the arXiv full texts
    rows = db.execute("SELECT src, cats, chars, substr(date,1,4), licence, split FROM papers WHERE keep=1 AND kind='full' AND src IN ('arxivpdf','arxivtex')").fetchall()
    cat_n, topics = {}, []
    for c in (x for r in rows for x in (r[1] or "").split()):
        cat_n[c] = cat_n.get(c, 0) + 1
    out["arxiv_categories"] = [{"category": c, "papers": n} for c, n in sorted(cat_n.items(), key=lambda kv: -kv[1])[:60]]
    for tp in TOPICS:
        want = set(tp["cats"])
        sel = [r for r in rows if want.intersection((r[1] or "").split())]
        by_y, by_l, by_f = {}, {}, {}
        for src, _c, ch, y, lic, _s in sel:
            by_y[year_bucket(y)] = by_y.get(year_bucket(y), 0) + 1
            by_l[lic] = by_l.get(lic, 0) + 1
            f = by_f.setdefault("LaTeX source (clean formulas)" if src == "arxivtex" else "PDF text (formulas and tables rough)", [0, 0])
            f[0], f[1] = f[0] + 1, f[1] + ch
        ch = sum(r[2] for r in sel)
        topics.append({"id": tp["id"], "name": tp["name"], "how": tp["how"], "cut_with": f"prepare.py cut --topic {tp['id']} --out <folder>",
                       "papers": len(sel), "chars": ch, "tokens_estimate": ch // 4, "held_back": sum(1 for r in sel if r[5] == "heldout"),
                       "median_chars": sorted(r[2] for r in sel)[len(sel) // 2] if sel else 0,
                       "by_year": [{"year": y, "papers": n} for y, n in sorted(by_y.items(), key=year_order)],
                       "by_licence": [{"licence": l, "papers": n} for l, n in sorted(by_l.items(), key=lambda kv: -kv[1])],
                       "by_form": [{"form": k, "papers": v[0], "chars": v[1]} for k, v in sorted(by_f.items())]})
    out["topics"] = topics
    del rows
    out["text_check"] = {"how": "a sample of kept full papers from each source, read and cleaned exactly as a training set is cut (the first papers of files picked at random)",
                         "by_source": text_check(db, per_source=a.sample)}
    # what is good and what is not, in words, from the figures above
    good, flaws, notes = [], [], []
    for s in out["text_check"]["by_source"]:
        if "error" in s:
            flaws.append(f"{s['source']}: a file could not be read for the sample ({s['error']}).")
            continue
        if s["reference_list_left_pct"] <= 5:
            good.append(f"{s['source']}: the reference list is gone from {round(100 - s['reference_list_left_pct'], 1)} % of the sampled papers.")
        else:
            flaws.append(f"{s['source']}: a reference list is still in {s['reference_list_left_pct']} % of the sampled papers.")
        if s["email_near_top_left_pct"] > 5:
            flaws.append(f"{s['source']}: an e-mail address is still near the top of {s['email_near_top_left_pct']} % of the sampled papers (author details).")
        if s["source"] == "arxivpdf":   # text taken from PDF pages: formulas and tables arrive in pieces
            if s["mostly_symbol_text_pct"] > 3:
                flaws.append(f"arxivpdf: {s['mostly_symbol_text_pct']} % of the text is lines of mostly symbols or numbers (formulas and tables in pieces).")
            if s["very_short_text_pct"] > 2:
                flaws.append(f"arxivpdf: {s['very_short_text_pct']} % of the text is very short lines (table and figure debris).")
        elif s["mostly_symbol_text_pct"] > 3:
            notes.append(f"{s['source']}: {s['mostly_symbol_text_pct']} % of the text is lines of mostly symbols or numbers (formulas and tables as the source wrote them).")
    tot = max(1, sum(f["papers"] for f in out["by_field"]))
    top = out["by_field"][0] if out["by_field"] else None
    if top and top["papers"] > 0.4 * tot:
        flaws.append(f"The mix is lopsided: {round(100 * top['papers'] / tot)} % of the full texts are {top['field']}.")
    recent = sum(y["papers"] for y in out["by_year"] if y["year"].isdigit() and int(y["year"]) >= 2020)
    good.append(f"{round(100 * recent / tot)} % of the full texts are from 2020 or later.")
    openn = sum(l["papers"] for l in out["by_licence"] if l["may_be_reused_in_a_sold_model"])
    (good if openn > 0.8 * tot else flaws).append(f"{round(100 * openn / tot)} % of the full texts carry a licence that allows reuse in a model that is sold (cc0, cc-by, cc-by-sa); every paper is labelled, so the rest can be left out of a cut.")
    for tp in topics:
        pdf = next((f["papers"] for f in tp["by_form"] if f["form"].startswith("PDF")), 0)
        if tp["papers"] and pdf > 0.5 * tp["papers"]:
            flaws.append(f"{tp['name']}: {round(100 * pdf / tp['papers'])} % of its papers come from PDF text, where formulas are rough; the rest come from the authors' LaTeX source.")
    flaws.append("Papers hold ideas and results, almost no working code: a model taught on them alone learns methods, not how to write a training program.")
    out["good"], out["flaws"], out["notes"] = good, flaws, notes
    # how long, at the measured speed
    hours = lambda ch, key: round(ch / SPEED_REF[key], 1)
    sets = [("all full papers", full_ch)] + [(f"topic: {tp['name']}", tp["chars"]) for tp in topics] + \
           [(f"1,000 papers of topic {tp['id']} at the median length", 1000 * tp["median_chars"]) for tp in topics] + \
           [(f"1,000 papers of topic {tp['id']}, each cut to 32,000 characters", 1000 * min(32000, tp["median_chars"])) for tp in topics]
    out["training_time"] = {"speed_reference": SPEED_REF, "sets": [{"set": n, "chars": ch, "hours_16bit": hours(ch, "chars_per_hour_16bit"), "hours_4bit": hours(ch, "chars_per_hour_4bit")} for n, ch in sets]}
    tmp = os.path.join(a.prep, "insights.json.tmp")
    json.dump(out, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.replace(tmp, os.path.join(a.prep, "insights.json"))
    print(json.dumps({"ok": True, "out": os.path.join(a.prep, "insights.json"), "seconds": round(time.time() - t0), "topics": [(t["id"], t["papers"]) for t in topics],
                      "good": len(good), "flaws": len(flaws)}))
    return 0


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # 29-Dec-2026: the corpus can be anywhere (another drive, another PC). --root, or the PAPER_ROOT variable, says where; every path in the
    # catalogue is kept relative to it, so a corpus folder that is moved or copied still works.
    ap.add_argument("--root", default="", help="the corpus folder (the one that holds live, ready-made and prepared); default: PAPER_ROOT, else " + ROOT)
    ap.add_argument("--prep", default="", help="where the index and the catalogue are; default: <root>/prepared")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", default="")
    p.add_argument("--limit-files", type=int, default=0, help="a test: this many files per source")
    p.add_argument("--limit-records", type=int, default=0, help="a test: this many papers per file")
    sub.add_parser("merge")
    sub.add_parser("report")
    p = sub.add_parser("find")
    p.add_argument("title")
    p = sub.add_parser("cut")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=("txt", "jsonl"), default="txt")
    p.add_argument("--source", default="")
    p.add_argument("--field", default="")
    p.add_argument("--cats", default="", help="arXiv categories, comma separated: a paper matches when any of its categories is listed (arXiv full texts only)")
    p.add_argument("--topic", choices=("", "ml"), default="", help="ml = machine learning: " + ", ".join(ML_CATS))
    p.add_argument("--lang", default="en")
    p.add_argument("--since", default="")
    p.add_argument("--until", default="")
    p.add_argument("--licence", choices=("open", "any"), default="any")
    p.add_argument("--split", choices=("train", "heldout"), default="train")
    p.add_argument("--kind", choices=("full", "abstract", "book"), default="full")
    p.add_argument("--min-chars", type=int, default=4000)
    p.add_argument("--max-chars", type=int, default=0)
    p.add_argument("--max-papers", type=int, default=0)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--keep-references", action="store_true")
    p = sub.add_parser("insights", help="writes prepared/insights.json: what is in the corpus, its subject sets, a check of the cleaned text, training time")
    p.add_argument("--sample", type=int, default=120, help="papers read from each source for the text check")
    a = ap.parse_args()
    if a.root:
        ROOT = a.root
        os.environ["PAPER_ROOT"] = a.root   # the index pass starts worker processes, which read the variable when they load this file
    if not os.path.isdir(ROOT):
        print(json.dumps({"ok": False, "error": f"the corpus folder is not there: {ROOT}. Give it with --root or set PAPER_ROOT."}))
        return 2
    a.prep = a.prep or os.path.join(ROOT, "prepared")
    return {"index": cmd_index, "merge": cmd_merge, "report": cmd_report, "find": cmd_find, "cut": cmd_cut, "insights": cmd_insights}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
