"""catalogue.py: what is in a corpus, what is wrong with it, and what to train on next.

It only READS the corpus. Everything it writes goes into the corpus's own data folder (data/corpora/<id>).

  python -I catalogue.py scan   --def corpus.json --data DIR        read new and changed files (folder and records corpora)
  python -I catalogue.py status --def corpus.json --data DIR        counts: usable, held back, trained, waiting, problems
  python -I catalogue.py errors --def ... --data DIR [--why X] [--limit 50] [--offset 0]
  python -I catalogue.py show   --def ... --data DIR --key K        the start of one document's text
  python -I catalogue.py export --def ... --data DIR                 the train-ready file (folder corpora)
  python -I catalogue.py cut    --def ... --data DIR --out DIR [--which new|all] [--format jsonl|trainlab]
                                [--max-docs N] [--max-chars N] [--replay 0.2] [--held-docs 200] [--seed 13]

Kinds of corpus
  folder   any folder of txt, md, pdf, docx, html, csv, eml, xlsx, rtf, jsonl (.gz, .zst). One file is one document; in a
           jsonl file one line is one document ({"text": ...} or {"messages": [...]}).
  records  a converted law and accounting set: text\\...\\*.jsonl.zst and text-licence-needed\\...\\*.jsonl.zst
  papers   a research paper set prepared by corpus/tools/prepare.py (it has its own catalogue.db)

Rules that hold for every kind
  * A damaged document is left out of training. It is never repaired by guessing, and nothing is deleted from the corpus.
  * Documents held back for testing are never trained on.
  * A folder whose name says "licence-needed" is left out unless the corpus says to include it.
  * A PDF or a picture of a page that prep.py has prepared is read from the prepared text, not from the file.
The last line printed is {"result": ...}.
"""
import argparse
from itertools import groupby
import gzip
import hashlib
import io
import json
import os
import random
import re
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "tools")
LIBS = [os.path.join(HERE, "..", "lib", "factory"), os.path.join(HERE, "..", "lib", "finetune", "py")]

CHECK_RULES = 3  # raise when problem_of changes
LINE_EXT = (".jsonl", ".jsonl.gz", ".jsonl.zst")
FILE_EXT = (".txt", ".md", ".rst", ".html", ".htm", ".xhtml", ".csv", ".tsv", ".json", ".eml", ".pdf", ".docx", ".xlsx", ".xlsm", ".rtf")
BAD_CHARS = re.compile("[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\uf8ff]")
SYMBOLS = re.compile(r"[^\w\s]")
LEADERS = re.compile(r"([.\-_=*\u00b7\u2026])\1{3,}")  # the dotted lines of a form are blanks, not damage


def say(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def low_priority():
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # below normal: the PC is shared
    except Exception:
        try:
            os.nice(5)
        except Exception:
            pass


def h(text, n=8):
    return hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=n).hexdigest()


def held_by_hash(key, one_in):
    return one_in > 0 and int(h(key), 16) % one_in == 0


def read_lines(path):
    """lines of a .jsonl, .jsonl.gz or .jsonl.zst file"""
    if path.endswith(".zst"):
        try:
            import zstandard
            stream = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"), read_across_frames=True)
        except ImportError:
            import pyarrow
            stream = pyarrow.input_stream(path, compression="zstd")
        return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8-sig", errors="replace")


def extract_file(path):
    """(text, title, reason-there-is-no-text or None)"""
    for p in LIBS:
        if p not in sys.path:
            sys.path.insert(0, p)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".rtf":
        from prepare_text import rtf_text
        with open(path, "rb") as f:
            return rtf_text(f.read().decode("cp1252", "replace")), "", None
    from ingest import extract
    text, title, _kind, flag = extract(path)
    return text or "", title, flag


def record_doc(r, rel, n, kind):
    """one jsonl line -> (key, title, language, licence, date, status, text, chat)"""
    meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
    pick = lambda name: r.get(name) or meta.get(name) or ""
    chat = r.get("messages") if isinstance(r.get("messages"), list) else None
    if chat is not None:
        text = "\n".join(str(m.get("content", "")) for m in chat if isinstance(m, dict))
    else:
        text = r.get("text") if isinstance(r.get("text"), str) else ""
    rid = r.get("id")
    if kind == "records" and r.get("path"):
        key = str(r["path"]) + ("#" + str(rid) if rid else "")
    elif rid:
        key = "%s#%s" % (rel, rid)
    else:
        key = "%s#L%d" % (rel, n)
    date = str(pick("date") or pick("source_date") or pick("published") or "")[:10]
    return key, str(pick("title"))[:300], str(pick("language"))[:12], str(pick("licence") or pick("license"))[:120], date, str(pick("status"))[:200], text, chat


def with_header(title, status, text, history=""):
    """law records keep their status line with the text: a repealed rule must never read as current law"""
    head = []
    if title and title[:60].lower() not in text[:400].lower():
        head.append(title)
    if status and status.lower() not in text[:400].lower():
        head.append("Status: " + status)
    if history:  # from versions.py, e.g. "state: older version, in force 2015-04-01 to 2016-04-01"
        head.append(history)
    return "\n".join(head) + "\n\n" + text if head else text


def problem_of(text, min_chars):
    body = text.strip()
    if not body:
        return "no text"
    if len(body) < min_chars:
        return "too short"
    look = LEADERS.sub(r"\1", body[:200_000])
    if len(BAD_CHARS.findall(look)) > max(3, len(look) * 0.01):
        return "garbled characters"
    if len(SYMBOLS.findall(look)) > len(look) * 0.6:
        return "mostly symbols"
    return None


def needs_licence(rel):
    return 1 if re.search(r"licen[cs]e[-_ ]needed", rel, re.I) else 0


def corpus_files(root, kind):
    tops = ["text", "text-licence-needed"] if kind == "records" else [""]
    for top in tops:
        base = os.path.join(root, top) if top else root
        for folder, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
            for name in sorted(files):
                if name.startswith((".", "_", "~$")):
                    continue
                low = name.lower()
                if kind == "records" and not low.endswith(LINE_EXT):
                    continue
                if low.endswith(LINE_EXT) or low.endswith(FILE_EXT):
                    path = os.path.join(folder, name)
                    yield os.path.relpath(path, root).replace(os.sep, "/"), path


ADDED = "+added/"  # documents attached through the page live in the corpus's own data folder, not in the source
PAGE_PICTURES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")


def prepared_doc(data, rel, path):
    """what prep.py made of this very file, or None"""
    name = hashlib.blake2b(rel.encode("utf-8", "replace"), digest_size=8).hexdigest() + ".json"
    try:
        with open(os.path.join(data, "prepared", "docs", name), encoding="utf-8") as f:
            d = json.load(f)
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return d if d.get("state") == "done" and d.get("stamp") == [st.st_size, int(st.st_mtime)] else None


def document_text(data, rel, path):
    """(text, title, reason-there-is-no-text or None), the prepared text first"""
    d = prepared_doc(data, rel, path)
    if d is None:
        return extract_file(path)
    text = d.get("text") or ""
    return text, "", None if text else "unreadable"


def every_file(c, data):
    """(rel, path, kind) of the source folder's documents and of the attached ones"""
    root = c["path"]
    added = os.path.join(data, "added")
    own = os.path.isdir(added) and os.path.isdir(root) and os.path.samefile(added, root)
    if not own:
        for rel, path in corpus_files(root, c["kind"]):
            yield rel, path, c["kind"]
    if os.path.isdir(added):
        for rel, path in corpus_files(added, "folder"):
            yield ADDED + rel, path, "folder"
    # pictures of pages count only once they have been turned into text
    roots = [("", root)] if c["kind"] == "folder" and not own and os.path.isdir(root) else []
    for prefix, base in roots + ([(ADDED, added)] if os.path.isdir(added) else []):
        for folder, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
            for name in sorted(files):
                if name.startswith((".", "_", "~$")) or not name.lower().endswith(PAGE_PICTURES):
                    continue
                path = os.path.join(folder, name)
                rel = prefix + os.path.relpath(path, base).replace(os.sep, "/")
                if prepared_doc(data, rel, path):
                    yield rel, path, "folder"


def file_path(c, rel):
    return os.path.join(c["_data"], "added", rel[len(ADDED):]) if rel.startswith(ADDED) else os.path.join(c["path"], rel)


def kind_of(c, rel):
    return "folder" if rel.startswith(ADDED) else c["kind"]


def scan_file(job):
    rel, path, kind, min_chars, data = job
    rows = []
    parts = rel.split("/")
    src = "added by you" if rel.startswith(ADDED) else "/".join(parts[:3] if kind == "records" else parts[:1]) if len(parts) > 1 else "(top folder)"
    lic = needs_licence(rel) or needs_licence(os.path.realpath(path))

    def add(key, line, title, lang, licence, date, text, problem=None):
        problem = problem or problem_of(text, min_chars)
        rows.append((key, rel, line, src, date, title, lang, licence, lic, len(text), h(" ".join(text.split()), 16) if text else "", problem))

    try:
        if path.lower().endswith(LINE_EXT):
            with read_lines(path) as f:
                for n, line in enumerate(f):
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                        assert isinstance(r, dict)
                    except (ValueError, AssertionError):
                        add("%s#L%d" % (rel, n), n, "", "", "", "", "", "unreadable line")
                        continue
                    key, title, lang, licence, date, status, text, chat = record_doc(r, rel, n, kind)
                    verdict = r.get("verdict")
                    add(key, n, title, lang, licence, date, text, "not train ready (%s)" % verdict if verdict and verdict != "ready" else None)
                    if chat is not None and rows[-1][-1] == "too short":  # a short question and answer is a whole chat row
                        rows[-1] = rows[-1][:-1] + (None,)
        else:
            text, title, flag = document_text(data, rel, path)
            add(rel, 0, title or os.path.basename(rel), "", "", "", text,
                {"needs_ocr": "scanned pages: prepare it first", "encrypted": "password protected", "unreadable": "no page could be read"}.get(flag))
    except Exception as e:  # noqa: BLE001  one bad file never stops a scan
        add(rel + "#file", 0, os.path.basename(rel), "", "", "", "", "file could not be read (%s)" % type(e).__name__)
    return rel, rows


def open_catalogue(data):
    os.makedirs(data, exist_ok=True)
    db = sqlite3.connect(os.path.join(data, "catalogue.db"), timeout=60)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS docs(key TEXT PRIMARY KEY, file TEXT, line INT, src TEXT, date TEXT, title TEXT, lang TEXT,
            licence TEXT, need_licence INT, chars INT, hash TEXT, problem TEXT, dup INT DEFAULT 0);
        CREATE INDEX IF NOT EXISTS docs_hash ON docs(hash);
        CREATE INDEX IF NOT EXISTS docs_file ON docs(file);
        CREATE TABLE IF NOT EXISTS files(file TEXT PRIMARY KEY, size INT, mtime INT);
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
    """)
    return db


def cmd_scan(c, a):
    if c["kind"] == "papers":
        return scan_papers(c, a)
    root = c["path"]
    if not os.path.isdir(root):
        raise SystemExit("the corpus folder does not exist: %s" % root)
    db = open_catalogue(a.data)
    min_chars = int(c.get("minChars") or (30 if c["kind"] == "records" else 100))  # law records can be one line long and still matter
    known = {f: (s, m) for f, s, m in db.execute("SELECT file, size, mtime FROM files")}
    rules = "%d/%d" % (CHECK_RULES, min_chars)
    was = db.execute("SELECT v FROM meta WHERE k='rules'").fetchone()
    if was and was[0] != rules:  # the checks changed: every file is judged again
        known = {}
    jobs, seen, stats = [], set(), {}
    for rel, path, kind in every_file(c, a.data):
        st = os.stat(path)
        seen.add(rel)
        stats[rel] = (st.st_size, int(st.st_mtime))
        if known.get(rel) != stats[rel]:
            jobs.append((rel, path, kind, min_chars, a.data))
    gone = [f for f, in db.execute("SELECT file FROM files") if f not in seen]
    for f in gone:
        db.execute("DELETE FROM docs WHERE file=?", (f,))
        db.execute("DELETE FROM files WHERE file=?", (f,))
    say(stage="scan", of=len(jobs), step=0, unchanged=len(seen) - len(jobs), removed=len(gone))
    workers = max(1, min(a.workers, (os.cpu_count() or 4) - 2))
    t0 = last = time.time()

    def results():
        if len(jobs) < 4 or workers == 1:
            for j in jobs:
                yield scan_file(j)
            return
        with ProcessPoolExecutor(workers, initializer=low_priority) as ex:
            for f in as_completed([ex.submit(scan_file, j) for j in jobs]):
                yield f.result()

    for i, (rel, rows) in enumerate(results(), 1):
        db.execute("DELETE FROM docs WHERE file=?", (rel,))
        db.executemany("INSERT OR REPLACE INTO docs(key,file,line,src,date,title,lang,licence,need_licence,chars,hash,problem) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (rel,) + stats[rel])
        if time.time() - last > 5 or i == len(jobs):
            db.commit()
            last = time.time()
            say(stage="scan", step=i, of=len(jobs), progress=round(95 * i / len(jobs)), seconds=round(time.time() - t0))
    db.execute("UPDATE docs SET dup=0 WHERE dup=1")
    db.execute("UPDATE docs SET dup=1 WHERE problem IS NULL AND rowid NOT IN (SELECT MIN(rowid) FROM docs WHERE problem IS NULL GROUP BY hash)")
    db.execute("INSERT OR REPLACE INTO meta VALUES('scanned', ?)", (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),))
    db.execute("INSERT OR REPLACE INTO meta VALUES('rules', ?)", (rules,))
    db.commit()
    n = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    db.close()
    return {"ok": True, "files_read": len(jobs), "files": len(seen), "documents": n}


# ---------------------------------------------------------------- papers (prepare.py's catalogue)
def papers_module(c):
    os.environ["PAPER_ROOT"] = c["path"]
    if TOOLS not in sys.path:
        sys.path.insert(0, TOOLS)
    import prepare
    return prepare


def index_progress(c):
    log = os.path.join(c["path"], "prepared", "index.log")
    if not os.path.exists(log):
        return None
    with open(log, encoding="utf-8", errors="replace") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    if not lines:
        return None
    last = lines[-1]
    m = re.search(r"index: (\d+) of (\d+) files, (\d+) papers", last)
    done = "DONE" in last or "STOPPED" in last
    return {"line": last[:300], "files_done": int(m[1]) if m else None, "files": int(m[2]) if m else None,
            "papers": int(m[3]) if m else None, "running": not done and time.time() - os.path.getmtime(log) < 20 * 60}


def scan_papers(c, a):
    """index the new downloads, then decide again what is kept (prepare.py index + merge)"""
    import subprocess
    p = index_progress(c)
    if p and p["running"]:
        raise SystemExit("an index pass is already running on this corpus (%s). Scan again when it is done." % p["line"])
    env = dict(os.environ, PAPER_ROOT=c["path"])
    for step in (["index", "--workers", str(a.workers)], ["merge"]):
        say(stage=step[0])
        r = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(TOOLS, "prepare.py")] + step, env=env)
        if r.returncode != 0:
            raise SystemExit("prepare.py %s ended with code %d" % (step[0], r.returncode))
    return {"ok": True}


# ---------------------------------------------------------------- the owner's and the run engine's lists
def read_keys(path):
    out = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        out.add(json.loads(line)["key"])
                    except (ValueError, KeyError):
                        pass
                else:
                    out.add(line)
    return out


def lists(data):
    return {n: read_keys(os.path.join(data, f)) for n, f in (("excluded", "excluded.txt"), ("trained", "trained.jsonl"), ("held", "held.txt"))}


def rebuilding(prep):
    """True while prepare.py merge is writing a new paper list. The old one must not be opened then: on Windows an open
    file cannot be replaced, so the merge would fail at its very last step, hours in."""
    tmp = os.path.join(prep, "catalogue.db.tmp")
    return os.path.exists(tmp) and time.time() - os.path.getmtime(tmp) < 12 * 3600  # older: left behind by a merge that died


def connect(c, a):
    """(db, "view" sql giving key,file,line,src,date,title,chars,hash, held) for the usable documents"""
    L = lists(a.data)
    if c["kind"] == "papers":
        path = os.path.join(c["path"], "prepared", "catalogue.db")
        if not os.path.exists(path) or rebuilding(os.path.dirname(path)):
            return None, L
        db = sqlite3.connect("file:%s?mode=ro" % path.replace("?", "%3f").replace("#", "%23").replace("\\", "/"), uri=True, timeout=60)
    else:
        if not os.path.exists(os.path.join(a.data, "catalogue.db")):
            return None, L
        db = open_catalogue(a.data)
    for name, keys in L.items():
        db.execute("CREATE TEMP TABLE t_%s(k TEXT PRIMARY KEY)" % name)
        db.executemany("INSERT OR IGNORE INTO t_%s VALUES(?)" % name, ((k,) for k in keys))
    db.create_function("by_hash", 2, lambda k, n: 1 if held_by_hash(k, n) else 0, deterministic=True)
    return db, L


def version_choice(c, a, db):
    """-> (versions.py's WHERE and args, its database, the selection, when it was made), or None when versions play no part"""
    asked = bool(a.select) or a.versions == "current"
    sel_in_corpus = (c.get("versions") or {}).get("select") is not None  # a saved choice counts even when it keeps everything
    path = os.path.join(a.data, "versions.db")
    if c["kind"] == "papers" or not (asked or sel_in_corpus):
        return None
    if not os.path.exists(path):
        raise SystemExit("this corpus chooses its documents by version and the version list has not been made: press Read again under Versions and selection (What is in it)")
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import versions
    sel = versions.selection_of(c, a.select)
    if a.versions == "current" and not a.select:  # the short form: the corpus's selection, or no copies, then current only
        sel = dict(sel, states=["current"]) if sel_in_corpus else dict(sel, states=["current"], duplicates="drop")
    where, args, _reason, _args = versions.select_sql(db, c, sel)  # the SAME function the page's numbers use
    made = sqlite3.connect(path, timeout=60)
    applied = versions.meta_get(made, "applied")
    if not applied or applied[0] != versions.rules_digest(c.get("versions") or {}):  # never cut by states that no longer hold
        raise SystemExit("the version list is being made, or the rules changed since it was: press Read again under Versions and selection (What is in it)")
    db.execute("ATTACH DATABASE ? AS v", (path,))
    behind = db.execute("SELECT COUNT(*) FROM docs p WHERE p.problem IS NULL AND p.key NOT IN (SELECT key FROM v.docs)").fetchone()[0]
    if behind:
        raise SystemExit("%d documents are not in the version list yet: press Read again under Versions and selection (What is in it), then train" % behind)
    return where, args, made, sel, {"built": versions.meta_get(made, "built"), "worked_out": versions.meta_get(made, "derived")}


def usable_sql(c, choice=None):
    """-> (FROM .. WHERE clause, key column, held expression, args)"""
    if c["kind"] == "papers":
        kinds = c.get("paperKinds") or ["full"]
        langs = c.get("languages") if c.get("languages") is not None else ["en"]
        where, args = ["p.keep=1", "p.kind IN (%s)" % ",".join("?" * len(kinds)), "p.chars>=?"], list(kinds) + [int(c.get("minChars") or 4000)]
        if langs:
            where.append("p.lang IN (%s)" % ",".join("?" * len(langs)))
            args += langs
        if c.get("fields"):
            where.append("p.field IN (%s)" % ",".join("?" * len(c["fields"])))
            args += c["fields"]
        if c.get("openLicenceOnly"):
            where.append("p.open=1")
        if c.get("cats"):  # only arXiv full texts filed under one of these categories (for example the machine learning ones)
            where.append("p.src IN ('arxivpdf','arxivtex') AND (" + " OR ".join(["(' ' || p.cats || ' ') LIKE ?"] * len(c["cats"])) + ")")
            args += ["%% %s %%" % x for x in c["cats"]]
        where.append("p.cid NOT IN (SELECT k FROM t_excluded)")
        return "papers p WHERE " + " AND ".join(where), "p.cid", "(p.split='heldout' OR p.cid IN (SELECT k FROM t_held))", args
    where = ["p.problem IS NULL", "p.key NOT IN (SELECT k FROM t_excluded)"]
    args = []
    if choice:
        where.append("p.key IN (SELECT key FROM v.docs WHERE %s)" % choice[0])
        args += choice[1]
    else:
        where.append("p.dup=0")
    if c.get("licenceNeeded", "exclude") != "include":
        where.append("p.need_licence=0")
        if needs_licence(os.path.realpath(c["path"])):
            where.append("p.file LIKE '+added/%'")
    if c.get("languages"):
        where.append("p.lang IN (%s)" % ",".join("?" * len(c["languages"])))
        args += c["languages"]
    one_in = int(c.get("heldOneIn") or (20 if c["kind"] == "folder" else 100))
    return "docs p WHERE " + " AND ".join(where), "p.key", "(by_hash(p.key, %d)=1 OR p.key IN (SELECT k FROM t_held))" % one_in, args


def cmd_status(c, a):
    out = {"ok": True, "kind": c["kind"], "path": c["path"], "exists": os.path.isdir(c["path"]), "built": False}
    if c["kind"] == "papers":
        out["index"] = index_progress(c)
        out["rebuilding"] = rebuilding(os.path.join(c["path"], "prepared"))
        rep = os.path.join(c["path"], "prepared", "report.json")
        if os.path.exists(rep):
            with open(rep, encoding="utf-8") as f:
                r = json.load(f)
            out.update(listMade=r.get("made"), total=r.get("papers_indexed"), kept=r.get("kept"), problems=[[w or "?", n] for w, n in r.get("not_kept_why", [])])
    db, L = connect(c, a)
    out["excluded"] = len(L["excluded"])
    if db is None:
        return out
    out["built"] = True
    try:
        choice = version_choice(c, a, db)
    except SystemExit as e:  # training would refuse too; the plain counts still show
        choice, out["versionsNote"] = None, str(e)
    frm, key, held, args = usable_sql(c, choice)
    row = db.execute("SELECT COUNT(*), SUM(p.chars), SUM(CASE WHEN %s THEN 1 ELSE 0 END), SUM(CASE WHEN %s THEN 0 WHEN %s IN (SELECT k FROM t_trained) THEN 1 ELSE 0 END),"
                     " SUM(CASE WHEN %s THEN 0 WHEN %s IN (SELECT k FROM t_trained) THEN 0 ELSE p.chars END) FROM %s" % (held, held, key, held, key, frm), args).fetchone()
    usable, chars, n_held, trained, waiting_chars = (x or 0 for x in row)
    out.update(usable=usable, usableChars=chars, heldBack=n_held, trained=trained, waiting=usable - n_held - trained, waitingChars=waiting_chars)
    out["bySource"] = [[s, n] for s, n in db.execute("SELECT p.src, COUNT(*) FROM %s GROUP BY p.src ORDER BY 2 DESC LIMIT 25" % frm, args)]
    if c["kind"] != "papers":
        q = lambda sql: db.execute(sql).fetchone()[0]
        out["total"] = q("SELECT COUNT(*) FROM docs")
        out["scannedAt"] = (db.execute("SELECT v FROM meta WHERE k='scanned'").fetchone() or [None])[0]
        out["licenceNeeded"] = q("SELECT COUNT(*) FROM docs WHERE need_licence=1 AND problem IS NULL")
        out["licenceNeededIncluded"] = c.get("licenceNeeded", "exclude") == "include"
        problems = [[w, n] for w, n in db.execute("SELECT problem, COUNT(*) FROM docs WHERE problem IS NOT NULL GROUP BY problem ORDER BY 2 DESC")]
        dups = q("SELECT COUNT(*) FROM docs WHERE dup=1")
        if dups and not choice:  # under a saved choice, whether copies are trained is what the choice says
            problems.append(["duplicate", dups])
        out["problems"] = problems
    held_file = os.path.join(c["path"], "reports", "native-held.jsonl")
    if c["kind"] == "records" and os.path.exists(held_file):
        why = {}
        with open(held_file, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    w = str(json.loads(line).get("held") or "?")
                except ValueError:
                    w = "?"
                why[w] = why.get(w, 0) + 1
        out["notConverted"] = sorted(why.items(), key=lambda kv: -kv[1])[:20]
        out["notConvertedTotal"] = sum(why.values())
    if c.get("pendingList") and os.path.exists(c["pendingList"]):
        n, last = 0, ""
        with open(c["pendingList"], encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    n += 1
                    m = re.search(r'"found_at":\s*"([^"]+)"', line)
                    if m and m[1] > last:
                        last = m[1]
        out["pending"] = {"documents": n, "lastFound": last}
    return out


def cmd_errors(c, a):
    db, _L = connect(c, a)
    if db is None:
        return {"ok": True, "rows": [], "note": "this corpus has not been scanned yet"}
    if c["kind"] == "papers":
        sql = "SELECT p.cid, p.src, p.line, p.title, p.why, p.chars FROM papers p WHERE p.keep=0" + (" AND p.why=?" if a.why else "") + " LIMIT ? OFFSET ?"
    else:
        base = "SELECT p.key, p.file, p.line, p.title, COALESCE(p.problem, 'duplicate'), p.chars FROM docs p WHERE "
        if a.why == "duplicate":
            sql = base + "p.dup=1 LIMIT ? OFFSET ?"
        elif a.why:
            sql = base + "p.problem=? LIMIT ? OFFSET ?"
        else:
            sql = base + "(p.problem IS NOT NULL OR p.dup=1) LIMIT ? OFFSET ?"
    args = ([a.why] if a.why and not (a.why == "duplicate" and c["kind"] != "papers") else []) + [a.limit, a.offset]
    return {"ok": True, "rows": [{"key": k, "file": f, "line": n, "title": t, "why": w, "chars": ch} for k, f, n, t, w, ch in db.execute(sql, args)]}


def read_docs(c, db, wanted_keys, history=None):
    """yield (key, record-dict ready to train on) for the wanted keys, reading each file once"""
    history = history or {}
    if not wanted_keys:
        return
    db.execute("DROP TABLE IF EXISTS t_want")
    db.execute("CREATE TEMP TABLE t_want(k TEXT PRIMARY KEY)")
    db.executemany("INSERT OR IGNORE INTO t_want VALUES(?)", ((k,) for k in wanted_keys))
    if c["kind"] == "papers":
        P = papers_module(c)
        files = db.execute("SELECT f.path, p.line, p.src, p.cid, p.title FROM papers p JOIN files f ON f.fid=p.fid WHERE %sp.keep=1 AND p.cid IN (SELECT k FROM t_want) ORDER BY f.path,p.src,p.line" % ("+" if isinstance(wanted_keys, list) and len(wanted_keys) < 20000 else ""))
        for (path, src), entries in groupby(files, lambda r: (r[0], r[2])):
            want, titles = {}, {}
            for _, line, _, cid, title in entries:
                want[line], titles[cid] = cid, title
            last = max(want)
            for ln, r in P.records(os.path.join(c["path"], path)):
                if ln in want:
                    nm = P.normalise(src, r)
                    # careful: the author block goes and real hyphens stay (only for cutting; the index keeps its own cleaning)
                    yield want[ln], {"text": P.clean(src, nm["text"], nm["t"] or titles.get(want[ln]), careful=True)}
                if ln >= last:
                    break
        return
    files = db.execute("SELECT p.file, p.line, p.key FROM docs p WHERE p.key IN (SELECT k FROM t_want) ORDER BY p.file,p.line")
    for rel, entries in groupby(files, lambda r: r[0]):
        want = {line: key for _, line, key in entries}
        path = file_path(c, rel)
        if rel.lower().endswith(LINE_EXT):
            last = max(want)
            with read_lines(path) as fh:
                for ln, line in enumerate(fh):
                    if ln in want:
                        r = json.loads(line)
                        key, title, _lang, _lic, _date, status, text, chat = record_doc(r, rel, ln, kind_of(c, rel))
                        if key != want[ln]:
                            continue
                        line_of = history.get(key, "")
                        if chat is not None:
                            yield key, {"messages": chat}
                        elif kind_of(c, rel) == "records":
                            yield key, {"text": with_header(title, status, text, line_of)}
                        else:
                            yield key, {"text": line_of + "\n\n" + text if line_of else text}
                    if ln >= last:
                        break
        else:
            text, _title, flag = document_text(c["_data"], rel, path)
            if not flag:
                line_of = history.get(want[0], "")
                yield want[0], {"text": line_of + "\n\n" + text if line_of else text}


def clip(rec, max_chars):
    if not max_chars or "text" not in rec or len(rec["text"]) <= max_chars:
        return rec
    t = rec["text"]
    at = t.rfind("\n", max_chars // 2, max_chars)  # at the end of a paragraph when there is one in the second half
    return {"text": t[:at if at > 0 else max_chars]}


def quick_sample(c, db, keys, wanted, looked_at=20000):
    """a sample of these (already shuffled) keys that costs little to read: of the first ones, those nearest the start of
    their files, a few from each file where there are files enough, so that only the top of each file is read"""
    ask = "SELECT fid, line FROM papers WHERE cid=?" if c["kind"] == "papers" else "SELECT file, line FROM docs WHERE key=?"
    found = []
    for k in keys[:looked_at]:
        row = db.execute(ask, (k,)).fetchone()
        if row:
            found.append((row[1] or 0, row[0], k))
    taken, out, spare = {}, [], []
    for _line, f, k in sorted(found, key=lambda x: x[0]):
        taken[f] = taken.get(f, 0) + 1
        (out if taken[f] <= 4 else spare).append(k)
        if len(out) >= wanted:
            break
    return (out + spare)[:wanted] or keys


def cmd_cut(c, a):
    db, L = connect(c, a)
    if db is None:
        if c["kind"] == "papers" and rebuilding(os.path.join(c["path"], "prepared")):
            raise SystemExit("the paper list is being rebuilt at the moment: try again when that is done")
        raise SystemExit("scan the corpus first: there is no list of its documents yet")
    choice = version_choice(c, a, db)
    frm, key, held, args = usable_sql(c, choice)
    # SQLite sorts on disk. RAM scales with the chosen keys, not the size of the catalogue.
    db.create_function("ranked", 2, lambda seed, k: h("%s|%s" % (seed, k)), deterministic=True)
    topic = "coalesce(nullif(p.field,''),p.src)" if c["kind"] == "papers" and a.balance == "subject" else "p.src"
    db.execute("CREATE TEMP TABLE pool AS SELECT %s k,%s held,%s topic,%s IN (SELECT k FROM t_trained) old FROM %s" %
               (key, held, topic, key, frm), args)
    db.execute("CREATE INDEX poolkey ON pool(k)")
    if a.quality or a.dedup:
        quality = os.path.join(a.data, "quality.db")
        catalog = os.path.join(c["path"], "prepared", "catalogue.db") if c["kind"] == "papers" else os.path.join(a.data, "catalogue.db")
        if not os.path.exists(quality) or os.path.getmtime(quality) < os.path.getmtime(catalog):
            raise SystemExit("Run Dataset quality again before filtering.")
        db.execute("ATTACH DATABASE ? AS audit", (quality,))
        if db.execute("SELECT 1 FROM pool WHERE k NOT IN (SELECT k FROM audit.quality) LIMIT 1").fetchone():
            raise SystemExit("The audit does not cover this selection. Run Dataset quality again.")
        db.execute("DELETE FROM pool WHERE NOT held AND k IN (SELECT k FROM audit.quality WHERE score<? OR (? AND duplicate IS NOT NULL))", (a.quality, int(a.dedup)))
    if not db.execute("SELECT 1 FROM pool WHERE held LIMIT 1").fetchone():
        fresh = db.execute("SELECT count(*) FROM pool WHERE NOT old").fetchone()[0]
        if fresh >= 5:
            extra = list(db.execute("SELECT k FROM pool WHERE NOT old ORDER BY ranked(0,k) LIMIT ?", (max(1, fresh // 20),)))
            with open(os.path.join(a.data, "held.txt"), "a", encoding="utf-8") as f:
                f.writelines(k + "\n" for k, in extra)
            L["held"].update(k for k, in extra)
            db.executemany("UPDATE pool SET held=1 WHERE k=?", extra)
    held_keys = [k for k, in db.execute("SELECT k FROM pool WHERE held ORDER BY ranked(0,k) LIMIT ?", (a.held_docs,))]
    # Keep scored documents out of later training even if the split ratio changes.
    new_holdouts = [k for k in held_keys if k not in L["held"]]
    if new_holdouts and not a.tagged:
        with open(os.path.join(a.data, "held.txt"), "a", encoding="utf-8") as holdouts:
            holdouts.writelines(json.dumps({"key": k}) + "\n" for k in new_holdouts)
    order = "ranked(?,k)"
    if a.balance != "none":
        order = "row_number() OVER (PARTITION BY topic ORDER BY ranked(?,k)), topic"
    limit = 20000 if a.sample and a.max_docs else a.max_docs or -1
    chosen = [k for k, in db.execute("SELECT k FROM pool WHERE NOT held AND (? OR NOT old) ORDER BY " + order + " LIMIT ?", (a.which == "all", a.seed, limit))]
    if a.sample and a.max_docs:
        chosen = quick_sample(c, db, chosen, a.max_docs)[:a.max_docs]
    if not chosen:
        raise SystemExit("there is nothing new to train on in this corpus")
    replay = [k for k, in db.execute("SELECT k FROM pool WHERE NOT held AND old ORDER BY ranked(?,k) LIMIT ?", (a.seed, int(len(chosen) * a.replay) if a.which == "new" else 0))]
    history = {}
    if choice and choice[3]["history"] == "tagged":
        import versions
        history = versions.tags(choice[2], chosen + replay + held_keys)
    os.makedirs(a.out, exist_ok=True)
    say(stage="cut", progress=10, new=len(chosen), replay=len(replay), held=len(held_keys))

    trainlab = a.format == "trainlab"
    files, counts = {}, {}
    licensed = set(k for (k,) in db.execute("SELECT %s FROM %s AND p.need_licence=1" % (key, frm), args)) if a.tagged and c["kind"] != "papers" else set()

    def write(name, keys, part):
        n = chars = 0
        written = []
        opener = (lambda p: gzip.open(p, "wt", encoding="utf-8")) if trainlab else (lambda p: open(p, "w", encoding="utf-8", newline="\n"))
        path = os.path.join(a.out, name)
        with opener(path + ".tmp") as out:
            for k, rec in read_docs(c, db, keys, history):
                rec = clip(rec, a.max_chars)
                if a.tagged:  # which document it is, and whether it may leave this computer
                    rec = dict(rec, id=k, licensed=k in licensed)
                if trainlab:  # the tokenizer builder and packer want an id and plain text
                    rec = {"id": k, "text": rec["text"] if "text" in rec else "\n".join(str(m.get("content", "")) for m in rec["messages"])}
                body = rec.get("text") if "text" in rec else "".join(str(m.get("content", "")) for m in rec["messages"])
                if not body or not body.strip():
                    continue
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n, chars = n + 1, chars + len(body)
                written.append(k)
        os.replace(path + ".tmp", path)
        with open(path, "rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
            files[name] = digest.hexdigest()
        counts[part] = {"docs": n, "chars": chars}
        return written

    order = chosen + replay
    random.Random(a.seed).shuffle(order)
    written = write("train-00000.jsonl.gz" if trainlab else "train.jsonl", order, "train")
    say(stage="cut", progress=80)
    write("held.jsonl.gz" if trainlab else "held.jsonl", held_keys, "held")
    if trainlab:  # the same held-back text as plain text, for comparing two models with different tokenizers
        with gzip.open(os.path.join(a.out, "held.jsonl.gz"), "rt", encoding="utf-8") as f, open(os.path.join(a.out, "held.txt"), "w", encoding="utf-8", newline="\n") as out:
            out.write("\n\n".join(json.loads(line)["text"] for line in f))
    done = set(written)
    manifest = {"corpus": c["id"], "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "which": a.which, "seed": a.seed, "max_chars": a.max_chars,
                "parts": counts, "files": files, "new_docs": sum(1 for k in chosen if k in done), "replay_docs": sum(1 for k in replay if k in done),
                "balance": a.balance, "min_quality": a.quality, "deduplicate": a.dedup,
                "held_keys": held_keys, "keys": [k for k in chosen if k in done]}
    if choice:
        manifest["select"] = choice[3]
        manifest["versions"] = choice[4]
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    if not counts["train"]["docs"]:
        raise SystemExit("none of the chosen documents could be read")
    return {"ok": True, "out": a.out, "train": counts["train"], "held": counts["held"], "new_docs": manifest["new_docs"], "replay_docs": manifest["replay_docs"]}


def cmd_export(c, a):
    """every usable document as one JSON line, ready to train on; the held-back ones go in a file of their own"""
    if c["kind"] != "folder":
        raise SystemExit("the train-ready file is made for folders of documents; the other kinds are train-ready as they are")
    db, _L = connect(c, a)
    if db is None:
        raise SystemExit("scan the corpus first: there is no list of its documents yet")
    frm, key, held, args = usable_sql(c)
    rows = db.execute("SELECT %s, %s FROM %s ORDER BY 1" % (key, held, frm), args).fetchall()
    out = os.path.join(a.data, "prepared")
    os.makedirs(out, exist_ok=True)
    counts = {}
    for part, name, keys in (("train", "train-ready.jsonl", [k for k, h_ in rows if not h_]), ("test", "test-set.jsonl", [k for k, h_ in rows if h_])):
        n = chars = 0
        path = os.path.join(out, name)
        with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            for k, rec in read_docs(c, db, keys):
                f.write(json.dumps(dict(id=k, **rec), ensure_ascii=False) + "\n")
                n += 1
                chars += len(rec["text"]) if "text" in rec else sum(len(str(m.get("content", ""))) for m in rec["messages"])
        os.replace(path + ".tmp", path)
        counts[part] = {"documents": n, "chars": chars, "file": path}
    info = dict(counts["train"], test=counts["test"]["documents"], made=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(out, "train-ready.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)
    return dict(ok=True, **info)


def cmd_show(c, a):
    db, _L = connect(c, a)
    if db is None:
        return {"ok": False, "error": "this corpus has not been scanned yet"}
    if c["kind"] == "papers":
        row = db.execute("SELECT f.path, p.line, p.src FROM papers p JOIN files f ON f.fid=p.fid WHERE p.cid=? LIMIT 1", (a.key,)).fetchone()
        if not row:
            return {"ok": False, "error": "no such document"}
        P = papers_module(c)
        for ln, r in P.records(os.path.join(c["path"], row[0])):
            if ln == row[1]:
                return {"ok": True, "key": a.key, "file": row[0], "text": P.normalise(row[2], r)["text"][:6000]}
        return {"ok": False, "error": "the line is not in the file any more"}
    row = db.execute("SELECT file, line FROM docs WHERE key=?", (a.key,)).fetchone()
    if not row:
        return {"ok": False, "error": "no such document"}
    path = file_path(c, row[0])
    if row[0].lower().endswith(LINE_EXT):
        with read_lines(path) as fh:
            for ln, line in enumerate(fh):
                if ln == row[1]:
                    try:
                        text = record_doc(json.loads(line), row[0], ln, kind_of(c, row[0]))[6]
                    except ValueError:
                        text = line
                    return {"ok": True, "key": a.key, "file": row[0], "line": ln, "text": text[:6000]}
        return {"ok": False, "error": "the line is not in the file any more"}
    text, _title, flag = document_text(a.data, row[0], path)
    return {"ok": True, "key": a.key, "file": row[0], "text": text[:6000] or "(%s)" % (flag or "no text")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("scan", "status", "errors", "show", "cut", "export", "quality"))
    ap.add_argument("--encoder", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--quality", type=int, default=0)
    ap.add_argument("--balance", choices=["none", "source", "subject"], default="none")
    ap.add_argument("--dedup", action="store_true")
    ap.add_argument("--def", dest="definition", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--which", choices=("new", "all"), default="new")
    ap.add_argument("--format", choices=("jsonl", "trainlab"), default="jsonl")
    ap.add_argument("--tagged", action="store_true", help="give each row its document id and whether it needs a licence")
    ap.add_argument("--sample", action="store_true", help="a sample that is quick to read, not the run a training would take")
    ap.add_argument("--versions", choices=("current", "all"), default="all")  # all = as before
    ap.add_argument("--select", default="")  # a selection file; wins over the corpus's "select"
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--replay", type=float, default=0.0)
    ap.add_argument("--held-docs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--why", default="")
    ap.add_argument("--key", default="")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    low_priority()
    with open(a.definition, encoding="utf-8-sig") as f:
        c = json.load(f)
    c["_data"] = a.data
    try:
        if a.command == "quality":
            sys.path.insert(0, HERE)
            from quality import audit
            say(result=audit(c, a))
            return 0
        say(result={"scan": cmd_scan, "status": cmd_status, "errors": cmd_errors, "show": cmd_show, "cut": cmd_cut, "export": cmd_export}[a.command](c, a))
        return 0
    except SystemExit as e:
        say(result={"ok": False, "error": str(e)})
        return 1
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        say(result={"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:500])})
        return 1


if __name__ == "__main__":
    sys.exit(main())
