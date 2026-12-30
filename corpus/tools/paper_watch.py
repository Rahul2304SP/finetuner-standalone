"""paper_watch.py: keeps a research-paper corpus's "live" folder up to date (PAPER_WATCH_ROOT).

Run it again at any time: it only fetches what is new since the last run.

    python -I paper_watch.py run                      all sources, one after the other
    python -I paper_watch.py run --sources arxiv      one source (arxiv, pmc, biorxiv, medrxiv)
    python -I paper_watch.py run --since 2020-01-01   reach further back (arXiv text and preprints)
    python -I paper_watch.py status                   counts, as JSON

Sources (all free, no login, no key):
    arxiv    every record from arXiv's OAI-PMH feed (title, abstract, licence), and the full
             text read out of the PDF in the public bucket gs://arxiv-dataset
    pmc      PubMed Central open-access articles: plain text + metadata from the
             pmc-oa-opendata bucket
    biorxiv  title, abstract and licence from the bioRxiv API (full text is not served to scripts)
    medrxiv  the same for medRxiv

Output: gzip JSON-lines shards, one paper per line, with the licence of each paper in the record.
A paper can appear twice (a later version): keep the highest "version" per "id".
"""
import argparse, ctypes, datetime as dt, email.utils, gzip, json, os, re, shutil, sqlite3, sys, time
import threading, xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool

import requests

ROOT = os.environ.get("PAPER_WATCH_ROOT") or "data/papers/live"
DRIVE = os.path.splitdrive(os.path.abspath(ROOT))[0] + "/"  # standalone copy: the drive the corpus is on
MIN_FREE_GB = 150            # stop fetching when the drive has less than this free
DEFAULT_SINCE = "1991-01-01"  # everything: arXiv opened in August 1991. Papers the ready-made sets hold are skipped
PMC_FLOOR = 11000000         # the daily listing starts here; the whole bucket is listed once a week
UA = {"User-Agent": "paper-corpus-fetcher/1.0"}
OAI = "https://oaipmh.arxiv.org/oai"
GCS = "https://storage.googleapis.com/arxiv-dataset/"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
RXIV = "https://api.biorxiv.org/details/"
PDF_WORKERS = 16
PDF_MAX_BYTES = 40_000_000
PDF_MAX_PAGES = 600
PDF_TIMEOUT_S = 240
NS = {"o": "http://www.openarchives.org/OAI/2.0/", "a": "http://arxiv.org/OAI/arXivRaw/"}


def now():
    return dt.datetime.now(dt.timezone.utc)


def today():
    return now().date().isoformat()


class Log:
    def __init__(self, name):
        os.makedirs(ROOT + "/logs", exist_ok=True)
        self.path = f"{ROOT}/logs/{name}.log"

    def __call__(self, *parts):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(now().strftime("%Y-%m-%d %H:%M:%SZ ") + " ".join(str(p) for p in parts) + "\n")


def low_priority():
    try:
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # below normal
    except Exception:
        pass


def take_lock(name):
    """One run per source at a time. The lock is released when the process ends."""
    import msvcrt
    os.makedirs(ROOT + "/locks", exist_ok=True)
    f = open(f"{ROOT}/locks/{name}.lock", "a+")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return None
    return f


def space_ok(log):
    free = shutil.disk_usage(DRIVE).free / 1e9
    if free < MIN_FREE_GB:
        log(f"STOP: only {free:.0f} GB free on {DRIVE}, the floor is {MIN_FREE_GB} GB")
        return False
    return True


DB_OF = {"arxiv": "state.db", "pmc": "state-pmc.db", "biorxiv": "state-rxiv.db", "medrxiv": "state-rxiv.db"}


def open_db(source="arxiv"):
    """Each feed keeps its own state file, so the feeds can run side by side."""
    os.makedirs(ROOT, exist_ok=True)
    db = sqlite3.connect(f"{ROOT}/{DB_OF[source]}", timeout=120)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS arxiv(id TEXT PRIMARY KEY, version INT, have INT DEFAULT 0,
            created TEXT, info TEXT, tries INT DEFAULT 0, next_try TEXT);
        CREATE INDEX IF NOT EXISTS arxiv_created ON arxiv(created);
        CREATE TABLE IF NOT EXISTS pmc(id INT, ver INT, ok INT DEFAULT 0, tries INT DEFAULT 0,
            PRIMARY KEY(id, ver));
        CREATE TABLE IF NOT EXISTS rxiv(key TEXT PRIMARY KEY);
    """)
    return db


def kv_get(db, k, default=None):
    r = db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
    return r[0] if r else default


def kv_set(db, k, v):
    db.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, str(v)))
    db.commit()


class Shards:
    """Writes records to gzip JSON-lines files. The database rows that say 'stored' are only
    written after the file holding those records is complete, so a crash loses nothing."""

    def __init__(self, db, folder, prefix, max_records=4000, max_bytes=300_000_000):
        self.db, self.prefix = db, prefix
        self.folder = f"{ROOT}/{folder}/{today()[:7]}"
        os.makedirs(self.folder, exist_ok=True)
        for name in os.listdir(self.folder):
            if name.startswith(prefix) and name.endswith(".part"):
                os.remove(os.path.join(self.folder, name))  # left by a crash; never marked stored
        self.max_records, self.max_bytes = max_records, max_bytes
        self.f, self.sql, self.n, self.bytes, self.total = None, [], 0, 0, 0

    def add(self, rec, sql=None):
        if self.f is None:
            stamp = now().strftime("%Y%m%dT%H%M%S")
            self.final = f"{self.folder}/{self.prefix}-{stamp}-{os.getpid()}.jsonl.gz"
            self.f = gzip.open(self.final + ".part", "wt", encoding="utf-8", compresslevel=5)
        line = json.dumps(rec, ensure_ascii=False)
        self.f.write(line + "\n")
        self.n += 1
        self.total += 1
        self.bytes += len(line)
        if sql:
            self.sql.append(sql)
        if self.n >= self.max_records or self.bytes >= self.max_bytes:
            self.commit()

    def commit(self):
        if self.f is not None:
            self.f.close()
            os.replace(self.final + ".part", self.final)
            self.f = None
        for q, p in self.sql:
            self.db.execute(q, p)
        self.db.commit()
        self.sql, self.n, self.bytes = [], 0, 0


def get(session, url, log, tries=6, **kw):
    """GET with patience: waits out 429/5xx answers and network errors."""
    wait_s = 5
    for i in range(tries):
        try:
            r = session.get(url, headers=UA, timeout=(15, 180), **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                pause = int(r.headers.get("Retry-After") or 0) if (r.headers.get("Retry-After") or "").isdigit() else 0
                time.sleep(max(pause, wait_s))
                wait_s = min(wait_s * 2, 300)
                continue
            return r
        except requests.RequestException as e:
            if i == tries - 1:
                log("network error", url[:120], repr(e)[:160])
            time.sleep(wait_s)
            wait_s = min(wait_s * 2, 300)
    return None


# ----------------------------------------------------------------------------- already held?

KEYS_DIR = os.path.join(os.path.dirname(ROOT.rstrip("/\\")), "ready-made", "_dedupe").replace("\\", "/")  # standalone: beside this corpus, wherever it is


def key_hash(s):
    import hashlib
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def norm_title(t):
    t = re.sub(r"[^a-z0-9]+", " ", str(t or "").lower()).strip()
    return t if len(t) >= 30 and t.count(" ") >= 3 else ""


def held_keys(log):
    """Returns held(key): is this paper's full text already in the ready-made sets?
    key is 'pmc:<number>', 'arxiv:<number>' or 't:<normalised title>'. The lists are written by
    dedupe.py: numbers of the PubMed Central and LaTeX-made arXiv sets, and the titles of every
    full text kept (peS2o's full texts carry no numbers, only titles)."""
    import glob
    import numpy as np
    ids = np.zeros(0, dtype=np.uint64)
    for name in ("keys-full.npy", "keys-strong.npy"):
        if os.path.exists(f"{KEYS_DIR}/{name}"):
            ids = np.load(f"{KEYS_DIR}/{name}", mmap_mode="r")
            break
    titles = np.zeros(0, dtype=np.uint64)
    merged = f"{KEYS_DIR}/keys-fulltext-titles.npy"
    parts = glob.glob(f"{KEYS_DIR}/kept-fulltext-*.npy")
    if not os.path.exists(merged) and os.path.exists(f"{KEYS_DIR}/report.json") and os.path.exists(f"{KEYS_DIR}/keys-titles.npy") and parts:
        arr = np.unique(np.concatenate([np.load(f) for f in parts + [f"{KEYS_DIR}/keys-titles.npy"]]))
        np.save(merged + ".tmp.npy", arr)
        os.replace(merged + ".tmp.npy", merged)
    if os.path.exists(merged):
        titles = np.load(merged, mmap_mode="r")
    log(f"skip list: {len(ids)} paper numbers, {len(titles)} titles")

    def held(key):
        arr = titles if key.startswith("t:") else ids
        k = key_hash(key)
        i = int(np.searchsorted(arr, np.uint64(k)))
        return i < len(arr) and int(arr[i]) == k
    return held


# ----------------------------------------------------------------------------- arXiv metadata

def walk_start(db, name, since):
    """Where a walk over dates starts. A pass that reaches further back than any finished pass is
    noted while it runs (<name>_target), so that a restart carries on after the last finished
    window. Before 23-Dec-2026 such a pass began again from `since` at every restart."""
    if since < kv_get(db, name + "_from", "9999") and kv_get(db, name + "_target") != since:
        kv_set(db, name + "_target", since)
        kv_set(db, name + "_through", since)
    return kv_get(db, name + "_through") or since


def month_windows(start, end):
    d = dt.date.fromisoformat(start)
    last = dt.date.fromisoformat(end)
    while d <= last:
        nxt = (d.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        yield d.isoformat(), min(nxt - dt.timedelta(days=1), last).isoformat()
        d = nxt


def arxiv_meta(db, log, since, after_window=None):
    s = requests.Session()
    start = walk_start(db, "arxiv_meta", since)
    out = Shards(db, "arxiv/meta", "arxiv-meta", max_records=50000)
    seen = new = 0
    for a, b in month_windows(max(start, "2005-09-01"), today()):  # the feed has no datestamp before this
        url = f"{OAI}?verb=ListRecords&metadataPrefix=arXivRaw&from={a}&until={b}"
        while url:
            r = get(s, url, log)
            if r is None or r.status_code != 200:
                log("arxiv meta: stopped at", a, "status", getattr(r, "status_code", None))
                out.commit()
                return False
            root = ET.fromstring(r.content)
            for rec in root.iterfind(".//o:record", NS):
                raw = rec.find(".//a:arXivRaw", NS)
                if raw is None:
                    continue  # deleted record
                seen += 1
                f = lambda tag: (raw.findtext("a:" + tag, default="", namespaces=NS) or "").strip()
                versions = raw.findall("a:version", NS)
                if not versions:
                    continue
                ver = len(versions)
                try:
                    created = email.utils.parsedate_to_datetime(versions[0].findtext("a:date", namespaces=NS)).date().isoformat()
                except Exception:
                    created = rec.findtext(".//o:datestamp", default="", namespaces=NS)
                aid = f("id")
                old = db.execute("SELECT version FROM arxiv WHERE id=?", (aid,)).fetchone()
                if old and old[0] >= ver:
                    continue
                new += 1
                info = {"title": " ".join(f("title").split()), "authors": " ".join(f("authors").split()),
                        "categories": f("categories"), "licence": f("license"), "doi": f("doi")}
                meta = dict(info, id=aid, version=ver, source="arxiv", created=created,
                            journal_ref=f("journal-ref"), comments=f("comments"), abstract=f("abstract"))
                out.add(meta, ("INSERT INTO arxiv(id,version,created,info) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE "
                               "SET version=excluded.version, info=excluded.info, tries=0, next_try=NULL",
                               (aid, ver, created, json.dumps(info, ensure_ascii=False))))
            tok = root.findtext(".//o:resumptionToken", default="", namespaces=NS).strip()
            url = f"{OAI}?verb=ListRecords&resumptionToken={requests.utils.quote(tok)}" if tok else None
            time.sleep(3)  # arXiv asks for no more than one request every three seconds
        out.commit()
        kv_set(db, "arxiv_meta_through", b)
        log(f"arxiv meta: {a}..{b} done, {seen} records read, {new} new or revised so far")
        if after_window:
            after_window()  # read the full text of this window before listing the next one
    if since < kv_get(db, "arxiv_meta_from", "9999"):
        kv_set(db, "arxiv_meta_from", since)
    return True


# ----------------------------------------------------------------------------- arXiv full text

def pdf_key(aid, v):
    if "/" in aid:  # old style, e.g. hep-th/9901001
        cat, num = aid.split("/", 1)
        return f"arxiv/{cat}/pdf/{num[:4]}/{num}v{v}.pdf"
    return f"arxiv/arxiv/pdf/{aid[:4]}/{aid}v{v}.pdf"


_session = None


def pdf_worker_init():
    low_priority()
    global _session
    _session = requests.Session()
    import fitz
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass


def pdf_text(job):
    """Returns (id, version found or 0, text). Runs in a worker process. A PDF that hangs the
    reader ends the worker after PDF_TIMEOUT_S; the main process then starts new workers."""
    aid, version, have = job
    import fitz
    guard = threading.Timer(PDF_TIMEOUT_S, os._exit, [3])
    guard.daemon = True
    guard.start()
    try:
        for v in range(version, max(have, version - 3), -1):
            try:
                r = _session.get(GCS + pdf_key(aid, v), headers=UA, timeout=(15, 120), stream=True)
            except requests.RequestException:
                return aid, -1, ""
            if r.status_code == 404:
                r.close()
                continue
            if r.status_code != 200:
                r.close()
                return aid, -1, ""
            if int(r.headers.get("Content-Length") or 0) > PDF_MAX_BYTES:
                r.close()
                return aid, v, ""
            try:
                data = r.content
                doc = fitz.open(stream=data, filetype="pdf")
                if doc.page_count > PDF_MAX_PAGES:
                    return aid, v, ""
                text = "\n".join(page.get_text() for page in doc).replace("\x00", "")
                doc.close()
            except Exception:
                return aid, v, ""
            return aid, v, text if len(text) >= 2000 else ""
        return aid, 0, ""
    finally:
        guard.cancel()


def arxiv_text(db, log, since, limit=0):
    floor = min(since, kv_get(db, "arxiv_text_floor", since))
    kv_set(db, "arxiv_text_floor", floor)
    todo = db.execute("SELECT id, version, have FROM arxiv WHERE have < version AND created >= ? AND tries < 8 "
                      "AND (next_try IS NULL OR next_try <= ?) ORDER BY created", (floor, today())).fetchall()
    if limit:
        todo = todo[:limit]
    held = held_keys(log)
    mine, skip = [], []
    for j in todo:
        row = db.execute("SELECT info FROM arxiv WHERE id=?", (j[0],)).fetchone()
        title = norm_title(json.loads(row[0]).get("title")) if row and row[0] else ""
        (skip if held("arxiv:" + j[0].lower()) or (title and held("t:" + title)) else mine).append(j)
    if skip:
        db.executemany("UPDATE arxiv SET have=version, tries=8 WHERE id=?", [(j[0],) for j in skip])
        db.commit()
    log(f"arxiv text: {len(mine)} papers to read (from {floor}), {len(skip)} already held in the ready-made sets")
    todo = mine
    if not todo:
        return
    out = Shards(db, "arxiv/text", "arxiv-text", max_records=3000)
    later = lambda days: (now().date() + dt.timedelta(days=days)).isoformat()
    stats = {"stored": 0, "not in bucket yet": 0, "no text": 0, "error": 0}
    it = iter(todo)
    pool = ProcessPoolExecutor(PDF_WORKERS, initializer=pdf_worker_init)
    flying = {}
    t0 = time.time()
    done_n = 0
    back = []  # jobs handed back because the workers had just been stopped by a PDF
    try:
        while True:
            broken = False
            while len(flying) < PDF_WORKERS * 4 and not broken:
                job = back.pop() if back else next(it, None)
                if job is None:
                    break
                try:
                    flying[pool.submit(pdf_text, job)] = job
                except BrokenProcessPool:  # a worker died between two rounds: before 23-Dec-2026 this ended the run
                    back.append(job)
                    broken = True
            if not flying and not broken:
                break
            finished = wait(flying, return_when=FIRST_COMPLETED)[0] if flying else set()
            for fut in finished:
                aid, version, have = flying.pop(fut)
                done_n += 1
                try:
                    _, v, text = fut.result()
                except BrokenProcessPool:
                    broken = True
                    db.execute("UPDATE arxiv SET tries=tries+1, next_try=? WHERE id=?", (later(1), aid))
                    continue
                except Exception:
                    v, text = -1, ""
                if v > 0 and text:
                    info = json.loads(db.execute("SELECT info, created FROM arxiv WHERE id=?", (aid,)).fetchone()[0])
                    created = db.execute("SELECT created FROM arxiv WHERE id=?", (aid,)).fetchone()[0]
                    rec = dict(info, id=aid, version=v, source="arxiv", created=created, text=text)
                    behind = v < version
                    out.add(rec, ("UPDATE arxiv SET have=?, tries=tries+?, next_try=? WHERE id=?",
                                  (v, int(behind), later(7) if behind else None, aid)))
                    stats["stored"] += 1
                elif v > 0:   # the PDF is there but gives no usable text (scan, too large, damaged)
                    db.execute("UPDATE arxiv SET have=?, tries=8 WHERE id=?", (v, aid))
                    stats["no text"] += 1
                elif v == 0:  # the bucket is filled about once a week: look again later
                    db.execute("UPDATE arxiv SET tries=tries+1, next_try=? WHERE id=?", (later(4), aid))
                    stats["not in bucket yet"] += 1
                else:
                    db.execute("UPDATE arxiv SET tries=tries+1, next_try=? WHERE id=?", (later(1), aid))
                    stats["error"] += 1
            if broken:
                for fut, (aid, _, _) in list(flying.items()):
                    db.execute("UPDATE arxiv SET tries=tries+1, next_try=? WHERE id=?", (later(1), aid))
                flying.clear()
                pool.shutdown(wait=False, cancel_futures=True)
                pool = ProcessPoolExecutor(PDF_WORKERS, initializer=pdf_worker_init)
                log("arxiv text: a PDF stopped a worker; workers restarted")
            if done_n % 2000 < len(finished):
                db.commit()
                rate = done_n / max(time.time() - t0, 1)
                log(f"arxiv text: {done_n}/{len(todo)} ({rate:.1f}/s) {stats}")
                if not space_ok(log):
                    break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        out.commit()
        db.commit()
    log(f"arxiv text: finished this run, {stats}")


# ----------------------------------------------------------------------------- PubMed Central

def pmc_list(p3):
    """All article versions whose number starts with the digits p3."""
    s = requests.Session()
    found, token = [], None
    while True:
        url = f"{PMC}?list-type=2&max-keys=1000&prefix=metadata/PMC{p3}"
        if token:
            url += "&continuation-token=" + requests.utils.quote(token, safe="")
        r = get(s, url, lambda *a: None)
        if r is None or r.status_code != 200:
            return p3, None
        root = ET.fromstring(r.content)
        ns = {"s": root.tag.split("}")[0].strip("{")}
        for k in root.iterfind("s:Contents/s:Key", ns):
            name = k.text.rsplit("/", 1)[1]            # PMC12345678.1.json
            parts = name[3:].split(".")
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                found.append((int(parts[0]), int(parts[1])))
        token = root.findtext("s:NextContinuationToken", default="", namespaces=ns)
        if not token:
            return p3, found


_tls = threading.local()


def pmc_fetch(job):
    pid, ver = job
    s = getattr(_tls, "s", None)
    if s is None:
        s = _tls.s = requests.Session()
    name = f"PMC{pid}.{ver}"
    try:
        m = s.get(f"{PMC}metadata/{name}.json", headers=UA, timeout=(15, 60))
        t = s.get(f"{PMC}{name}/{name}.txt", headers=UA, timeout=(15, 120))
        if m.status_code != 200 or t.status_code != 200:
            return pid, ver, None
        j = m.json()
        t.encoding = "utf-8"
        return pid, ver, {"id": "PMC%d" % pid, "version": ver, "source": "pmc", "title": j.get("title"),
                          "citation": j.get("citation"), "licence": j.get("license_code"), "doi": j.get("doi"),
                          "pmid": j.get("pmid"), "is_manuscript": j.get("is_manuscript"),
                          "is_retracted": j.get("is_retracted"), "is_historical_ocr": j.get("is_historical_ocr"),
                          "text": t.text}
    except Exception:
        return pid, ver, None


def pmc(db, log):
    top = db.execute("SELECT MAX(id) FROM pmc").fetchone()[0] or PMC_FLOOR
    listed = 0
    week_ago = (now().date() - dt.timedelta(days=7)).isoformat()
    with ThreadPoolExecutor(8) as ex:
        if (kv_get(db, "pmc_whole_listing") or "") < week_ago:
            # once a week: the whole bucket (every number starts with two digits 10..99), which
            # also finds older articles that were released late
            complete = True
            for q, found in ex.map(pmc_list, range(10, 100)):
                if found is None:
                    log("pmc: listing failed for prefix", q)
                    complete = False
                    continue
                db.executemany("INSERT OR IGNORE INTO pmc(id,ver) VALUES(?,?)", found)
                db.commit()
                listed += len(found)
            if complete:
                kv_set(db, "pmc_whole_listing", today())
        else:
            empty, p3 = 0, PMC_FLOOR // 100000
            while empty < 3 and p3 < 1000:
                batch = list(range(p3, min(p3 + 8, 1000)))
                p3 += 8
                for q, found in sorted(ex.map(pmc_list, batch)):
                    if found is None:
                        log("pmc: listing failed for prefix", q)
                        continue
                    db.executemany("INSERT OR IGNORE INTO pmc(id,ver) VALUES(?,?)", found)
                    listed += len(found)
                    empty = 0 if (found or q * 100000 <= top) else empty + 1
                db.commit()
    todo = db.execute("SELECT id, ver FROM pmc WHERE ok=0 AND tries<5 ORDER BY id").fetchall()
    held = held_keys(log)
    skip = [j for j in todo if held(f"pmc:{j[0]}")]
    if skip:
        db.executemany("UPDATE pmc SET ok=2 WHERE id=? AND ver=?", skip)
        db.commit()
        gone = set(skip)
        todo = [j for j in todo if j not in gone]
    log(f"pmc: {listed} article versions listed, {len(todo)} to fetch, {len(skip)} already held in the ready-made sets")
    out = Shards(db, "pmc/text", "pmc-text", max_records=5000)
    stored = failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(32) as ex:
        for start in range(0, len(todo), 20000):
            for pid, ver, rec in ex.map(pmc_fetch, todo[start:start + 20000]):
                if rec is None:
                    db.execute("UPDATE pmc SET tries=tries+1 WHERE id=? AND ver=?", (pid, ver))
                    failed += 1
                else:
                    out.add(rec, ("UPDATE pmc SET ok=1 WHERE id=? AND ver=?", (pid, ver)))
                    stored += 1
            out.commit()
            log(f"pmc: {stored} stored, {failed} failed of {len(todo)} ({(stored + failed) / max(time.time() - t0, 1):.0f}/s)")
            if not space_ok(log):
                break
    out.commit()
    log(f"pmc: finished this run, {stored} stored, {failed} failed")


# ----------------------------------------------------------------------------- bioRxiv / medRxiv

def rxiv(db, log, server, since):
    s = requests.Session()
    since = max(since, "2013-11-01" if server == "biorxiv" else "2019-06-01")  # when the server opened
    start = walk_start(db, server, since)
    out = Shards(db, f"{server}/abstracts", f"{server}-abstracts", max_records=20000)
    d, end, stored = dt.date.fromisoformat(start), now().date(), 0
    while d <= end:
        b = min(d + dt.timedelta(days=6), end)
        cursor = 0
        while True:
            j = None
            for attempt in range(6):  # the server sometimes times out or sends a page that is not JSON: try again
                r = get(s, f"{RXIV}{server}/{d}/{b}/{cursor}", log)
                if r is not None and r.status_code == 200:
                    try:
                        j = r.json()
                        break
                    except ValueError:
                        log(server, "bad answer at", d, cursor, "try", attempt + 1, repr(r.text[:120]))
                else:
                    log(server, "no answer at", d, cursor, "try", attempt + 1, "status", getattr(r, "status_code", None))
                time.sleep(60 * (attempt + 1))
            if j is None:
                log(server, "stopped at", d, "after 6 tries; the next run carries on from here")
                out.commit()
                return
            rows = j.get("collection") or []
            for p in rows:
                key = f"{server}:{p.get('doi')}:{p.get('version')}"
                if db.execute("SELECT 1 FROM rxiv WHERE key=?", (key,)).fetchone():
                    continue
                rec = {"id": p.get("doi"), "version": int(p.get("version") or 1), "source": server,
                       "created": p.get("date"), "title": p.get("title"), "authors": p.get("authors"),
                       "categories": p.get("category"), "licence": p.get("license"), "type": p.get("type"),
                       "published": p.get("published"), "abstract": p.get("abstract")}
                out.add(rec, ("INSERT OR IGNORE INTO rxiv(key) VALUES(?)", (key,)))
                stored += 1
            total = int((j.get("messages") or [{}])[0].get("total") or 0)
            cursor += len(rows)
            if not rows or cursor >= total:
                break
            time.sleep(0.5)
        out.commit()
        kv_set(db, server + "_through", b.isoformat())
        d = b + dt.timedelta(days=1)
        time.sleep(0.5)
    if since < kv_get(db, server + "_from", "9999"):
        kv_set(db, server + "_from", since)
    log(f"{server}: finished this run, {stored} new abstracts")


# ----------------------------------------------------------------------------- commands

def status():
    ax, pm, rx = open_db("arxiv"), open_db("pmc"), open_db("biorxiv")
    q = lambda db, sql: db.execute(sql).fetchone()[0]
    size = 0
    for base, _, files in os.walk(ROOT):
        size += sum(os.path.getsize(os.path.join(base, f)) for f in files if f.endswith(".jsonl.gz"))
    print(json.dumps({
        "arxiv_records": q(ax, "SELECT COUNT(*) FROM arxiv"),
        "arxiv_full_text_stored": q(ax, "SELECT COUNT(*) FROM arxiv WHERE have>0 AND tries<8"),
        "arxiv_still_to_read": q(ax, "SELECT COUNT(*) FROM arxiv WHERE have<version AND tries<8 AND created>=COALESCE((SELECT v FROM kv WHERE k='arxiv_text_floor'),'9999')"),
        "arxiv_metadata_through": kv_get(ax, "arxiv_meta_through"),
        "pmc_listed": q(pm, "SELECT COUNT(*) FROM pmc"), "pmc_stored": q(pm, "SELECT COUNT(*) FROM pmc WHERE ok=1"),
        "pmc_already_held": q(pm, "SELECT COUNT(*) FROM pmc WHERE ok=2"),
        "preprint_abstracts": q(rx, "SELECT COUNT(*) FROM rxiv"),
        "biorxiv_through": kv_get(rx, "biorxiv_through"), "medrxiv_through": kv_get(rx, "medrxiv_through"),
        "stored_gb": round(size / 1e9, 2), "free_gb_on_drive": round(shutil.disk_usage(DRIVE).free / 1e9),
    }, indent=1))


def run(sources, since, limit=0):
    low_priority()
    for src in sources:
        log = Log(src)
        lock = take_lock(src)
        if lock is None:
            log("another run of this source is still going; skipped")
            continue
        if not space_ok(log):
            continue
        db = open_db(src)
        log(f"start {src} (since {since})")
        try:
            if src == "arxiv" and since < "2024-08-01" and os.path.isdir(os.path.dirname(KEYS_DIR)) and not os.path.exists(KEYS_DIR + "/report.json"):  # (no ready-made sets: nothing to wait for)
                # the older papers wait until dedupe.py has finished: only then is the list of papers
                # that peS2o already holds complete, and without it they would be fetched twice
                log("arxiv: papers before August 2024 wait for the duplicate removal to finish")
                since = "2024-08-01"
            if src == "arxiv":
                arxiv_meta(db, log, since, None if limit else (lambda: arxiv_text(db, log, since)))
                arxiv_text(db, log, since, limit)
            elif src == "pmc":
                pmc(db, log)
            elif src in ("biorxiv", "medrxiv"):
                rxiv(db, log, src, since)
        except Exception as e:
            import traceback
            log("FAILED", repr(e), traceback.format_exc())
        finally:
            db.commit()
            db.close()
            lock.close()
        log(f"end {src}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "status"])
    ap.add_argument("--sources", default="arxiv,pmc,biorxiv,medrxiv")
    ap.add_argument("--since", default=DEFAULT_SINCE)
    ap.add_argument("--limit", type=int, default=0, help="arXiv: read at most this many papers (for a test)")
    a = ap.parse_args()
    if a.command == "status":
        status()
    else:
        dt.date.fromisoformat(a.since)
        run([s for s in a.sources.split(",") if s in ("arxiv", "pmc", "biorxiv", "medrxiv")], a.since, a.limit)
