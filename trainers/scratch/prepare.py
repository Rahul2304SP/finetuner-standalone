"""Cut a dated dataset out of the paper corpus: a training part and a strictly later held-back part.

    python -I prepare.py --out <dir> --recipe <recipe.json>
    python -I prepare.py --out <dir> --sources live-arxiv --train-from 2024-08-01 --train-to 2024-10-01 \\
                         --held-from 2024-10-01 --held-to 2024-11-01 [--max-train-docs N] [--max-held-docs N]

A flag overrides the same field of the recipe file. Date ranges are half open: from <= created < to.
Sources: live-arxiv, live-pmc, arxiv-latex, pubmed, pes2o-full.
Output: train-00000.jsonl.gz ..., held.jsonl.gz (rows {"id","source","created","text"}) and manifest.json.
Corpus text is data only: it is filtered and copied, never run or followed.

Two passes, both file by file in several processes, so no source is ever held in memory:
pass 1 notes each usable record (key, date, length, line) in a small SQLite file; the pick is made there
(a fixed hash order per id and seed); pass 2 copies the picked lines.
"""
import argparse
import glob
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

CORPUS = os.environ.get("TRAINLAB_CORPUS") or "data/papers"
# name -> (file pattern under the corpus root, id namespace, preference when two sources hold one paper)
SOURCES = {
    "pubmed": ("ready-made/pubmed_filtered/*.json.gz", "pmc", 4),
    "arxiv-latex": ("ready-made/arxiv_papers_filtered/*.json.gz", "arxiv", 3),
    "live-arxiv": ("live/arxiv/text/*/*.jsonl.gz", "arxiv", 2),
    "live-pmc": ("live/pmc/text/*/*.jsonl.gz", "pmc", 2),
    "pes2o-full": ("ready-made/peS2o/data/v3/*.zst", "s2", 1),
}
SHARD_CHARS = 200_000_000
PARTS = ("train", "held")

STAMP = re.compile(r"^arXiv:\S+\s+\[[^\]]+\]\s+\d{1,2} \w{3} \d{4}\s*$")
REFS = re.compile(r"^\s*(\d+\.?\s+)?(references|bibliography|references and notes)\s*$", re.I)
DATE = re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})")
CREATED_RAW = re.compile(rb'"created":\s*"(\d{4})-(\d{1,2})-(\d{1,2})')
PMC_YEAR = re.compile(r"(?:^|\.\s+)((?:19|20)\d\d)(?=[\s;:]|$)")


def clean(text):
    """The light cleaning of make_slice.py: the arXiv stamp, bare page numbers and the reference list go."""
    lines = text.replace("\r", "").split("\n")
    lines = [l for l in lines if not STAMP.match(l)]
    cut = None
    for i in range(len(lines) - 1, int(len(lines) * 0.4), -1):  # the last "References" heading in the back 60%
        if REFS.match(lines[i]):
            cut = i
            break
    if cut is not None:
        lines = lines[:cut]
    out = []
    for l in lines:
        s = l.strip()
        if s.isdigit() and len(s) <= 3:  # a page number on its own line
            continue
        out.append(l.rstrip())
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def rank(seed, key):
    """A fixed pseudo-random order per paper, so the same settings always pick the same papers."""
    return hashlib.blake2b(("%s:%s" % (seed, key)).encode("utf-8", "replace"), digest_size=8).digest()


def lines_of(source, path):
    """The raw lines of one corpus file, streamed. peS2o is zstandard, read with pyarrow."""
    if source != "pes2o-full":
        with gzip.open(path, "rb") as f:
            yield from io.BufferedReader(f, 1 << 20)  # a large buffer: about a quarter faster on long lines
        return
    import pyarrow

    with pyarrow.input_stream(path, compression="zstd") as f:
        rest = b""
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            pieces = (rest + block).split(b"\n")
            rest = pieces.pop()
            yield from pieces
        if rest:
            yield rest


def is_open(licence):
    low = str(licence or "").strip().lower()
    return "creativecommons" in low or "creative commons" in low or "public domain" in low or low.startswith(("cc ", "cc-", "cc0"))


def metadata_of(record):
    m = record.get("metadata")
    if isinstance(m, str):
        try:
            m = json.loads(m)
        except ValueError:
            return {}
    return m if isinstance(m, dict) else {}


def date_range(source, record):
    """(lowest, highest) possible creation date, or None. PMC gives only a year, so it spans the whole year."""
    if source == "live-pmc":
        m = PMC_YEAR.search(str(record.get("citation") or ""))
        return (m.group(1) + "-01-01", m.group(1) + "-12-31") if m else None
    m = DATE.match(str(record.get("created") or ""))
    if not m or not (1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31):
        return None
    day = "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
    return day, day


def part_of(recipe, lo, hi):
    if recipe["train_from"] <= lo and hi < recipe["train_to"]:
        return 0
    if recipe["held_from"] <= lo and hi < recipe["held_to"]:
        return 1
    return None


def may_be_in_range(recipe, line):
    """A cheap look at the raw line, so most out-of-range records are never parsed."""
    found = CREATED_RAW.findall(line)
    if not found:
        return True
    return any(part_of(recipe, d, d) is not None
               for d in ("%s-%02d-%02d" % (y.decode(), int(m), int(day)) for y, m, day in found))


def usable(source, record, recipe):
    """(part, lo, hi, cleaned text) for a record the recipe wants, else None."""
    if source == "live-pmc" and record.get("is_historical_ocr"):
        return None
    span = date_range(source, record)
    if not span:
        return None
    part = part_of(recipe, *span)
    if part is None:
        return None
    if recipe["categories"]:
        if source == "live-arxiv":
            first = str(record.get("categories") or "").split(" ")[0]
            if not any(first.startswith(c) for c in recipe["categories"]):
                return None
        elif source == "arxiv-latex":  # no categories in this set: it cannot be filtered, so it is left out
            return None
    if recipe["open_licence_only"]:
        meta = metadata_of(record)
        if not is_open(record.get("licence") or meta.get("license") or meta.get("licence")):
            return None
    text = record.get("text")
    if not isinstance(text, str) or not record.get("id"):
        return None
    body = clean(text)
    if not body or len(body) < recipe["min_chars"] or len(body) > recipe["max_chars"]:
        return None
    return part, span[0], span[1], body


def scan_file(job):
    """Pass 1 over one file."""
    index, source, path, recipe = job
    namespace = SOURCES[source][1]
    rows, seen, bad, error = [], 0, 0, None
    try:
        for number, line in enumerate(lines_of(source, path)):
            seen += 1
            if source != "live-pmc" and not may_be_in_range(recipe, line):
                continue
            try:
                record = json.loads(line)
                got = usable(source, record, recipe)
                if got:
                    part, lo, hi, body = got
                    key = "%s:%s" % (namespace, record["id"])
                    rows.append((key, int(record.get("version") or 1), part, lo, hi, len(body), number))
            except (ValueError, TypeError, AttributeError, KeyError):
                bad += 1
    except (OSError, EOFError) as e:
        error = "%s: %s" % (type(e).__name__, str(e)[:200])
    except Exception as e:  # noqa: BLE001 - pyarrow raises its own types; one bad file must not be silent
        error = "%s: %s" % (type(e).__name__, str(e)[:200])
    return index, rows, seen, bad, error


class PartWriter:
    """Gzip pieces of at most SHARD_CHARS characters of text each."""

    def __init__(self, folder, stem):
        self.folder, self.stem, self.pieces, self.raw, self.gz = folder, stem, [], None, None

    def write(self, data, chars):
        if self.gz and self.pieces[-1]["chars"] + chars > SHARD_CHARS:
            self.close()
        if not self.gz:
            path = os.path.join(self.folder, "%s-%03d.gz" % (self.stem, len(self.pieces)))
            self.raw = open(path, "wb")
            self.gz = gzip.GzipFile(filename="", mode="wb", fileobj=self.raw, compresslevel=4, mtime=0)
            self.pieces.append({"path": path, "chars": 0, "docs": 0})
        self.gz.write(data)
        self.pieces[-1]["chars"] += chars
        self.pieces[-1]["docs"] += 1

    def close(self):
        if self.gz:
            self.gz.close()
            self.raw.close()
            self.gz = self.raw = None


def copy_file(job):
    """Pass 2 over one file: write out the picked lines."""
    index, source, path, recipe, wanted, tmp = job  # wanted: line number -> (part, key)
    writers = {p: PartWriter(tmp, "%s-%06d" % (PARTS[p], index)) for p in (0, 1)}
    done, last = [], max(wanted)
    for number, line in enumerate(lines_of(source, path)):
        if number in wanted:
            part, key = wanted[number]
            record = json.loads(line)
            if "%s:%s" % (SOURCES[source][1], record["id"]) != key:
                raise RuntimeError("%s changed while it was being read" % os.path.basename(path))
            span = date_range(source, record)
            body = clean(record["text"])
            created = span[0][:4] if source == "live-pmc" else span[0]
            row = json.dumps({"id": str(record["id"]), "source": source, "created": created, "text": body},
                             ensure_ascii=False) + "\n"
            writers[part].write(row.encode("utf-8", "replace"), len(body))
            done.append((part, key, source, span[0], span[1], len(body)))
        if number >= last:
            break
    for w in writers.values():
        w.close()
    if len(done) != len(wanted):
        raise RuntimeError("%s: %d of %d picked records were found" % (os.path.basename(path), len(done), len(wanted)))
    return index, {p: writers[p].pieces for p in (0, 1)}, done


def pool_map(function, jobs, workers):
    """Results in job order, so the output does not depend on which process finished first."""
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield function(job)
        return
    with multiprocessing.Pool(min(workers, len(jobs))) as pool:
        yield from pool.imap(function, jobs, chunksize=1)


def list_files(root, source):
    return sorted(p.replace("\\", "/") for p in glob.glob(glob.escape(root) + "/" + SOURCES[source][0]))


def first_record_is_s2orc(path):
    for line in lines_of("pes2o-full", path):
        return str(json.loads(line).get("source") or "").endswith("s2orc")
    return False


def load_recipe(a):
    recipe = common.read_json(a.recipe) if a.recipe else {}
    fields = {"sources": None, "train_from": None, "train_to": None, "held_from": None, "held_to": None,
              "max_train_docs": None, "max_held_docs": None, "max_train_chars": None, "categories": [],
              "open_licence_only": False, "min_chars": 8000, "max_chars": 200000, "seed": 13}
    unknown = sorted(set(recipe) - set(fields))
    if unknown:
        raise common.Fail("unknown recipe field(s): %s" % ", ".join(unknown), 2)
    out = {}
    for name, default in fields.items():
        flag = getattr(a, name)
        out[name] = flag if flag is not None else recipe.get(name, default)
    for name in ("sources", "categories"):
        if isinstance(out[name], str):
            out[name] = [x.strip() for x in out[name].split(",") if x.strip()]
    out["categories"] = out["categories"] or []
    if not out["sources"]:
        raise common.Fail("no sources named", 2)
    wrong = [s for s in out["sources"] if s not in SOURCES]
    if wrong:
        raise common.Fail("unknown source(s): %s; known: %s" % (", ".join(wrong), ", ".join(SOURCES)), 2)
    for name in ("train_from", "train_to", "held_from", "held_to"):
        if not out[name] or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(out[name])):
            raise common.Fail("%s must be a date like 2024-08-01" % name, 2)
    if not out["train_from"] < out["train_to"] <= out["held_from"] < out["held_to"]:
        raise common.Fail("dates must run: train_from < train_to <= held_from < held_to", 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe")
    ap.add_argument("--sources", help="comma list: " + ", ".join(SOURCES))
    for name in ("train-from", "train-to", "held-from", "held-to"):
        ap.add_argument("--" + name)
    for name in ("max-train-docs", "max-held-docs", "max-train-chars", "min-chars", "max-chars", "seed"):
        ap.add_argument("--" + name, type=int)
    ap.add_argument("--categories", help="comma list of prefixes of the first arXiv category, e.g. cs.,stat.ML")
    ap.add_argument("--open-licence-only", action="store_true", default=None, help="Creative Commons / public domain only")
    ap.add_argument("--workers", type=int, default=common.default_workers())
    ap.add_argument("--corpus-root", default=CORPUS)
    ap.add_argument("--dry-run", action="store_true", help="list the files that would be read; read none of them")
    a = ap.parse_args()
    recipe = load_recipe(a)
    root = a.corpus_root.rstrip("/\\")
    files = [(s, p) for s in recipe["sources"] for p in list_files(root, s)]
    missing = [s for s in recipe["sources"] if not any(f[0] == s for f in files)]
    if missing:
        raise common.Fail("no files found for: %s (under %s)" % (", ".join(missing), root))
    warnings = []
    if recipe["categories"] and "arxiv-latex" in recipe["sources"]:
        warnings.append("arxiv-latex records carry no category: all of them are left out while categories is set")

    if a.dry_run:
        listed = {s: [p[len(root) + 1:] for x, p in files if x == s] for s in recipe["sources"]}
        for names in listed.values():
            for name in names:
                print(name)
        if "pes2o-full" in listed:
            warnings.append("peS2o: a real run reads the first record of each file and keeps only the s2orc files")
        return {"dry_run": True, "files_read": 0, "files": {s: len(v) for s, v in listed.items()},
                "file_names": listed, "warnings": warnings}

    if "pes2o-full" in recipe["sources"]:
        files = [(s, p) for s, p in files if s != "pes2o-full" or first_record_is_s2orc(p)]
        if not any(s == "pes2o-full" for s, _ in files):
            raise common.Fail("no peS2o file starts with an s2orc record")

    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    # only files this program writes are removed
    for old in glob.glob(glob.escape(a.out) + "/train-[0-9]*.jsonl.gz") + [
            os.path.join(a.out, "held.jsonl.gz"), os.path.join(a.out, "manifest.json")]:
        if os.path.exists(old):
            os.remove(old)

    db = sqlite3.connect(os.path.join(tmp, "index.db"))
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE cand(key TEXT PRIMARY KEY, prio INT, version INT, part INT, lo TEXT, hi TEXT,"
               " chars INT, file INT, line INT, rank BLOB)")
    upsert = ("INSERT INTO cand VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET prio=excluded.prio,"
              " version=excluded.version, part=excluded.part, lo=excluded.lo, hi=excluded.hi, chars=excluded.chars,"
              " file=excluded.file, line=excluded.line WHERE (excluded.prio, excluded.version) > (cand.prio, cand.version)")
    seen = {s: 0 for s in recipe["sources"]}
    unreadable, bad_records = [], 0
    jobs = [(i, s, p, recipe) for i, (s, p) in enumerate(files)]
    common.note("pass 1: %d files, %d processes" % (len(jobs), a.workers))
    for n, (index, rows, count, bad, error) in enumerate(pool_map(scan_file, jobs, a.workers), 1):
        source, path = files[index]
        seen[source] += count
        bad_records += bad
        if error:
            unreadable.append({"file": path, "error": error})
            common.note("could not read all of %s (%s)" % (os.path.basename(path), error))
        prio = SOURCES[source][2]
        db.executemany(upsert, ((k, prio, v, part, lo, hi, chars, index, line, rank(recipe["seed"], k))
                                for k, v, part, lo, hi, chars, line in rows))
        if n % 25 == 0:
            common.note("pass 1: %d/%d files" % (n, len(jobs)))
    db.commit()

    # the pick: hash order, so it is spread over the date range and repeatable from the seed
    db.execute("CREATE INDEX cand_order ON cand(part, rank)")
    picked = {0: [], 1: []}
    candidates = {}
    for part, max_docs, budget in ((0, recipe["max_train_docs"], recipe["max_train_chars"]),
                                   (1, recipe["max_held_docs"], None)):
        candidates[PARTS[part]] = db.execute("SELECT COUNT(*) FROM cand WHERE part=?", (part,)).fetchone()[0]
        total = 0
        for row in db.execute("SELECT key, file, line, chars FROM cand WHERE part=? ORDER BY rank, key", (part,)):
            if max_docs is not None and len(picked[part]) >= max_docs:
                break
            if budget is not None and total >= budget:
                break
            picked[part].append(row[:3])
            total += row[3]
    db.close()
    chosen = {"train": picked[0], "held": picked[1]}
    wanted = {}
    jobs = []
    for part, name in enumerate(PARTS):
        for key, index, line in chosen[name]:
            wanted.setdefault(index, {}).setdefault(line, (part, key))
    # a line picked for both parts (it never should be) is copied a second time, so that the check below sees it
    again = {}
    for part, name in enumerate(PARTS):
        for key, index, line in chosen[name]:
            if wanted[index][line][0] != part:
                again.setdefault(index, {})[line] = (part, key)
    for extra, table in enumerate((wanted, again)):
        for index in sorted(table):
            source, path = files[index]
            jobs.append((extra * len(files) + index, source, path, recipe, table[index], tmp))

    pieces = {0: [], 1: []}
    written = []
    common.note("pass 2: %d files hold the %d picked documents" % (len(jobs), len(picked[0]) + len(picked[1])))
    for _index, made, done in pool_map(copy_file, jobs, a.workers):
        for p in (0, 1):
            pieces[p].extend(made[p])
        written.extend(done)

    # gzip streams joined end to end are one valid gzip file, so the pieces are only copied
    groups, size = [], 0
    for piece in pieces[0]:
        if not groups or size + piece["chars"] > SHARD_CHARS:
            groups.append([])
            size = 0
        groups[-1].append(piece["path"])
        size += piece["chars"]
    outputs = [("train-%05d.jsonl.gz" % i, g) for i, g in enumerate(groups)]
    outputs.append(("held.jsonl.gz", [p["path"] for p in pieces[1]]))
    hashes = {}
    for name, parts_list in outputs:
        path = os.path.join(a.out, name)
        with open(path + ".tmp", "wb") as out:
            if not parts_list:
                out.write(gzip.compress(b"", mtime=0))
            for piece_path in parts_list:
                with open(piece_path, "rb") as f:
                    shutil.copyfileobj(f, out)
        common.replace(path + ".tmp", path)
        hashes[name] = common.sha256_file(path)
    shutil.rmtree(tmp, ignore_errors=True)

    keys = {p: {w[1] for w in written if w[0] == p} for p in (0, 1)}
    overlap = sorted(keys[0] & keys[1])
    latest_train = max((w[4] for w in written if w[0] == 0), default=None)
    earliest_held = min((w[3] for w in written if w[0] == 1), default=None)
    checks = {"no_id_in_both_parts": not overlap,
              "train_before_held": bool(latest_train and earliest_held and latest_train < earliest_held)}

    def totals(rows):
        return {"docs": len(rows), "chars": sum(r[5] for r in rows),
                "date_min": min((r[3] for r in rows), default=None), "date_max": max((r[4] for r in rows), default=None)}

    summary = {name: totals([w for w in written if w[0] == p]) for p, name in enumerate(PARTS)}
    manifest = {
        "recipe": recipe, "corpus_root": root,
        "parts": summary,
        "sources": {s: {"files": sum(1 for x, _ in files if x == s), "records_seen": seen[s],
                        **{name: totals([w for w in written if w[0] == p and w[2] == s]) for p, name in enumerate(PARTS)}}
                    for s in recipe["sources"]},
        "candidates": candidates, "latest_train_date": latest_train, "earliest_held_date": earliest_held,
        "checks": checks, "ids_in_both_parts": overlap[:50], "bad_records": bad_records,
        "unreadable_files": unreadable, "warnings": warnings, "files": hashes,
    }
    common.write_json(os.path.join(a.out, "manifest.json"), manifest)
    result = {"out": a.out, "train": summary["train"], "held": summary["held"], "candidates": candidates,
              "checks": checks, "unreadable_files": len(unreadable), "warnings": warnings}
    if not all(checks.values()):
        result["_exit"] = 1
        result["error"] = "a dataset check failed (an empty part fails the date check)"
    return result


if __name__ == "__main__":
    common.run_main("prepare", main)
