"""insights.py: what is in a corpus, looked at before anything is trained on it.

  python -I insights.py --def corpus.json --data DIR [--sample 40]

A research paper set is worked out by corpus/tools/prepare.py, which writes <corpus folder>/prepared/insights.json.
Every other kind is worked out here from the corpus's own list (data/corpora/<id>/catalogue.db) and written to
<data>/insights.json in the same shape, so one page can show both. The documents are only read, never changed.
The last line printed is {"result": ...}.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
import catalogue  # noqa: E402
import prepare  # noqa: E402  (its speed reference and year groups, so both kinds of corpus are counted alike)

R_YEAR = re.compile(r"(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)")
R_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
R_LETTER = re.compile(r"[^\W\d_]")
R_HYPHEN = re.compile(r"[a-z]-\n[a-z]")
R_OPEN = re.compile(r"cc0|cc[ -]?by|public domain|open government licen|not protected|gratis hergebruik|\bmit\b|apache", re.I)
R_CLOSED = re.compile(r"by[ -]n[cd]|non[ -]?commercial|no[ -]?deriv", re.I)
MEANS = {"duplicate": "the same text as another document (one copy is kept)", "too short": "too little text to learn from",
         "scanned pages: prepare it first": "pictures of pages: run Prepare on the corpus page", "password protected": "cannot be opened",
         "no page could be read": "no text came out of it", "unreadable line": "a line of the file is damaged", "no text": "empty",
         "garbled characters": "the letters came out damaged", "mostly symbols": "mostly symbols, not words"}
LENGTHS = [("under 1,000", 0, 1000), ("1,000 to 4,000", 1000, 4000), ("4,000 to 16,000", 4000, 16000),
           ("16,000 to 64,000", 16000, 64000), ("over 64,000", 64000, None)]


def say(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def papers(c, a):
    """the research paper set: prepare.py does the counting and keeps the file beside the catalogue it was made from"""
    prep = os.path.join(c["path"], "prepared")
    if not os.path.exists(os.path.join(prep, "catalogue.db")):
        raise SystemExit("the paper list has not been made yet: press Update the paper list on the corpus page")
    if catalogue.rebuilding(prep):
        raise SystemExit("the paper list is being rebuilt at the moment: try again when that is done")
    say(stage="insights", progress=5)
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(HERE, "tools", "prepare.py"), "--root", c["path"], "insights", "--sample", str(a.sample)])
    if r.returncode != 0:
        raise SystemExit("prepare.py insights ended with code %d" % r.returncode)
    return {"ok": True, "out": os.path.join(prep, "insights.json")}


def licence_kind(text):
    """'open' (reuse in a sold model is named as allowed), 'open, to be confirmed', or 'not stated or restricted'"""
    if not text or R_CLOSED.search(text) or not R_OPEN.search(text):
        return "not stated or restricted"
    return "open, to be confirmed" if "confirm" in text.lower() else "open"


def sample_keys(db, frm, key, args, src, want, rnd):
    """about `want` documents of one source, from a few of its files (a file is read once, from its start)"""
    files = [r[0] for r in db.execute("SELECT DISTINCT p.file FROM %s AND p.src=?" % frm, args + [src])]
    rnd.shuffle(files)
    keys = []
    for f in files:
        rows = db.execute("SELECT %s FROM %s AND p.src=? AND p.file=? AND p.line<300 ORDER BY p.line LIMIT ?" % (key, frm), args + [src, f, max(10, want // 3)])
        keys += [r[0] for r in rows]
        if len(keys) >= want:
            break
    return keys[:want]


def text_check(c, db, frm, key, args, sources, want, seed=13):
    rnd, out = random.Random(seed), []
    for i, src in enumerate(sources):
        got = []
        try:
            for _k, rec in catalogue.read_docs(c, db, sample_keys(db, frm, key, args, src, want, rnd)):
                t = rec["text"] if "text" in rec else "\n".join(str(m.get("content", "")) for m in rec["messages"])
                lines = [l for l in t.split("\n") if l.strip()]
                got.append({"chars": len(t), "email_top": bool(R_EMAIL.search(t[:3000])), "hyphen": len(R_HYPHEN.findall(t)),
                            "bad": len(catalogue.BAD_CHARS.findall(t)), "short": sum(1 for l in lines if len(l.strip()) <= 12),
                            "symbol": sum(1 for l in lines if len(l.strip()) > 12 and len(R_LETTER.findall(l)) < 0.5 * len(l.replace(" ", ""))),
                            "lines": len(lines)})
        except Exception as e:  # noqa: BLE001  one unreadable file must not stop the report
            out.append({"source": src, "error": "%s: %s" % (type(e).__name__, str(e)[:200])})
        say(stage="insights", progress=20 + round(70 * (i + 1) / max(1, len(sources))))
        if not got:
            continue
        n, ch, ls = len(got), sum(g["chars"] for g in got), sum(g["lines"] for g in got)
        out.append({"source": src, "sampled": n, "median_chars": sorted(g["chars"] for g in got)[n // 2],
                    "email_near_top_left_pct": round(100.0 * sum(g["email_top"] for g in got) / n, 1),
                    "hyphen_breaks_left_per_10k_chars": round(1e4 * sum(g["hyphen"] for g in got) / max(1, ch), 2),
                    "damaged_characters_per_10k_chars": round(1e4 * sum(g["bad"] for g in got) / max(1, ch), 2),
                    "very_short_lines_pct": round(100.0 * sum(g["short"] for g in got) / max(1, ls), 1),
                    "mostly_symbol_lines_pct": round(100.0 * sum(g["symbol"] for g in got) / max(1, ls), 1)})
    return out


def share(n, of):
    return round(100.0 * n / max(1, of))


def verdict(out, noun):
    """what is good and what is not, in words, from the figures above"""
    good, flaws = [], []
    total = max(1, out["totals"]["full_papers"])
    read = [s for s in out["text_check"]["by_source"] if "error" not in s]
    for s in out["text_check"]["by_source"]:
        if "error" in s:
            flaws.append("%s: a file could not be read for the sample (%s)." % (s["source"], s["error"]))
    for key, limit, words in [("mostly_symbol_lines_pct", 8, "%s %% of the lines are mostly symbols or numbers (tables and forms)"),
                              ("very_short_lines_pct", 10, "%s %% of the lines are very short (headings, lists and table pieces)"),
                              ("email_near_top_left_pct", 5, "an e-mail address is near the top of %s %% of the sampled documents"),
                              ("damaged_characters_per_10k_chars", 5, "%s characters in every 10,000 are damaged"),
                              ("hyphen_breaks_left_per_10k_chars", 2, "%s words in every 10,000 characters are still split at a line end")]:
        worst = sorted((s for s in read if s[key] > limit), key=lambda s: -s[key])
        if worst:
            more = " The same in %d more sources." % (len(worst) - 3) if len(worst) > 3 else ""
            flaws.append("; ".join("%s: %s" % (s["source"], words % s[key]) for s in worst[:3]) + "." + more)
    if read and not flaws:
        good.append("The sampled text reads cleanly: no source showed much debris, damage or split words.")
    left = sum(x["papers"] for x in out["set_aside"])
    if left:
        good.append("%s documents that are damaged, doubled or empty are already left out." % format(left, ","))
    dated = sum(y["papers"] for y in out["by_year"] if y["year"] not in ("no date", "impossible date"))
    if dated < 0.5 * total:
        undated = share(total - dated, total)
        flaws.append("%s of the %s carry no date in the corpus list, so a model cannot learn from the date which text is newer." % ("Almost all" if undated >= 99 else "%d %%" % undated, noun))
    else:
        recent = sum(y["papers"] for y in out["by_year"] if y["year"].isdigit() and int(y["year"]) >= 2020)
        good.append("%d %% of the %s are from 2020 or later." % (share(recent, total), noun))
    top = out["by_field"][0] if len(out["by_field"]) > 1 else None
    if top and top["chars"] > 0.4 * max(1, out["totals"]["full_paper_chars"]):
        flaws.append("The mix is lopsided: %d %% of the text is from %s." % (share(top["chars"], out["totals"]["full_paper_chars"]), top["field"]))
    kinds = {}
    for l in out["by_licence"]:
        kinds[licence_kind(l["licence"])] = kinds.get(licence_kind(l["licence"]), 0) + l["papers"]
    if kinds.get("not stated or restricted"):
        flaws.append("%d %% of the %s state no licence that allows reuse in a model that is sold." % (share(kinds["not stated or restricted"], total), noun))
    if kinds.get("open, to be confirmed"):
        flaws.append("%d %% have an open licence that still needs to be confirmed." % share(kinds["open, to be confirmed"], total))
    if kinds.get("open", 0) > 0.8 * total:
        good.append("%d %% carry a licence that allows reuse in a model that is sold." % share(kinds["open"], total))
    return good, flaws


def documents(c, a):
    db, _L = catalogue.connect(c, a)
    if db is None:
        raise SystemExit("read the documents first: there is no list of them yet")
    frm, key, held, args = catalogue.usable_sql(c)
    q = lambda sql, extra=(): db.execute(sql, args + list(extra)).fetchall()
    n, chars, n_held = q("SELECT COUNT(*), SUM(p.chars), SUM(CASE WHEN %s THEN 1 ELSE 0 END) FROM %s" % (held, frm))[0]
    n, chars, n_held = n or 0, chars or 0, n_held or 0
    if not n:
        raise SystemExit("there is no usable document in this corpus yet")
    say(stage="insights", progress=10)
    indexed = dict(db.execute("SELECT src, COUNT(*) FROM docs GROUP BY src"))
    sources = [(s, k, ch or 0) for s, k, ch in q("SELECT p.src, COUNT(*), SUM(p.chars) FROM %s GROUP BY p.src ORDER BY 2 DESC" % frm)]
    # a converted records set is laid out as text/<country>/<source>; any other corpus by its top folder
    field_name, fields = "Folder", {}
    if c["kind"] == "records":
        field_name = "Country"
    for s, k, ch in sources:
        f = s.split("/")[1] if c["kind"] == "records" and s.count("/") >= 1 else s
        row = fields.setdefault(f, [0, 0])
        row[0], row[1] = row[0] + k, row[1] + ch
    say(stage="insights", progress=13)
    years = {}
    for date, k in q("SELECT substr(p.date, 1, 40), COUNT(*) FROM %s GROUP BY 1" % frm):
        m = R_YEAR.search(date or "")
        y = prepare.year_bucket(m.group(1) if m else "")
        years[y] = years.get(y, 0) + k
    say(stage="insights", progress=15)
    lengths = []
    for name, low, high in LENGTHS:
        k = q("SELECT COUNT(*) FROM %s AND p.chars>=? %s" % (frm, "AND p.chars<?" if high else ""), [low] + ([high] if high else []))[0][0]
        lengths.append({"chars": name, "papers": k})
        say(stage="insights", progress=15 + len(lengths))
    median = q("SELECT p.chars FROM %s ORDER BY p.chars LIMIT 1 OFFSET ?" % frm, [n // 2])[0][0]
    problems = [[w, k] for w, k in db.execute("SELECT problem, COUNT(*) FROM docs WHERE problem IS NOT NULL GROUP BY problem ORDER BY 2 DESC")]
    dups = db.execute("SELECT COUNT(*) FROM docs WHERE dup=1").fetchone()[0]
    if dups:
        problems.append(["duplicate", dups])
    out = {"what": "corpus insights", "schema": 1, "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "corpus": c.get("name") or c["id"], "root": c["path"],
           "totals": {"records_indexed": sum(indexed.values()), "records_kept": n, "full_papers": n, "full_paper_chars": chars,
                      "full_paper_tokens_estimate": chars // 4, "held_back_full_papers": n_held, "median_chars": median},
           "field_name": field_name,
           "by_source": [{"source": s, "indexed": indexed.get(s, k), "kept": k, "chars": ch} for s, k, ch in sources[:40]],
           "by_field": [{"field": f or "(none)", "papers": v[0], "chars": v[1]} for f, v in sorted(fields.items(), key=lambda kv: -kv[1][1])[:40]],
           "by_year": [{"year": y, "papers": k} for y, k in sorted(years.items(), key=prepare.year_order)],
           "by_length": lengths,
           "by_licence": [{"licence": l or "(none stated)", "papers": k, "may_be_reused_in_a_sold_model": licence_kind(l) == "open"}
                          for l, k in q("SELECT p.licence, COUNT(*) FROM %s GROUP BY p.licence ORDER BY 2 DESC LIMIT 40" % frm)],
           "by_language": [{"language": l or "(not stated)", "papers": k} for l, k in q("SELECT p.lang, COUNT(*) FROM %s GROUP BY p.lang ORDER BY 2 DESC LIMIT 30" % frm)],
           "set_aside": [{"why": w, "papers": k, "meaning": MEANS.get(w, "")} for w, k in problems],
           "topics": []}
    say(stage="insights", progress=20)
    out["text_check"] = {"how": "a sample of usable documents from each of the largest sources, read exactly as a training set is cut",
                         "by_source": text_check(c, db, frm, key, args, [s for s, _k, _c in sources[:8]], a.sample)}
    out["good"], out["flaws"] = verdict(out, "documents")
    ref = prepare.SPEED_REF
    sets = [("all usable documents", n, chars), ("1,000 documents of average length", min(1000, n), round(min(1000, n) * chars / n))]
    out["training_time"] = {"speed_reference": ref, "sets": [{"set": name, "papers": k, "chars": ch, "hours_16bit": round(ch / ref["chars_per_hour_16bit"], 1),
                                                             "hours_4bit": round(ch / ref["chars_per_hour_4bit"], 1)} for name, k, ch in sets]}
    path = os.path.join(a.data, "insights.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    return {"ok": True, "out": path, "good": len(out["good"]), "flaws": len(out["flaws"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--def", dest="definition", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=40, help="documents read from each source for the text check")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    catalogue.low_priority()
    with open(a.definition, encoding="utf-8-sig") as f:
        c = json.load(f)
    c["_data"] = a.data
    try:
        if c["kind"] == "media":
            raise SystemExit("pictures, video and sound have no text to measure")
        say(result=papers(c, a) if c["kind"] == "papers" else documents(c, a))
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
