"""Tests of corpus/versions.py on made-up records in a temporary folder. Processor only; no real corpus.

  python -I tests/test_versions.py
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "corpus", "versions.py")
# versions.py reads through catalogue.py, which is beside it.
CORPUS = os.path.abspath(os.path.join(HERE, "..", "corpus"))
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok)))
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok else "   " + str(detail)[:400]))


def run(command, corpus, data, *extra):
    """-> (exit code, the result object)"""
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", TOOL, command, "--def", corpus, "--data", data, "--today", "2026-06-15"]
                       + list(extra), capture_output=True, text=True, encoding="utf-8")
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    try:
        return r.returncode, json.loads(lines[-1])["result"]
    except (IndexError, ValueError, KeyError):
        return r.returncode, {"ok": False, "crash": r.stdout[-800:] + r.stderr[-1500:]}


WORDS = ("amber basin cedar delta ember fjord grove harbor island juniper kettle lagoon meadow nectar orchard pebble quarry "
         "river summit thicket upland valley willow yarrow zephyr anchor beacon copper dune estuary flint garnet hollow ivory "
         "jasper kelp linden marsh nutmeg opal poplar quartz reed saffron teal umber violet walnut yew").split()


def prose(seed, n=90):
    r = random.Random(seed)
    return "\n\n".join(" ".join(r.choice(WORDS) for _ in range(n // 3)).capitalize() + "." for _ in range(3))


def rec(path, rid, title, text, **more):
    return dict({"path": path, "id": rid, "title": title, "text": text, "language": "en", "jurisdiction": "XA",
                 "doc_type": "unit"}, **more)


def write(root, rel, records):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def write_zst(root, rel, records):
    import pyarrow
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with pyarrow.output_stream(path, compression="zstd") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8"))


def definition(folder, name, root, versions):
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"id": "made-up", "kind": "records", "path": root, "heldOneIn": 1000000, "versions": versions}, f)
    return path


# ---------------------------------------------------------------- a law-like corpus
def yearly(year, unit, body, **more):
    """a unit as one yearly edition prints it: two generated lines, then the wording"""
    text = "Unit %s\n\nThe Charter, edition of %d\n\n%s" % (unit, year, body)
    return rec("raw/x/site/%s-%d.json" % (unit, year), "s%s-%d" % (unit, year), "Unit %s" % unit, text,
               converter="site-1", book="Charter", unit_number=unit, edition_year=year, checks={"generated_lines": 2}, **more)


A, B, A2 = prose(1), prose(2), prose(1) + "\n\nOne more sentence was added to this unit later on."
LAW = {
    "text/x/site/doc-00000.jsonl": [
        yearly(2015, "1", A), yearly(2016, "1", A), yearly(2017, "1", A2),
        yearly(2015, "2", prose(3)), yearly(2017, "2", prose(4), status="omitted"),
        yearly(2015, "3", prose(5)),
        yearly(2017, "4", prose(6), status="partly repealed"),
    ],
    "text/x/reg/doc-00000.jsonl": [
        rec("raw/x/reg/a.xml", "a", "Order on harbours", prose(10), converter="reg-1", status="repealed"),
        rec("raw/x/reg/b.xml", "b", "Order on quarries", prose(11), converter="reg-1", dates={"in_force": "2030-01-01"}),
        rec("raw/x/reg/c.xml", "c", "Order on orchards", prose(12), converter="reg-1", dates={"valid_to": "2020-05-01"}),
        rec("raw/x/reg/d.xml", "d", "Order on meadows", prose(13), converter="reg-1", third_party_notice="(c) someone"),
        rec("raw/x/reg/n1.xml", "n-v1", "Order on rivers", prose(14), converter="reg-1", number="n", version="1",
            dates={"valid_from": "2010-01-01", "valid_to": "2012-12-31"}),
        rec("raw/x/reg/n2.xml", "n-v2", "Order on rivers", prose(15), converter="reg-1", number="n", version="2",
            dates={"valid_from": "2013-01-01", "valid_to": "2019-12-31"}),
        rec("raw/x/reg/n3.xml", "n-v10", "Order on rivers", prose(16), converter="reg-1", number="n", version="10",
            dates={"valid_from": "2020-01-01"}),
    ],
    "text/x/quiet/doc-00000.jsonl": [
        rec("raw/x/quiet/q.html", "q", "A circular about kettles", prose(20), converter="quiet-1", jurisdiction="XB"),
        rec("raw/x/quiet/r.html", "r", "Manual page", prose(21), converter="quiet-1", jurisdiction="XB"),
    ],
    "text/x/guide/doc-00000.jsonl": [
        rec("raw/x/guide/g.html", "g", "Manual page, the guide's copy", prose(21).upper().replace(".", " ;"), converter="guide-1"),
        rec("raw/x/guide/h.html", "h", "Page shared with an ended order", prose(10), converter="guide-1"),
    ],
    "text/x/acts/doc-00000.jsonl": [
        rec("raw/x/acts/charter.html", "charter", "The Charter", prose(30, 120), converter="acts-1", doc_type="act"),
        rec("raw/x/acts/other.html", "other", "The Other Charter", prose(31, 120), converter="acts-1", doc_type="act"),
    ],
    "text/x/near/doc-00000.jsonl": [
        rec("raw/x/near/1.html", "n1", "Notice one", prose(40, 600), converter="near-1"),
        rec("raw/x/near/2.html", "n2", "Notice two", prose(40, 600).replace(".", " today.", 1), converter="near-1"),
    ],
}

LAW_RULES = {
    "sources": [
        {"name": "site", "match": {"converter": "site-1"}, "work": [["act", "book"], "doc_type", "unit_number"], "series": ["book"],
         "order": [{"field": "edition_year", "kind": "year"}], "ended": {"status": ["omitted", "repealed*"]},
         "current": {"status": "partly repealed"}, "mapAll": ["status"], "silentMeans": "current", "skipLeading": "checks.generated_lines"},
        {"name": "reg", "match": {"converter": "reg-1"}, "work": ["number"], "order": [{"field": "version", "kind": "number"}],
         "ended": {"status": "repealed*"}, "mapAll": ["status"], "validFrom": ["dates.valid_from", "dates.in_force"],
         "validTo": "dates.valid_to", "validToInclusive": True, "silentMeans": "current"},
        {"name": "quiet", "match": {"converter": "quiet-1"}},
        {"name": "guide", "match": {"converter": "guide-1"}, "silentMeans": "current"},
        {"name": "acts", "match": {"converter": "acts-1"}, "silentMeans": "current"},
        {"name": "near", "match": {"converter": "near-1"}, "silentMeans": "current"},
    ],
    "overlaps": [{"prefer": "site", "over": "acts", "sameName": ["book", "title"], "ignore": ["the "]}],
    "near": {"threshold": 0.8, "minWords": 60},
}


def rows_of(corpus, data, *extra):
    _code, r = run("list", corpus, data, "--limit", "500", *extra)
    return {x["key"].split("#")[1]: x for x in r.get("rows", [])}, r


def keys_for(tmp, corpus, data, selection):
    path = os.path.join(tmp, "sel.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(selection, f)
    _code, r = run("keys", corpus, data, "--select", path)
    _code, s = run("status", corpus, data, "--select", path, "--by", "jurisdiction,source")
    return sorted(k.split("#")[1] for k in r.get("keys", [])), s


def law_tests(tmp):
    root, data = os.path.join(tmp, "law"), os.path.join(tmp, "law-data")
    for rel, records in LAW.items():
        write(root, rel, records)
    os.makedirs(data)
    corpus = definition(tmp, "law.json", root, LAW_RULES)

    open(os.path.join(data, "STOP"), "w").close()
    code, r = run("build", corpus, data)
    check("STOP: the build stops and says so", code == 0 and r.get("stopped"), r)
    code, r = run("status", corpus, data)
    check("STOP: status says the build has not finished", code == 1 and "not finished" in r.get("error", ""), r)
    os.remove(os.path.join(data, "STOP"))

    code, r = run("build", corpus, data)
    check("build reads every file", code == 0 and r.get("files_read") == 6 and r.get("documents") == 22, r)
    rows, _ = rows_of(corpus, data)
    state = {k: v["state"] for k, v in rows.items()}
    want = {"s1-2015": "older version", "s1-2016": "older version", "s1-2017": "current",
            "s2-2015": "older version", "s2-2017": "ended", "s3-2015": "unknown", "s4-2017": "current",
            "a": "ended", "b": "not yet in force", "c": "ended", "d": "current",
            "n-v1": "older version", "n-v2": "older version", "n-v10": "current",
            "q": "unknown", "r": "unknown", "g": "current", "h": "current", "charter": "current", "other": "current",
            "n1": "current", "n2": "current"}
    check("states of the law-like corpus", state == want, {k: (state.get(k), v) for k, v in want.items() if state.get(k) != v})
    check("same_as: unchanged since the earliest edition, generated lines left out of the wording",
          rows["s1-2016"]["same_as"].endswith("#s1-2015") and not rows["s1-2017"]["same_as"] and not rows["s1-2015"]["same_as"], rows["s1-2016"])
    check("exact duplicate across sources: the earlier source is kept, punctuation and case ignored",
          rows["g"]["dup_of"].endswith("#r") and not rows["r"]["dup_of"], rows["g"])
    check("a declared overlap marks the loser and hides nothing",
          rows["charter"]["covered_by"] == "site" and not rows["charter"]["dup_of"] and not rows["other"]["covered_by"], rows["charter"])
    check("columns: jurisdiction, notice", rows["q"]["jurisdiction"] == "XB" and rows["d"]["notice"] == 1, rows["d"])

    code, r = run("status", corpus, data)
    check("status: totals per state and works with several versions",
          code == 0 and r["total"]["records"] == 22 and r["total"]["duplicates"] == 2 and r["total"]["worksWithVersions"] == 3, r.get("total", r))
    code, r = run("status", corpus, data, "--by", "jurisdiction,source")
    top = {g["key"]["jurisdiction"]: g for g in r.get("groups", [])}
    check("status --by: groups, totals at every level, characters",
          code == 0 and top["XB"]["records"] == 2 and top["XA"]["records"] == 20 and r["total"]["records"] == 22
          and top["XB"]["states"]["unknown"]["records"] == 2 and top["XB"]["states"]["unknown"]["chars"] > 0
          and sum(g["records"] for g in top["XA"]["groups"]) == 20, r)

    code, r = run("check", corpus, data)
    check("check is clean for the right rules", code == 0 and r.get("ok"), r)

    code, r = run("work", corpus, data, "--key", rows["s1-2017"]["key"])
    v = r.get("versions", [])
    check("work: versions in order, which changed the wording and by how much",
          [x["ver_label"] for x in v] == ["2015", "2016", "2017"] and [x["changed"] for x in v] == [None, False, True]
          and v[2]["changedChars"] == len("One more sentence was added to this unit later on."), r)
    code, r = run("diff", corpus, data, "--key", rows["s1-2016"]["key"], "--key", rows["s1-2017"]["key"])
    check("diff: the changed passages as before and after",
          code == 0 and any("One more sentence" in c["after"] and "One more sentence" not in c["before"] for c in r.get("changes", [])), r)

    ask = lambda date, key: run("asat", corpus, data, "--date", date, "--key", rows[key]["key"])[1]
    r = ask("2016-06-01", "s1-2017")
    check("asat by edition year, inside the range", r.get("version", {}) and r["version"]["ver_label"] == "2016" and r["inForce"] is True, r)
    r = ask("2010-06-01", "s1-2017")
    check("asat by edition year, before the range says so", r.get("version") is None and "earliest" in r.get("how", ""), r)
    r = ask("2030-06-01", "s1-2017")
    check("asat by edition year, after the range says it is the latest held",
          r.get("version", {}) and r["version"]["ver_label"] == "2017" and "latest" in r["how"], r)
    r = ask("2016-06-01", "n-v10")
    check("asat by validity dates, inside", r.get("version", {}) and r["version"]["ver_label"] == "2" and r["inForce"] is True, r)
    r = ask("2019-12-31", "n-v10")
    check("asat on the last day of an inclusive valid_to", r.get("version", {}) and r["version"]["ver_label"] == "2", r)
    r = ask("2001-01-01", "n-v10")
    check("asat by validity dates, before", r.get("version") is None and r.get("inForce") is None and "had started" in r.get("how", ""), r)
    r = ask("2040-01-01", "n-v10")
    check("asat by validity dates, after: the open version", r.get("version", {}) and r["version"]["ver_label"] == "10", r)
    r = ask("2016-06-01", "q")
    check("asat says plainly when the records cannot tell", r.get("version") is None and "cannot be told" in r.get("how", ""), r)

    keys, s = keys_for(tmp, corpus, data, {})
    check("an empty selection keeps everything", len(keys) == 22 and s["total"]["in"]["records"] == 22 and s["total"]["out"]["records"] == 0, s.get("total"))
    keys, s = keys_for(tmp, corpus, data, {"states": ["current"], "duplicates": "drop"})
    current = sorted(k for k, v in want.items() if v == "current")
    check("current only, duplicates dropped; a copy stays when the preferred one is not chosen",
          keys == sorted(set(current) - set()) and "h" in keys and "g" in keys, (keys, current))
    check("status --select counts exactly what keys lists, with a reason for every record out",
          s["total"]["in"]["records"] == len(keys) and sum(v["records"] for v in s["total"]["why"].values()) == s["total"]["out"]["records"] == 22 - len(keys)
          and "state not chosen: ended" in s["total"]["why"], s.get("total"))
    keys, s = keys_for(tmp, corpus, data, {"duplicates": "drop"})
    check("with every state, the later copy is dropped", "g" not in keys and "r" in keys and "h" not in keys and "a" in keys, keys)
    keys, s = keys_for(tmp, corpus, data, {"unchangedRepeats": "drop"})
    check("unchanged repeats: one of each wording stays", "s1-2015" not in keys and "s1-2016" in keys and "s1-2017" in keys and len(keys) == 21, keys)
    keys, s = keys_for(tmp, corpus, data, {"states": ["older version"], "unchangedRepeats": "drop"})
    check("unchanged repeats never empties a selection", "s1-2016" in keys and "s1-2015" not in keys, keys)
    keys, s = keys_for(tmp, corpus, data, {"covered": "drop"})
    check("covered dropped", "charter" not in keys and "other" in keys, keys)
    keys, s = keys_for(tmp, corpus, data, {"covered": "drop", "off": {"source": ["site"]}})
    check("covered comes back when the preferred source is switched off", "charter" in keys and "s1-2017" not in keys, keys)
    keys, s = keys_for(tmp, corpus, data, {"off": {"jurisdiction": ["XB"], "doc_type": ["act"]}})
    check("switched off by jurisdiction and doc_type", not {"q", "r", "charter", "other"} & set(keys) and len(keys) == 18, keys)
    with open(os.path.join(data, "excluded.txt"), "w", encoding="utf-8") as f:
        f.write(rows["d"]["key"] + "\n")
    keys, s = keys_for(tmp, corpus, data, {})
    check("the owner's excluded.txt is left out and counted", "d" not in keys and s["total"]["in"]["records"] == 21
          and s["total"]["why"].get("excluded by you", {}).get("records") == 1, s.get("total"))
    os.remove(os.path.join(data, "excluded.txt"))

    code, r = run("list", corpus, data, "--state", "ended", "--source", "reg", "--limit", "1", "--offset", "1")
    check("list: filters, total and paging", r.get("total") == 2 and len(r.get("rows", [])) == 1, r)
    code, r = run("list", corpus, data, "--q", "order quarries")
    check("list: words in the title", r.get("total") == 1 and r["rows"][0]["key"].endswith("#b"), r)
    code, r = run("list", corpus, data, "--dup")
    check("list: duplicates only", r.get("total") == 2, r)

    sys.path.insert(0, os.path.join(HERE, "..", "corpus"))
    import versions
    code, r = run("diff", corpus, data, "--key", rows["s1-2016"]["key"], "--key", rows["s1-2017"]["key"])
    check("diff: the added sentence, not the generated heading lines",
          r.get("passages") == 1 and "added to this unit" in r["changes"][0]["after"] and "edition of" not in json.dumps(r["changes"]), r)
    check("history line", versions.history_line("older version", "2015-01-01", "2016-04-01", "v") == "state: older version, in force 2015-01-01 to 2016-04-01"
          and versions.history_line("current", "", "", "") == "" and "(version 2015)" in versions.history_line("older version", "", "", "2015"))

    code, r = run("build", corpus, data)
    check("a second build reads nothing again", code == 0 and r.get("files_read") == 0, r)
    write(root, "text/x/quiet/doc-00000.jsonl", LAW["text/x/quiet/doc-00000.jsonl"] + [rec("raw/x/quiet/s.html", "s", "New page", prose(50), converter="quiet-1")])
    code, r = run("build", corpus, data)
    check("only a changed file is read again", code == 0 and r.get("files_read") == 1 and r.get("documents") == 23, r)

    near = __import__("sqlite3").connect(os.path.join(data, "versions.db"))
    pairs = near.execute("SELECT a, b, similarity FROM near_pairs").fetchall()
    near.close()
    check("near-duplicates are recorded with a similarity, and only recorded",
          len(pairs) == 1 and {pairs[0][0].split("#")[1], pairs[0][1].split("#")[1]} == {"n1", "n2"} and pairs[0][2] >= 0.8, pairs)

    wrong = json.loads(json.dumps(LAW_RULES))
    wrong["sources"][0]["work"] = ["unit_number", "no_such_field"]
    wrong["sources"][1]["order"] = [{"field": "no_order", "kind": "number"}]
    wrong["sources"][1]["work"] = ["jurisdiction"]
    wrong["sources"].insert(3, {"name": "ghost", "match": {"converter": "ghost-1"}})
    del wrong["sources"][4]  # the guide's records are left without a rule
    wrong["overlaps"] = [{"prefer": "site", "over": "quiet", "sameName": ["book", "title"]}]
    bad = definition(tmp, "wrong.json", root, wrong)
    data2 = os.path.join(tmp, "wrong-data")
    run("build", bad, data2)
    code, r = run("check", bad, data2)
    kinds = {p[0] for p in r.get("problems", [])}
    check("check fails on a wrong rules block and names each fault",
          code == 1 and {"rule matches nothing", "records no rule matches", "field never filled", "works with two current versions",
                         "overlap matches nothing"} <= kinds, r)
    typo = json.loads(json.dumps(LAW_RULES))
    typo["sources"][1]["ended"] = {"status": "annulled"}
    typo_def = definition(tmp, "typo.json", root, typo)
    run("build", typo_def, data2)
    code, r = run("check", typo_def, data2)
    check("check fails on a value no condition covers", code == 1 and any(p[0] == "value no condition covers" for p in r.get("problems", [])), r)
    code, r = run("build", definition(tmp, "broken.json", root, {"sources": [{"name": "x", "match": {"converter": "y"}, "silentMeans": "maybe"}]}), data2)
    check("a rules block that makes no sense is refused", code == 1 and "silentMeans" in r.get("error", ""), r)


# ---------------------------------------------------------------- a paper corpus
PAPERS = [
    rec("raw/p/2401.00001v1.pdf", "2401.00001v1", "On lagoons", prose(100), converter="pp-1"),
    rec("raw/p/2401.00001v2.pdf", "2401.00001v2", "On lagoons", prose(100), converter="pp-1"),
    rec("raw/p/2401.00001v3.pdf", "2401.00001v3", "On lagoons, revised", prose(101), converter="pp-1"),
    rec("raw/p/2401.00002v1.pdf", "2401.00002v1", "On reeds", prose(102), converter="pp-1"),
    rec("raw/p/2401.00002v2.pdf", "2401.00002v2", "On reeds", "This paper has been withdrawn by the authors.", converter="pp-1", status="withdrawn"),
    rec("raw/p/2401.00003v1.pdf", "2401.00003v1", "On flint", prose(103), converter="pp-1"),
]


def paper_tests(tmp):
    root, data = os.path.join(tmp, "papers"), os.path.join(tmp, "papers-data")
    write(root, "text/p/arc/doc-00000.jsonl", PAPERS[:3])
    write_zst(root, "text/p/arc/doc-00001.jsonl.zst", PAPERS[3:])
    corpus = definition(tmp, "papers.json", root, {"sources": [
        {"name": "papers", "match": {"converter": "pp-1"}, "work": [{"field": "id", "pattern": "^(.*?)v\\d+$"}],
         "order": [{"field": "id", "pattern": "v(\\d+)$", "kind": "number"}], "label": "{id}",
         "ended": {"status": "withdrawn"}, "mapAll": ["status"], "silentMeans": "current"}]})
    code, r = run("build", corpus, data)
    check("papers: build", code == 0 and r.get("documents") == 6, r)
    rows, _ = rows_of(corpus, data)
    state = {k: v["state"] for k, v in rows.items()}
    want = {"2401.00001v1": "older version", "2401.00001v2": "older version", "2401.00001v3": "current",
            "2401.00002v1": "older version", "2401.00002v2": "ended", "2401.00003v1": "current"}
    check("papers: states", state == want, state)
    check("papers: an identical new version is the same as the first, not a duplicate",
          rows["2401.00001v2"]["same_as"].endswith("#2401.00001v1") and not rows["2401.00001v2"]["dup_of"], rows["2401.00001v2"])
    code, r = run("asat", corpus, data, "--date", "2024-01-01", "--work", "2401.00001")
    check("papers: asat without dates cannot tell and offers the versions", code == 0 and r.get("version") is None and len(r.get("candidates", [])) == 3, r)
    code, r = run("check", corpus, data)
    check("papers: check is clean", code == 0, r)


def repeat_tests(tmp):
    """the same wording three times: the one that is kept is the current one, not merely the latest or the first"""
    root, data = os.path.join(tmp, "rep"), os.path.join(tmp, "rep-data")
    write(root, "text/r/doc-00000.jsonl", [rec("raw/r/%d" % i, "m%d" % i, "Order on jasper", prose(60), converter="m-1", number="m", version=str(i),
                                              dates={"valid_from": d}) for i, d in ((1, "2001-01-01"), (2, "2010-01-01"), (3, "2090-01-01"))])
    corpus = definition(tmp, "rep.json", root, {"sources": [{"name": "m", "match": {"converter": "m-1"}, "work": ["number"],
                        "order": [{"field": "version", "kind": "number"}], "validFrom": "dates.valid_from", "silentMeans": "current"}]})
    run("build", corpus, data)
    rows, _ = rows_of(corpus, data)
    check("repeats: states", [rows[k]["state"] for k in ("m1", "m2", "m3")] == ["older version", "current", "not yet in force"], rows)
    keys, _ = keys_for(tmp, corpus, data, {"unchangedRepeats": "drop"})
    check("repeats: the current one is the one kept, over a later identical version", keys == ["m2"], keys)
    keys, _ = keys_for(tmp, corpus, data, {"states": ["older version", "not yet in force"], "unchangedRepeats": "drop"})
    check("repeats: without the current one, the latest of those chosen is kept", keys == ["m3"], keys)


def catalogue_keys_test(tmp):
    """the keys a build keeps are the keys catalogue.py's own scan keeps"""
    import sqlite3
    root, data = os.path.join(tmp, "papers"), os.path.join(tmp, "keys-data")
    write(root, "text-licence-needed/p/paid/doc-00000.jsonl", [rec("raw/p/paid.pdf", "paid", "On ivory", prose(104), converter="pp-1"),
                                                             {"text": prose(105)}, {"id": "bare", "text": prose(106)}])
    corpus = definition(tmp, "keys.json", root, {"sources": [{"name": "papers", "match": {"converter": "pp-1"}}]})
    scan = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", os.path.join(CORPUS, "catalogue.py"), "scan", "--def", corpus,
                           "--data", data], capture_output=True, text=True, encoding="utf-8")
    code, r = run("build", corpus, data)
    keys = {}
    for name in ("catalogue.db", "versions.db"):
        db = sqlite3.connect(os.path.join(data, name))
        keys[name] = sorted(k for k, in db.execute("SELECT key FROM docs"))
        db.close()
    check("keys are catalogue.py's keys", keys["catalogue.db"] == keys["versions.db"] and len(keys["versions.db"]) == 9,
          [keys, scan.stdout[-500:], scan.stderr[-500:], r])


# ---------------------------------------------------------------- facts the owner states, and working states out again
def fact(state, note="the law that replaced it says so", **more):
    return dict({"state": state, "note": note, "source": "New Charter, section 1"}, **more)


CHARTER_ENDED = fact("ended", match={"source": "site", "book": "Charter"}, valid_to="2017-06-30", replaced_by="the New Charter")


def tables(data):
    """everything versions.db says about the documents, to compare two databases"""
    import sqlite3
    db = sqlite3.connect(os.path.join(data, "versions.db"))
    cols = [r[1] for r in db.execute("PRAGMA table_info(docs)") if r[1] not in ("paras", "near", "fields")]
    out = {"docs": db.execute("SELECT %s FROM docs ORDER BY key" % ", ".join(cols)).fetchall(),
           "cube": sorted(db.execute("SELECT * FROM cube").fetchall(), key=repr),
           "words": sorted(db.execute("SELECT * FROM words").fetchall(), key=repr)}
    for k in ("unmatched", "unmapped", "fact_matched", "rule_marked", "versioned_works", "overlaps", "rules_applied"):
        row = db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        value = json.loads(row[0]) if row else None
        out[k] = sorted(value, key=repr) if isinstance(value, list) else value
    db.close()
    return out


def changed_rules(edit):
    rules = json.loads(json.dumps(LAW_RULES))
    edit(rules)
    return rules


def differences(a, b):
    return {k: [x for x in a[k] if x not in b[k]][:3] if isinstance(a[k], list) else [a[k], b[k]] for k in a if a[k] != b[k]}


def stated_tests(tmp):
    root, data = os.path.join(tmp, "stated"), os.path.join(tmp, "stated-data")
    for rel, records in LAW.items():
        write(root, rel, records)
    os.makedirs(data)
    corpus = definition(tmp, "stated.json", root, LAW_RULES)
    run("build", corpus, data)
    before, _ = rows_of(corpus, data)

    facts = [CHARTER_ENDED, fact("ended", work={"source": "reg", "name": before["d"]["work"]}),
             fact("ended", match={"key": "*#charter"}, valid_to="2030-01-01")]
    rules = changed_rules(lambda r: r.update(overrides=facts))
    definition(tmp, "stated.json", root, rules)
    os.rename(root, root + ".away")  # derive must not open one file of the corpus
    code, r = run("derive", corpus, data)
    os.rename(root + ".away", root)
    check("stated: derive works out only what changed, with the corpus folder out of reach",
          code == 0 and r.get("how") == "changed only" and 0 < r.get("recomputed", 0) < 22, r)
    rows, _ = rows_of(corpus, data)
    got = {k: rows[k]["state"] for k in ("s1-2015", "s1-2016", "s1-2017", "s2-2017", "s3-2015", "s4-2017", "d", "charter", "other")}
    want = {"s1-2015": "older version", "s1-2016": "older version", "s1-2017": "ended", "s2-2017": "ended", "s3-2015": "ended",
            "s4-2017": "ended", "d": "ended", "charter": "current", "other": "current"}
    check("stated: a fact ends what was in force, and leaves older versions older", got == want, got)
    one = rows["s1-2017"]
    check("stated: the record says where the state comes from and the last day",
          one["basis"] == "stated" and one["valid_to"] == "2017-06-30" and one["stated"]["replaced_by"] == "the New Charter"
          and one["why"] == "stated in the corpus definition" and rows["s2-2017"]["basis"] == "" and rows["charter"]["basis"] == "stated"
          and rows["charter"]["valid_to"] == "2030-01-01", one)
    code, r = run("status", corpus, data)
    check("stated: status counts them apart", r.get("stated in the corpus definition") == 5
          and [x["matched"] for x in r.get("overrides", [])] == [7, 1, 1], [r.get("stated in the corpus definition"), r.get("overrides")])
    other = os.path.join(tmp, "stated-fresh")
    os.makedirs(other)
    run("build", corpus, other)
    a, b = tables(data), tables(other)
    check("stated: derive gives exactly what a fresh read gives", a == b, differences(a, b))

    on_the_day = {}
    for day in ("2017-06-30", "2017-07-01"):  # the stated last day, and the one after
        run("derive", corpus, data, "--today", day)
        on_the_day[day] = rows_of(corpus, data)[0]["s1-2017"]["state"]
    run("derive", corpus, data)
    check("stated: the last day itself is still in force, the day after is not",
          on_the_day == {"2017-06-30": "current", "2017-07-01": "ended"}, on_the_day)

    key = one["key"]
    code, r = run("asat", corpus, data, "--date", "2016-03-01", "--key", key)
    check("asat: before the stated end the version of that time answers",
          r.get("inForce") is True and r.get("version", {}).get("key", "").endswith("#s1-2016"), r)
    code, r = run("asat", corpus, data, "--date", "2017-06-30", "--key", key)
    check("asat: on the last day it is still in force", r.get("inForce") is True and r.get("version", {}).get("key", "").endswith("#s1-2017"), r)
    code, r = run("asat", corpus, data, "--date", "2017-07-01", "--key", key)
    check("asat: after it, the answer says it had ended and what replaced it",
          r.get("inForce") is False and r.get("version") is None and "replaced by the New Charter" in r.get("how", "")
          and r.get("stated", {}).get("source") == "New Charter, section 1", r)
    code, r = run("work", corpus, data, "--key", key)
    check("work: the stated fact comes with the version it bears on",
          [v.get("stated", {}) and v["stated"]["replaced_by"] for v in r.get("versions", [])] == [None, None, "the New Charter"], r)

    listed, r = rows_of(corpus, data, "--only", "stated")
    check("list: only what rests on a stated fact", sorted(listed) == ["charter", "d", "s1-2017", "s3-2015", "s4-2017"], sorted(listed))
    listed, r = rows_of(corpus, data, "--only", "silence", "--source", "reg")
    check("list: only what rests on silence", sorted(listed) == ["n-v10"], sorted(listed))

    # the within-a-country switch, and a copy whose preferred record is switched off
    selection = {"duplicates": "drop", "off": {"within": [{"jurisdiction": "XB", "source": "quiet"}]}}
    keys, s = keys_for(tmp, corpus, data, selection)
    check("within: a row switched off in one country only, and its copy elsewhere then stays",
          "q" not in keys and "r" not in keys and "g" in keys and "a" in keys, keys)
    sel = os.path.join(tmp, "sel.json")
    listed, r = rows_of(corpus, data, "--set", "out", "--select", sel)
    check("list --set out: what is left out, each with its reason", sorted(listed) == ["h", "q", "r"]
          and listed["q"]["left"] == "source switched off" and listed["h"]["left"] == "duplicate", {k: v["left"] for k, v in listed.items()})
    listed, r = rows_of(corpus, data, "--set", "in", "--select", sel)
    check("list --set in is the same documents as keys", sorted(listed) == keys, [sorted(listed), keys])
    code, r = run(
        "status", corpus, data, "--by", "source", "--select", write_select(tmp, {"off": {"within": [{"source": "quiet"}]}}))
    check("within: an entry without a country is refused", code == 1 and "jurisdiction" in r.get("error", ""), r)

    # the page's one read
    code, r = run("overview", corpus, data, "--select", write_select(tmp, {"duplicates": "drop"}))
    words = {(w["source"], w["value"]): w for w in r.get("words", [])}
    reg = next((x for x in r.get("rules", []) if x["name"] == "reg"), {})
    check("overview: countries, types, what rests on a stated fact and on silence",
          code == 0 and {g["key"]["jurisdiction"] for g in r["bySource"]} == {"XA", "XB"} and r["total"]["stated"]["records"] == 5
          and r["total"]["statedStates"] == {"ended": 4, "current": 1} and r["total"]["bySilence"]["records"] > 0
          and sum(g["records"] for g in r["byType"]) == 22, r.get("total", r))
    check("overview: the status words, how often, and what each is read as",
          words.get(("site", "omitted"), {}).get("reads") == "ended" and words[("site", "omitted")]["count"] == 1
          and words[("site", "partly repealed")]["reads"] == "current" and words[("reg", "repealed")]["states"] == {"ended": 1}, r.get("words"))
    check("overview: the rules, with what rests on silence", reg.get("silentMeans") == "current" and reg.get("bySilence") == 1
          and reg.get("stated") == 1 and reg.get("index") == 1, reg)
    check("overview: nothing has changed in the folder", r["fresh"] == {"files": 6, "added": 0, "changed": 0, "removed": 0}, r.get("fresh"))
    held_before = r["total"]["heldForTesting"]["records"]
    with open(os.path.join(data, "held.txt"), "w", encoding="utf-8") as f:
        f.write(rows["a"]["key"] + "\n")
    code, r = run("overview", corpus, data, "--brief")
    check("overview: a document put aside for testing since is counted as held back", held_before == 0
          and r["total"]["heldForTesting"]["records"] == 1 and "words" not in r, r.get("total", r))
    listed, r = rows_of(corpus, data, "--set", "held")
    check("list --set held", sorted(listed) == ["a"], sorted(listed))
    os.remove(os.path.join(data, "held.txt"))
    write(root, "text/y/doc-00000.jsonl", [rec("raw/y/1", "y1", "A new one", prose(70), converter="m-9")])
    code, r = run("fresh", corpus, data)
    check("fresh: a file added since the read is noticed", code == 0 and r.get("added") == 1 and r.get("files") == 7, r)
    os.remove(os.path.join(root, "text/y/doc-00000.jsonl"))

    # the page's own words for sources and countries: read with the figures, nothing is worked out again
    def places(given):
        definition(tmp, "stated.json", root, changed_rules(lambda r: r.update(overrides=facts, names={"reg": "The register"}, jurisdictions=given)))

    places({"xb": {"as": "xa", "name": "Xa, Bee"}})
    code, r = run("derive", corpus, data)
    check("names and countries are only words: derive finds nothing to do", code == 0 and r.get("how") == "unchanged", r)
    code, r = run("overview", corpus, data)
    groups = r.get("bySource", [])
    apart = [s for g in groups for s in g["groups"] if s.get("part") == "XB"]
    check("countries: one listed under another, its rows apart under their own name",
          code == 0 and [g["key"]["jurisdiction"] for g in groups] == ["XA"] and groups[0]["codes"] == ["XA", "XB"] and groups[0]["records"] == 22
          and apart and all(s["codes"] == ["XB"] for s in apart) and r["names"] == {"reg": "The register"}
          and not any(p[0] == "stale" for p in r.get("problems", [])), [groups and groups[0]["codes"], apart and apart[0]["key"], r.get("problems")])
    listed, got = rows_of(corpus, data, "--jurisdiction", "XA,XB")
    check("countries: the list takes all the codes of a row", got.get("total") == 22, got.get("total"))
    places({"XB": {"as": "XA"}})
    code, r = run("overview", corpus, data, "--brief")
    merged = r.get("bySource", [{}])[0].get("groups", [])
    check("countries: without a name of its own the rows are merged", code == 0 and len(r["bySource"]) == 1 and merged
          and not any("part" in s for s in merged) and sum(s["records"] for s in merged) == 22, merged and [s["key"] for s in merged])
    places({"XB": {"under": "XA"}})
    code, r = run("check", corpus, data)
    check("countries: a map written wrongly is reported", code == 1 and "jurisdictions" in json.dumps(r), r)
    definition(tmp, "stated.json", root, rules)

    # a fact that matches nothing, and one that needs a field nobody stored
    definition(tmp, "stated.json", root, changed_rules(lambda r: r.update(overrides=[fact("ended", match={"source": "site", "book": "Nowhere"})])))
    run("derive", corpus, data)
    code, r = run("check", corpus, data)
    check("check: a stated fact that matches nothing is a problem",
          code == 1 and any(p[0] == "stated fact matches nothing" for p in r.get("problems", [])), r)
    definition(tmp, "stated.json", root, changed_rules(
        lambda r: r.update(overrides=[fact("ended", match={"source": "reg", "third_party_notice": "*"})])))
    code, r = run("check", corpus, data)
    check("check says a change needs every file read, and which field", code == 1
          and any(p[0] == "needs a full read" and "third_party_notice" in p[1] for p in r.get("problems", [])), r)
    code, r = run("derive", corpus, data)
    check("derive refuses what only a read can do", code == 1 and "needs every file read again" in r.get("error", ""), r)
    code, r = run("build", corpus, data)
    rows, _ = rows_of(corpus, data)
    check("after the read the fact applies", code == 0 and rows["d"]["state"] == "ended" and rows["d"]["basis"] == "stated", rows["d"])
    for name, bad in (("without a note", {"match": {"source": "reg"}, "state": "ended", "source": "x"}),
                      ("with a wrong date", fact("ended", match={"source": "reg"}, valid_to="2020-13-01")),
                      ("with match and work", fact("ended", match={"source": "reg"}, work={"source": "reg", "name": "n"}))):
        definition(tmp, "stated.json", root, changed_rules(lambda r: r.update(overrides=[bad])))
        code, r = run("derive", corpus, data)
        check("a stated fact %s is refused" % name, code == 1 and "stated fact 1" in r.get("error", ""), r)


def write_select(tmp, selection):
    path = os.path.join(tmp, "sel.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(selection, f)
    return path


def derive_tests(tmp):
    """one database carried through changes of the rules, each time the same as reading afresh"""
    root, data = os.path.join(tmp, "derive"), os.path.join(tmp, "derive-data")
    for rel, records in LAW.items():
        write(root, rel, records)
    os.makedirs(data)
    corpus = definition(tmp, "derive.json", root, LAW_RULES)
    run("build", corpus, data)

    def silent(r, name, value):
        next(x for x in r["sources"] if x["name"] == name)["silentMeans"] = value

    def word(r, name, field, value, state):
        next(x for x in r["sources"] if x["name"] == name).setdefault("words", {}).setdefault(field, {})[value] = state

    two_facts = [CHARTER_ENDED, fact("not yet in force", match={"source": "guide"}, valid_from="2040-01-01")]
    steps = [
        ("silence no longer means in force for one publisher", lambda r: silent(r, "site", "unknown"), []),
        ("and it does for another", lambda r: (silent(r, "site", "unknown"), silent(r, "quiet", "current")), []),
        ("a status word is read differently", lambda r: word(r, "site", "status", "omitted", "current"), []),
        ("a word means nothing", lambda r: word(r, "reg", "status", "repealed", "silent"), []),
        ("facts are stated", lambda r: r.update(overrides=two_facts), []),
        ("a fact is taken back", lambda r: r.update(overrides=two_facts[1:]), []),
        ("the dates of a fact pass", lambda r: r.update(overrides=[fact("ended", match={"source": "acts"}, valid_to="2030-01-01")]), []),
        ("the day changes", lambda r: r.update(overrides=[fact("ended", match={"source": "acts"}, valid_to="2030-01-01")]),
         ["--today", "2031-01-01"]),
        ("everything back as it was", lambda r: None, []),
    ]
    for n, (name, edit, extra) in enumerate(steps):
        definition(tmp, "derive.json", root, changed_rules(edit))
        code, r = run("derive", corpus, data, *extra)
        other = os.path.join(tmp, "derive-fresh-%d" % n)
        os.makedirs(other)
        run("build", corpus, other, *extra)
        a, b = tables(data), tables(other)
        # "changed only" is the point: a pass over everything would agree with a fresh read whatever the partial one did
        check("derive equals a fresh read: " + name, code == 0 and a == b and r.get("how") == "changed only", [r, differences(a, b)])
    code, r = run("derive", corpus, data)
    check("derive with nothing changed does nothing", code == 0 and r.get("how") == "unchanged", r)

    # a database made by the version before this one: no note of what was stored, states never "derived"
    import sqlite3
    db = sqlite3.connect(os.path.join(data, "versions.db"))
    db.execute("DELETE FROM meta WHERE k IN ('reading','rules_applied','engine','around','derived','read_complete')")
    db.commit()
    db.close()
    code, r = run("status", corpus, data)
    check("an older database: status asks for derive", code == 1 and "derive" in r.get("error", ""), r)
    code, r = run("derive", corpus, data)
    a, b = tables(data), tables(os.path.join(tmp, "derive-fresh-%d" % (len(steps) - 1)))
    check("an older database: derive brings it up to date without reading", code == 0 and r.get("how") == "everything" and a == b, [r, differences(a, b)])

    # tokens per language, measured with a tokeniser given as a folder
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers
    except ImportError:
        print("NOT RUN: tokens (the tokenizers library is not in this Python)")
        return
    folder = os.path.join(tmp, "tiny-tokeniser")
    os.makedirs(folder)
    tk = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.save(os.path.join(folder, "tokenizer.json"))
    code, r = run("tokens", corpus, data, "--tokenizer", folder, "--name", "tiny")
    check("tokens: a sample per language, without the copies", code == 0 and r.get("documents") == 20 and list(r["tokensPerChar"]) == ["en"], r)
    code, r = run("overview", corpus, data, "--brief")
    total = r["total"]
    want = total["chars"] * r["tokens"]["languages"]["en"]["tokens"] / r["tokens"]["languages"]["en"]["chars"]
    check("tokens: every count of characters comes with an estimate", r["tokens"]["tokenizer"] == "tiny"
          and abs(total["tokens"] - want) <= 1 and total["states"]["current"]["tokens"] > 0, [total["tokens"], want])


# ---------------------------------------------------------------- what the page counts is what gets trained
def catalogue(command, corpus, data, *extra):
    r = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", os.path.join(CORPUS, "catalogue.py"), command, "--def", corpus,
                        "--data", data] + list(extra), capture_output=True, text=True, encoding="utf-8")
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    try:
        return r.returncode, json.loads(lines[-1])["result"]
    except (IndexError, ValueError, KeyError):
        return r.returncode, {"ok": False, "crash": r.stdout[-800:] + r.stderr[-1500:]}


def read_cut(out):
    texts = {}
    for name in ("train.jsonl", "held.jsonl"):
        with open(os.path.join(out, name), encoding="utf-8") as f:
            texts[name] = [json.loads(l)["text"] for l in f]
    with open(os.path.join(out, "manifest.json"), encoding="utf-8") as f:
        return texts, json.load(f)


def cut_tests(tmp):
    root, data = os.path.join(tmp, "cut"), os.path.join(tmp, "cut-data")
    for rel, records in LAW.items():
        write(root, rel, records)
    write(root, "text/x/more/doc-00000.jsonl", [rec("raw/x/more/%d" % i, "k%d" % i, "Rule %d" % i, prose(200 + i), converter="guide-1")
                                               for i in range(12)])
    os.makedirs(data)
    corpus = definition(tmp, "cut.json", root, LAW_RULES)
    with open(corpus, encoding="utf-8") as f:
        c = json.load(f)
    c["heldOneIn"] = 5  # so that some documents are held back for testing
    with open(corpus, "w", encoding="utf-8") as f:
        json.dump(c, f)
    catalogue("scan", corpus, data)
    run("build", corpus, data)
    rows, _ = rows_of(corpus, data)
    with open(os.path.join(data, "excluded.txt"), "w", encoding="utf-8") as f:
        f.write(rows["k1"]["key"] + "\n" + rows["k2"]["key"] + "\n")
    selections = (("current law only", {"states": ["current"], "duplicates": "drop", "covered": "drop", "unchangedRepeats": "drop"}),
                  ("current and history, tagged", {"states": ["current", "older version", "ended"], "duplicates": "drop",
                                                   "unchangedRepeats": "drop", "history": "tagged"}),
                  ("a country off", {"off": {"within": [{"jurisdiction": "XB", "source": "quiet"}]}, "duplicates": "drop"}),
                  ("everything", {}))
    for n, (name, selection) in enumerate(selections):
        with open(corpus, "w", encoding="utf-8") as f:
            json.dump(dict(c, versions=dict(LAW_RULES, select=selection)), f)  # saved, the way the page saves it
        inside, _ = rows_of(corpus, data, "--set", "in")
        aside, _ = rows_of(corpus, data, "--set", "held")
        _code, page = run("overview", corpus, data, "--brief")
        out, copy = os.path.join(tmp, "cut-out-%d" % n), os.path.join(tmp, "cut-data-%d" % n)
        shutil.copytree(data, copy)
        code, r = catalogue("cut", corpus, copy, "--out", out, "--which", "all")
        texts, manifest = read_cut(out) if code == 0 else ({"train.jsonl": [], "held.jsonl": []}, {})
        want = sorted(x["key"] for x in inside.values())
        total = page.get("total", {})
        check("cut equals the page: %s" % name, code == 0 and sorted(manifest.get("keys", [])) == want and want
              and total["in"]["records"] - total["heldForTesting"]["records"] == len(want) == len(texts["train.jsonl"])
              and total["heldForTesting"]["records"] == len(aside) == len(texts["held.jsonl"]),
              [code, r, sorted(set(manifest.get("keys", [])) ^ set(want)), total.get("in"), total.get("heldForTesting"), len(aside)])
        check("cut records the selection and when the list was made: %s" % name,
              manifest.get("select", {}).get("history") == selection.get("history", "plain") and manifest.get("versions", {}).get("built"),
              manifest.get("versions"))
        tagged = [x for x in texts["train.jsonl"] + texts["held.jsonl"] if "\nstate: " in x.split("\n\n")[0]]
        if selection.get("history") == "tagged":
            originals = {r["text"] for records in LAW.values() for r in records}
            check("tagged: the history line is in the header, and the text below it is untouched",
                  tagged and any("state: older version" in x for x in tagged)
                  and all(x.split("\n\n", 1)[1] in originals for x in tagged), tagged[:2])
        else:
            check("plain: no history line: %s" % name, not tagged, tagged[:1])
        code, s = catalogue("status", corpus, data)
        check("the catalogue's count follows the saved selection: %s" % name, s.get("usable") == total["in"]["records"]
              and s.get("heldBack") == total["heldForTesting"]["records"] and "versions" not in s, [s.get("usable"), total["in"]])

    # states that no longer hold are never cut by
    changed = changed_rules(lambda r: r.update(overrides=[CHARTER_ENDED], select={}))
    changed["select"] = {"states": ["current"]}
    with open(corpus, "w", encoding="utf-8") as f:
        json.dump(dict(c, versions=changed), f)
    code, r = catalogue("cut", corpus, data, "--out", os.path.join(tmp, "stale"), "--which", "all")
    check("cut refuses when the rules changed and the states were not worked out again", code == 1 and "Read again" in r.get("error", ""), r)
    code, s = catalogue("status", corpus, data)
    check("status still answers then, and says why", code == 0 and "Read again" in s.get("versionsNote", "") and s.get("usable"), s)
    run("derive", corpus, data)
    write(root, "text/x/quiet/doc-00001.jsonl", [rec("raw/x/quiet/z.html", "z", "Later page", prose(77), converter="quiet-1")])
    catalogue("scan", corpus, data)
    _c, o = run("overview", corpus, data)
    check("overview: nothing listed is missing from the catalogue", o.get("notInCatalogue") == 0, o.get("notInCatalogue", o))
    import sqlite3
    db = sqlite3.connect(os.path.join(data, "catalogue.db"))
    db.execute("DELETE FROM docs WHERE key LIKE '%#k3'")
    db.commit()
    db.close()
    _c, o = run("overview", corpus, data)
    check("overview: a listed document the catalogue has not read is counted", o.get("notInCatalogue") == 1, o.get("notInCatalogue", o))
    definition_now = json.load(open(corpus, encoding="utf-8"))
    definition_now["versions"]["sources"][2]["silentMeans"] = "current"
    with open(corpus, "w", encoding="utf-8") as f:
        json.dump(definition_now, f)
    _c, d = run("derive", corpus, data)
    check("derive stays partial after the corpus page has read more documents", d.get("how") == "changed only", d)
    with open(os.path.join(data, "held.txt"), "a", encoding="utf-8") as f:
        f.write(rows["k5"]["key"] + "\n")
    _c, d = run("derive", corpus, data)
    check("derive works everything out again when what is put aside for testing changed", d.get("how") == "everything", d)
    code, r = catalogue("cut", corpus, data, "--out", os.path.join(tmp, "late"), "--which", "all")
    check("cut refuses a document the version list does not know", code == 1 and "not in the version list yet" in r.get("error", ""), r)


def main():
    tmp = tempfile.mkdtemp(prefix="versions-test-")
    try:
        law_tests(tmp)
        paper_tests(tmp)
        repeat_tests(tmp)
        catalogue_keys_test(tmp)
        stated_tests(tmp)
        derive_tests(tmp)
        cut_tests(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    failed = [n for n, ok in CHECKS if not ok]
    print("%d checks, %d failed" % (len(CHECKS), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
