"""versions.py: which records are one document at different times, which one is current, which have ended, which are copies.

It only READS the corpus. Everything it writes goes into one file, DIR/versions.db. Keys are catalogue.py's keys,
and the files are read by catalogue.py's own functions.

  python -I versions.py build  --def corpus.json --data DIR [--procs 4] [--catalogue DIR/catalogue.db] [--today YYYY-MM-DD]
  python -I versions.py status --def ... --data DIR [--by jurisdiction,source,doc_type,language] [--select sel.json]
  python -I versions.py derive --def ... --data DIR            states again from what versions.db holds; the corpus is not read
  python -I versions.py list   --def ... --data DIR [--state S] [--source X] [--jurisdiction J] [--doc-type T] [--dup]
                                                    [--language L] [--only dup|covered|repeat|stated|silence|licence|notice]
                                                    [--set in|held|out [--why REASON] [--select sel.json]]
                                                    [--q "words in the title"] [--limit 50] [--offset 0]
  python -I versions.py overview --def ... --data DIR [--select sel.json]   everything the page shows at once
  python -I versions.py tokens --def ... --data DIR --tokenizer FOLDER [--name N] [--per 300]   characters per token
  python -I versions.py work   --def ... --data DIR (--key K | --work W [--source X])
  python -I versions.py asat   --def ... --data DIR --date YYYY-MM-DD (--key K | --work W [--source X])
  python -I versions.py diff   --def ... --data DIR --key A --key B [--max 20]
  python -I versions.py keys   --def ... --data DIR --select sel.json [--limit N]
  python -I versions.py check  --def ... --data DIR

Progress is one JSON object per line; the last line is {"result": ...}. Exit code 0 means ok (for check: clean).
A file called STOP in DIR means "save and stop". A second build reads only files that are new or changed.

STATES  current | older version | ended | not yet in force | unknown. Decided in this order:
  1 the record says it ended                                          ended
  2 the record says a later text replaced it                          older version
  3 its valid_to is past            (a later version exists: older version, else)  ended
  4 its valid_from is in the future                                   not yet in force
  5 a later version of the same work exists                           older version
  6 the record says it is not yet in force (and no start date has passed)          not yet in force
  7 the rule lists its mark as unknown                                unknown
  8 it is missing from the newest edition of its series               unknown
  9 the record says it is in force, or the rule says silentMeans current           current
  otherwise                                                           unknown

THE RULES, in the corpus definition:

  "versions": {
    "sources": [ RULE, ... ],   the first rule that matches a record is its rule. The order of the source names is also
                                the order of preference between exact copies (earlier is kept).
    "overlaps": [ OVERLAP, ... ],
    "near": {"threshold": 0.85, "minWords": 60},
    "select": SELECTION,        what goes into training (below); leave it out to take everything
    "overrides": [ FACT, ... ], facts the owner states, applied after the rules
    "wordNotes": [ {"source": name, "word": value, "meaning": "...", "check": true, "note": "..."}, ... ]
                                only shown on the page: what a publisher's word means, and which readings to check
    "names": {source name: display name},          only shown on the page, in place of the source's id
    "jurisdictions": {code: {"as": code, "name": display name}}
                                only for the page, applied when the figures are read (nothing is read or worked out again):
                                "as" lists the code under another one; with "name" too its rows stay apart there under
                                that name; "name" alone renames the code. The selection still names the codes of the data.
  }

  RULE  {"name": "a source name",                    several rules may share a name (same source, different kinds)
         "match": {FIELD: VALUE or [VALUES], ...},   all must hold
         "work": [SPEC or [SPEC, SPEC], ...],        together the identity of the work; an inner list is "the first that
                                                     is filled". If any part is empty the record is its own work.
         "series": [SPEC, ...],                      a collection published as whole editions
         "order": [{"field": F, "kind": "year|number|date|list", "values": [...]}],   what orders the versions
         "label": "{issue|year}",                      the version as a person would say it
         "ended" / "older" / "notYet" / "current" / "unknown": CONDITION or [CONDITIONS] (any of them)
         "validFrom": FIELD or [FIELDS], "validTo": FIELD or [FIELDS]        (the first that is filled)
         "validToInclusive": true,                   valid_to is the last day of validity, not the first day after it
         "silentMeans": "current" | "unknown",       a statement about the publisher
         "mapAll": [FIELD, ...],                     check fails on a value of these that no condition covers
         "docType": SPEC,                            where doc_type comes from, when not from "doc_type"
         "skipLeading": FIELD,                       number of generated paragraphs at the start, left out of the wording
         "words": {FIELD: {value: STATE or "silent"}}}  what one exact value means; it beats the conditions on that field

  FACT       {"match": CONDITION or [CONDITIONS]     or "work": {"source": name, "name": work name}
              "state": STATE, "valid_from": "YYYY-MM-DD", "valid_to": "YYYY-MM-DD" (the last day it was in force),
              "replaced_by": "...", "note": "why", "source": "where the fact comes from"}
             A CONDITION here reads the fields versions.db already holds, and source, jurisdiction, doc_type, language,
             title and key. "ended" is given only to versions that had not already ended or been replaced; an end date
             that has not come yet leaves the state alone. Of two facts about one record the later in the list wins.
             A fact never changes a document's text.

  SPEC       "field" or {"field": "field", "pattern": "regex with one group", "optional": true}
  FIELD      a record field, "meta.x", "dates.x", "checks.x", or "head" (the first 600 characters of the text)
  CONDITION  {FIELD: VALUE or [VALUES], ...} all fields must hold. VALUE: text with * as a wildcard (case ignored),
             "re:..." a regular expression searched in the value, "" for empty, "*" for filled.

  OVERLAP  {"prefer": "source A", "over": "source B",
            "sameName": [field of A, field of B],    the records that name the same work (letters and digits compared)
            "ignore": ["the ", "re:..."],            leading words, or regular expressions, taken out of those names
            "atLeast": 0.8,                          A's text of that name must be at least this share of B's
            "where": CONDITION}                      only these records of B
  B's record is kept, gets covered_by = A, and can be left out by a selection.

SELECTION  {"states": [...], "duplicates": "drop|keep", "covered": "drop|keep", "unchangedRepeats": "drop|keep",
            "off": {"jurisdiction": [], "source": [], "doc_type": [], "language": [],
                    "within": [{"jurisdiction": J, "source": S}, {"jurisdiction": J, "doc_type": T}]},
            "history": "tagged|plain"}
  Missing keys: every state, keep everything, plain. "drop" never loses text: a copy, a covered record or a repeat is
  only left out when the record preferred over it is itself in the selection.

DERIVE  states, repeats and copies come from what build stored, so a change of silentMeans, of a word's meaning or of a
fact needs no reading of the corpus: only the works it touches are worked out again. A rule or fact that names a field
not stored yet needs a full read; check says so, and derive refuses.

WORDING  a hash of the text's letters and digits, lower-cased. NEAR  a 64-part min-hash of 5-word shingles
(5 characters for Chinese and Japanese), banded to find candidate pairs without comparing every record with every other.
"""
import argparse
import datetime
import heapq
import difflib
import json
import os
import re
import sqlite3
import sys
import time
import zlib
from array import array
from bisect import bisect_left
from collections import Counter, namedtuple
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from itertools import groupby
from operator import eq

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = 1  # raise when what build reads from a record changes: every file is then read again
STATES = ("current", "older version", "ended", "not yet in force", "unknown")
MARKS = ("ended", "older", "notYet", "current", "unknown")
BINS, BANDS, SHINGLE, NEIGHBOURS, PARTNERS = 64, 16, 5, 8, 3
CJK = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
TOKEN = re.compile(r"[%s]|[^\W_%s]+" % (CJK, CJK))
DATE = re.compile(r"(\d{4})-(\d\d)-(\d\d)")
BY_COLUMNS = ("jurisdiction", "source", "doc_type", "language")
ENGINE = 2  # raise when what derive writes changes: the next derive then works everything out again
MARK_LETTER = {"ended": "e", "older version": "o", "not yet in force": "t", "unknown": "u", "current": "c"}
# rule settings that only decide states: changing one needs no reading and no new grouping
STATE_KEYS = ("ended", "older", "notYet", "current", "unknown", "words", "silentMeans", "validToInclusive", "validFrom",
              "validTo", "mapAll", "note")
COLUMN_FIELDS = ("source", "jurisdiction", "doc_type", "language", "title", "key")  # a fact may name these: all stored
FACT_KEYS = ("match", "work", "state", "valid_from", "valid_to", "replaced_by", "note", "source")
BLOCK_KEYS = ("sources", "overlaps", "near", "select", "overrides", "wordNotes", "names", "jurisdictions")
DISPLAY_KEYS = ("names", "jurisdictions")  # how the page words things: no state and no selection depends on them
SILENT_WHY = "the record says nothing, and for this publisher that means in force"
NOTHING_WHY = "neither the record nor the rules say"
STATED_WHY = "stated in the corpus definition"
WORDS = {"jurisdiction": "jurisdiction", "source": "source", "doc_type": "document type", "language": "language"}
CUBE = ("jurisdiction", "source", "doc_type", "language", "state", "dup", "covered", "same", "licence_needed",
        "notice", "held", "unusable", "dup_by", "cov_by", "rep_by", "basis", "rule")
COLUMNS = ("key file line rule fields paras near wording title chars jurisdiction doc_type language licence_needed "
           "notice source work ver ver_label state why valid_from valid_to same_as dup_of covered_by dup covered same "
           "held unusable dup_by cov_by rep_by basis stated own").split()
NUMERIC = ("line", "rule", "chars", "licence_needed", "notice", "dup", "covered", "same", "held")


# ---------------------------------------------------------------- reading a corpus the way catalogue.py does
def the_reader():
    """catalogue.py: it sits beside this file in the Finetuner; a copy of this file elsewhere names its folder in
    FINETUNER_CORPUS. It is imported, not copied, so the two can never read a file differently."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    other = os.environ.get("FINETUNER_CORPUS")
    if other:
        sys.path.append(other)
        sys.dont_write_bytecode = True  # nothing is written into the other folder
    import catalogue
    return catalogue


reader = the_reader()
say, low_priority, read_lines, needs_licence = reader.say, reader.low_priority, reader.read_lines, reader.needs_licence
LINE_EXT, ADDED = reader.LINE_EXT, reader.ADDED


def digest(text, n=16):
    return reader.h(text, n)


def corpus_files(c, data):
    """(rel, path, kind) of the corpus's files, as catalogue.py lists them"""
    return reader.every_file(dict(c, kind=c.get("kind", "records")), data)


def record_key(r, rel, n, kind):
    return reader.record_doc(r, rel, n, kind)[0]


def record_text(r):
    return reader.record_doc(r, "", 0, "")[6]


# ---------------------------------------------------------------- the rules
def get(r, field):
    """a field of a record as text; a plain name is also looked for under "meta" """
    if field == "head":
        return record_text(r)[:600]
    node = r
    for part in field.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    if node is None and "." not in field and isinstance(r.get("meta"), dict):
        node = r["meta"].get(field)
    if node is None:
        return ""
    if isinstance(node, bool):
        return "true" if node else "false"
    if isinstance(node, (dict, list)):
        return json.dumps(node, ensure_ascii=False)[:600] if node else ""
    return str(node)


@lru_cache(maxsize=None)
def pattern_of(value):
    if value.startswith("re:"):
        return re.compile(value[3:], re.I | re.M), False
    return re.compile(".*".join(re.escape(p) for p in value.split("*")), re.I | re.S), True


def value_holds(have, want):
    if isinstance(want, list):
        return any(value_holds(have, w) for w in want)
    if isinstance(want, bool):
        return have.lower() == ("true" if want else "false")
    want = str(want)
    if want == "":
        return have == ""
    if not have:
        return False
    rx, whole = pattern_of(want)
    return bool(rx.fullmatch(have) if whole else rx.search(have))


def holds(fields, condition):
    if not condition:
        return False
    if isinstance(condition, list):
        return any(holds(fields, one) for one in condition)
    return all(value_holds(fields.get(f, ""), want) for f, want in condition.items())


def spec_value(fields, spec):
    """(value, may be empty) of a SPEC, or of the first filled one of a list"""
    if isinstance(spec, list):
        for one in spec:
            v, _ = spec_value(fields, one)
            if v:
                return v, False
        return "", all(isinstance(s, dict) and s.get("optional") for s in spec)
    if isinstance(spec, str):
        return fields.get(spec, ""), False
    v = fields.get(spec["field"], "")
    if v and spec.get("pattern"):
        m = re.search(spec["pattern"], v, re.I)
        v = (m.group(1) if m.lastindex else m.group(0)) if m else ""
    return v, bool(spec.get("optional"))


def as_list(x):
    return [] if x is None else x if isinstance(x, list) else [x]


def spec_fields(spec):
    for one in as_list(spec):
        if isinstance(one, list):
            yield from spec_fields(one)
        else:
            yield one["field"] if isinstance(one, dict) else one


def rule_fields(rule):
    out = set(rule.get("match", {}))
    for name in ("work", "series"):
        out.update(spec_fields(rule.get(name)))
    out.update(o["field"] for o in rule.get("order", []))
    for name in MARKS:
        for cond in as_list(rule.get(name)):
            out.update(cond)
    for name in ("validFrom", "validTo", "skipLeading", "docType"):
        out.update(spec_fields(rule.get(name)))
    out.update(rule.get("mapAll", []))
    out.update(rule.get("words") or {})
    for alternatives in re.findall(r"\{([^}]*)\}", rule.get("label", "")):
        out.update(alternatives.split("|"))
    return out


def overlap_fields(rules, source, side):
    out = set()
    for o in rules.get("overlaps", []):
        if o.get(side) == source:
            if o.get("sameName"):
                out.add(o["sameName"][0 if side == "prefer" else 1])
            if side == "over":
                for cond in as_list(o.get("where")):
                    out.update(cond)
    return out


def word_fields(rule):
    """the fields whose values are a publisher's status words"""
    out = set(rule.get("mapAll", [])) | set(rule.get("words") or {})
    return out | ({"status"} if "status" in rule_fields(rule) else set())


def facts(rules):
    return rules.get("overrides") or []


def fact_id(o):
    return digest(json.dumps([o.get("match"), o.get("work"), o.get("state"), o.get("valid_from"), o.get("valid_to")], sort_keys=True), 6)


def fact_fields(rules, source):
    """the record fields the facts need that the records of this source must therefore keep"""
    out = set()
    for o in facts(rules):
        for cond in as_list(o.get("match")):
            want = cond.get("source")
            if want is None or value_holds(source, want):
                out.update(f for f in cond if f not in COLUMN_FIELDS)
    return out


def read_fields(rules, ix):
    """every field build stores for a record of rule number ix"""
    rule = rules["sources"][ix]
    source = rule["name"]
    return rule_fields(rule) | overlap_fields(rules, source, "prefer") | overlap_fields(rules, source, "over") | fact_fields(rules, source)


def reading_of(rules):
    """what a read of the corpus stored: the parts of the rules that cannot change without reading it again"""
    rows = [[r.get("name"), r.get("match"), bool(r.get("work")), r.get("skipLeading"), r.get("docType")] for r in rules.get("sources", [])]
    return {"format": FORMAT, "minWords": rules.get("near", {}).get("minWords"), "rules": rows,
            "fields": [sorted(read_fields(rules, i)) for i in range(len(rows))]}


def needs_read(db, rules):
    """why the corpus has to be read again before states can be worked out, or "" when it does not"""
    stored = meta_get(db, "reading")
    if stored is None:  # built by the version before this one: its signature says whether the same rules still hold
        bare = {k: v for k, v in rules.items() if k != "overrides"}
        if meta_get(db, "signature") != signature(bare):
            return "the rules changed in a way that needs every file read again"
        stored = reading_of(bare)
    now = reading_of(rules)
    if stored["format"] != now["format"] or stored["minWords"] != now["minWords"] or stored["rules"] != now["rules"]:
        return "which records a rule takes, or how they are read, has changed"
    for i, fields in enumerate(now["fields"]):
        missing = sorted(set(fields) - set(stored["fields"][i]))
        if missing:
            return "the field %s of the rule %s is not stored yet" % (", ".join(missing), now["rules"][i][0])
    return ""


def rules_digest(rules):
    """what the states depend on: the selection, the near-pair level and the page's wording do not"""
    return digest(json.dumps({k: v for k, v in rules.items() if k not in ("select", "near") + DISPLAY_KEYS}, sort_keys=True))


def real_date(value):
    try:
        return datetime.date.fromisoformat(value).isoformat() == value and value < "2900"
    except (TypeError, ValueError):
        return False


def validate_facts(rules, names):
    bad = []
    if not isinstance(facts(rules), list):
        return ["overrides is a list"]
    for i, o in enumerate(facts(rules)):
        where = "stated fact %d" % (i + 1)
        if not isinstance(o, dict):
            bad.append(where + ": is one object")
            continue
        bad += ["%s: unknown setting %r" % (where, k) for k in o if k not in FACT_KEYS]
        if ("match" in o) == ("work" in o):
            bad.append(where + ": needs either match or work")
        elif "match" in o:
            conditions = as_list(o["match"])
            if not conditions or not all(isinstance(x, dict) and x for x in conditions):
                bad.append(where + ": match is a condition, or a list of them")
        else:
            w = o["work"]
            if not (isinstance(w, dict) and isinstance(w.get("name"), str) and w.get("name") and w.get("source") in names):
                bad.append(where + ": work needs the name of a source that has a rule, and the work's name")
        if o.get("state") not in STATES:
            bad.append(where + ": state is one of " + ", ".join(STATES))
        for k in ("valid_from", "valid_to"):
            if o.get(k) and not real_date(o[k]):
                bad.append("%s: %s is a date written YYYY-MM-DD" % (where, k))
        for k, what in (("note", "a note saying why"), ("source", "where the fact comes from")):
            if not (isinstance(o.get(k), str) and o[k].strip()):
                bad.append("%s: needs %s" % (where, what))
        if o.get("replaced_by") is not None and not isinstance(o["replaced_by"], str):
            bad.append(where + ": replaced_by is text")
    return bad


def validate_rules(rules):
    """problems of the rules block itself, without any data"""
    bad = []
    known = {"name", "match", "work", "series", "order", "label", "validFrom", "validTo", "validToInclusive",
             "silentMeans", "mapAll", "docType", "skipLeading", "note", "words"} | set(MARKS)
    names = set()
    bad += ["unknown setting %r in the versions block" % k for k in rules if k not in BLOCK_KEYS]
    for i, r in enumerate(rules.get("sources", [])):
        where = "rule %d (%s)" % (i + 1, r.get("name", "?"))
        if not r.get("name") or not isinstance(r.get("match"), dict) or not r.get("match"):
            bad.append(where + ": needs a name and a match")
        names.add(r.get("name"))
        bad += ["%s: unknown setting %r" % (where, k) for k in r if k not in known]
        for o in r.get("order", []):
            if o.get("kind") not in ("year", "number", "date", "list") or not o.get("field"):
                bad.append(where + ": order needs a field and a kind (year, number, date or list)")
            elif o["kind"] == "list" and not o.get("values"):
                bad.append(where + ": an order of kind list needs values")
        if r.get("silentMeans", "unknown") not in ("current", "unknown"):
            bad.append(where + ": silentMeans is current or unknown")
        words = r.get("words", {})
        if not isinstance(words, dict) or not all(isinstance(t, dict) and all(v in STATES or v == "silent" for v in t.values()) for t in words.values()):
            bad.append(where + ": words is {field: {value: a state or silent}}")
    bad += validate_facts(rules, names)
    if not all(isinstance(n, dict) and n.get("source") for n in rules.get("wordNotes", [])):
        bad.append("wordNotes: a list, each entry naming its source")
    names_given = rules.get("names", {})
    if not isinstance(names_given, dict) or not all(isinstance(v, str) and v.strip() for v in names_given.values()):
        bad.append("names: {source: the name to show}")
    places = rules.get("jurisdictions", {})
    if not isinstance(places, dict) or not all(isinstance(v, dict) and v and set(v) <= {"as", "name"} and
                                               all(isinstance(x, str) and x.strip() for x in v.values()) for v in places.values()):
        bad.append('jurisdictions: {code: {"as": the code to list it under, "name": the name to show}}')
    for o in rules.get("overlaps", []):
        for side in ("prefer", "over"):
            if o.get(side) not in names:
                bad.append("overlap: no rule is called %r" % o.get(side))
        if not o.get("sameName") and not o.get("where"):
            bad.append("overlap %s over %s: needs sameName or where" % (o.get("prefer"), o.get("over")))
    if rules.get("select") is not None:
        bad += validate_select(rules["select"])
    return bad


def signature(rules):
    """what decides how a file is read: when this changes every file is read again"""
    rows = []
    for r in rules.get("sources", []):
        rows.append([r.get("name"), r.get("match"), bool(r.get("work")), sorted(rule_fields(r)), r.get("skipLeading")])
    over = [[o.get("prefer"), o.get("over"), o.get("sameName"), sorted(f for c in as_list(o.get("where")) for f in c)] for o in rules.get("overlaps", [])]
    return digest(json.dumps([FORMAT, rows, over, rules.get("near", {}).get("minWords")], sort_keys=True))


def rule_of(r, rules):
    for i, rule in enumerate(rules.get("sources", [])):
        if all(value_holds(get(r, f), want) for f, want in rule.get("match", {}).items()):
            return i
    return -1


# ---------------------------------------------------------------- the read phase (worker processes)
def fingerprint(tokens, min_words):
    """64 minima of the shingle hashes, one per slice of the hash space, 16 bits each"""
    if len(tokens) < max(min_words, SHINGLE):
        return None
    words = " ".join(tokens).encode("utf-8", "replace").split(b" ")
    hashes = sorted(set(map(zlib.crc32, map(b" ".join, zip(*[words[i:] for i in range(SHINGLE)])))))
    sig = [None] * BINS
    width, n, at = (1 << 32) // BINS, len(hashes), 0
    for b in range(BINS):
        at = bisect_left(hashes, b * width, at)
        if at < n and hashes[at] < (b + 1) * width:
            sig[b] = hashes[at] & 0xFFFF
    for b in range(BINS):  # an empty slice borrows from the next filled one, so short texts can still be compared
        if sig[b] is None:
            for d in range(1, BINS):
                v = sig[(b + d) % BINS]
                if v is not None:
                    sig[b] = (v ^ (d * 40503)) & 0xFFFF
                    break
    return array("H", sig).tobytes()


def paragraph_marks(text):
    out = array("I")
    for p in text.split("\n"):
        p = p.strip()
        if p:
            out.append(zlib.crc32("".join(TOKEN.findall(p.lower())).encode("utf-8", "replace")))
            out.append(len(p))
    return out.tobytes()


def wording_body(r, rule, text):
    """the text without the generated paragraphs a rule's skipLeading names"""
    skip = get(r, rule["skipLeading"]) if rule and rule.get("skipLeading") else ""
    return "\n\n".join(text.split("\n\n")[int(skip):]) if skip.isdigit() and int(skip) else text


def read_record(r, key, rel, line, rule_ix, rules, min_words, title=None):
    text = record_text(r)
    rule = rules["sources"][rule_ix] if rule_ix >= 0 else None
    fields, body, source = {}, text, ""
    if rule:
        source = rule["name"]
        need = read_fields(rules, rule_ix)
        fields = {f: v for f, v in ((f, get(r, f)[:600]) for f in need) if v}
        body = wording_body(r, rule, text)
    tokens = TOKEN.findall(body.lower())
    wording = "".join(tokens)
    meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
    pick = lambda name: str(r.get(name) or meta.get(name) or "")
    doc_type = spec_value(fields, rule["docType"])[0] if rule and rule.get("docType") else ""
    return (key, rel, line, rule_ix, json.dumps(fields, ensure_ascii=False),
            paragraph_marks(body) if rule and rule.get("work") else None,
            fingerprint(tokens, min_words), digest(wording) if wording else "",
            (title or pick("title"))[:300], len(text), pick("jurisdiction")[:40], (doc_type or pick("doc_type"))[:120],
            pick("language")[:12], needs_licence(rel), 1 if pick("third_party_notice") else 0, source)


READ_COLUMNS = "key file line rule fields paras near wording title chars jurisdiction doc_type language licence_needed notice source".split()


def read_file(job):
    rel, path, kind, data, rules = job
    min_words = int(rules.get("near", {}).get("minWords", 60))
    rows, bad = [], 0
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
                        bad += 1
                        continue
                    rows.append(read_record(r, record_key(r, rel, n, kind), rel, n, rule_of(r, rules), rules, min_words))
        else:
            text = document_text(data, rel, path)
            if text is None:
                bad += 1
            else:
                r = {"text": text, "path": rel}
                rows.append(read_record(r, rel, rel, 0, rule_of(r, rules), rules, min_words, os.path.basename(rel)))
    except Exception as e:  # noqa: BLE001  one bad file never stops a build
        return rel, [], 0, "%s: %s" % (type(e).__name__, str(e)[:200])
    return rel, rows, bad, None


def document_text(data, rel, path):
    """a whole-file document (folder corpora); None when there is no text to be had"""
    text, _title, flag = reader.document_text(data, rel, path)
    return None if flag else text


# ---------------------------------------------------------------- the database
def open_db(data, write=False):
    path = os.path.join(data, "versions.db")
    if not write and not os.path.exists(path):
        raise SystemExit("there is no versions.db yet: run build first")
    os.makedirs(data, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    if write:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        cols = ", ".join("key TEXT PRIMARY KEY" if c == "key" else "%s BLOB" % c if c in ("paras", "near")
                         else "%s INT NOT NULL DEFAULT 0" % c if c in NUMERIC else "%s TEXT NOT NULL DEFAULT ''" % c for c in COLUMNS)
        db.executescript("""
            CREATE TABLE IF NOT EXISTS docs(%s);
            CREATE INDEX IF NOT EXISTS docs_file ON docs(file);
            CREATE TABLE IF NOT EXISTS files(file TEXT PRIMARY KEY, size INT, mtime INT);
            CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS near_pairs(a TEXT, b TEXT, similarity REAL);
            CREATE TABLE IF NOT EXISTS words(source TEXT, field TEXT, value TEXT, state TEXT, n INT);
        """ % cols)
        have = {r[1] for r in db.execute("PRAGMA table_info(docs)")}
        for c in COLUMNS:  # a database made before these columns existed gains them without being built again
            if c not in have:
                db.execute("ALTER TABLE docs ADD COLUMN %s TEXT NOT NULL DEFAULT ''" % c)
        db.commit()
    return db


def meta_get(db, k, default=None):
    row = db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return json.loads(row[0]) if row else default


def meta_set(db, k, v):
    db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (k, json.dumps(v, ensure_ascii=False)))


def stop_asked(data):
    return os.path.exists(os.path.join(data, "STOP"))


class Stop(Exception):
    pass


def keys_in(path):
    """the keys of an excluded.txt or held.txt, read the way catalogue.py reads them"""
    out = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("{"):
                    try:
                        out.add(json.loads(line)["key"])
                    except (ValueError, KeyError):
                        pass
                elif line:
                    out.add(line)
    return out


# ---------------------------------------------------------------- build
def cmd_build(c, a):
    rules = c.get("versions") or {}
    bad = validate_rules(rules)
    if bad:
        raise SystemExit("the rules are wrong: " + "; ".join(bad[:8]))
    if c.get("kind", "records") == "papers":
        raise SystemExit("a papers corpus keeps its own catalogue; versions.py reads records and folder corpora")
    if not os.path.isdir(c["path"]):
        raise SystemExit("the corpus folder does not exist: %s" % c["path"])
    db = open_db(a.data, write=True)
    t0 = time.time()
    try:
        if stop_asked(a.data):
            raise Stop()
        read, files, problems = build_read(c, a, db, rules)
        info = derive_states(c, a, db, rules, read)
        near = build_near(a, db, rules)
        meta_set(db, "built", now_utc())
        db.commit()
    except Stop:
        db.commit()
        db.close()
        return {"ok": True, "stopped": True, "finished": False, "note": "a STOP file is in the data folder; run build again to carry on"}
    n = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    size = os.path.getsize(os.path.join(a.data, "versions.db"))
    return {"ok": True, "files": files, "files_read": read, "documents": n, "near_pairs": near, "file_errors": problems[:20],
            "states": info["how"], "seconds": round(time.time() - t0, 1), "db_bytes": size}


def cmd_derive(c, a):
    """states again from what versions.db holds: no file of the corpus is opened"""
    rules = c.get("versions") or {}
    bad = validate_rules(rules)
    if bad:
        raise SystemExit("the rules are wrong: " + "; ".join(bad[:8]))
    if not os.path.exists(os.path.join(a.data, "versions.db")):
        raise SystemExit("there is no versions.db yet: run build first")
    db = open_db(a.data, write=True)
    t0 = time.time()
    try:
        complete = meta_get(db, "read_complete")
        if complete is False or (complete is None and meta_get(db, "built") is None):
            raise SystemExit("the corpus has not been read to the end: run build first")
        why = needs_read(db, rules)
        if why:
            raise SystemExit("this change needs every file read again (run build): " + why)
        info = derive_states(c, a, db, rules, 0)
    except Stop:
        db.close()
        return {"ok": True, "stopped": True, "finished": False, "note": "a STOP file is in the data folder; run derive again"}
    db.close()
    return dict({"ok": True, "seconds": round(time.time() - t0, 1)}, **info)


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def build_read(c, a, db, rules):
    why = needs_read(db, rules) if meta_get(db, "signature") is not None else "nothing has been read yet"
    known = {f: (s, m) for f, s, m in db.execute("SELECT file, size, mtime FROM files")}
    if why:
        known = {}
        db.execute("DELETE FROM files")
    meta_set(db, "signature", signature(rules))
    jobs, seen, stats = [], set(), {}
    for rel, path, kind in corpus_files(c, a.data):
        st = os.stat(path)
        seen.add(rel)
        stats[rel] = (st.st_size, int(st.st_mtime))
        if known.get(rel) != stats[rel]:
            jobs.append((rel, path, kind, a.data, rules))
    gone = [f for f, in db.execute("SELECT DISTINCT file FROM docs") if f not in seen]
    for f in gone:
        db.execute("DELETE FROM docs WHERE file=?", (f,))
        db.execute("DELETE FROM files WHERE file=?", (f,))
    say(stage="read", step=0, of=len(jobs), unchanged=len(seen) - len(jobs), removed=len(gone))
    if jobs or gone:
        meta_set(db, "applied", None)
        meta_set(db, "read_complete", False)
        meta_set(db, "near", None)
        # what every record is sure to hold from here on: files not read again keep at least as much as this plan asks
        meta_set(db, "reading", reading_of(rules))
    db.commit()
    procs = max(1, a.procs)
    problems, done, records, last = [], 0, 0, time.time()
    t0 = time.time()
    insert = "INSERT OR REPLACE INTO docs(%s) VALUES(%s)" % (",".join(READ_COLUMNS), ",".join("?" * len(READ_COLUMNS)))
    collided = meta_get(db, "collided", 0) if len(jobs) < len(seen) else 0

    def keep(result):
        nonlocal done, records, last, collided
        rel, rows, bad, error = result
        done += 1
        if error:
            problems.append([rel, error])
        else:
            db.execute("DELETE FROM docs WHERE file=?", (rel,))
            before = db.total_changes
            db.executemany(insert, rows)
            collided += max(0, len(rows) - len({r[0] for r in rows}))
            db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (rel,) + stats[rel])
            records += db.total_changes - before
        if time.time() - last > 5 or done == len(jobs):
            db.commit()
            last = time.time()
            say(stage="read", step=done, of=len(jobs), records=records, progress=round(70 * done / max(1, len(jobs))), seconds=round(time.time() - t0))
        if stop_asked(a.data):
            raise Stop()

    if len(jobs) < 4 or procs == 1:
        for j in jobs:
            keep(read_file(j))
    else:
        with ProcessPoolExecutor(procs, initializer=low_priority) as ex:
            waiting, queue = set(), iter(jobs)
            try:
                while True:
                    for j in queue:  # a few at a time, so results never pile up in memory
                        waiting.add(ex.submit(read_file, j))
                        if len(waiting) >= procs * 2:
                            break
                    if not waiting:
                        break
                    ready, waiting = wait(waiting, return_when=FIRST_COMPLETED)
                    for f in ready:
                        keep(f.result())
            except Stop:
                for f in waiting:
                    f.cancel()
                raise
    meta_set(db, "collided", collided)
    meta_set(db, "file_errors", problems[:200])
    meta_set(db, "read_complete", True)
    db.commit()
    return len(jobs) + len(gone), len(seen), problems


def iso(value):
    """a date, or "" (a far-future year is a publisher's way of saying "no end") """
    m = DATE.match(value or "")
    return m.group(0) if m and int(m.group(1)) < 2900 else ""


def version_key(fields, order):
    parts, raw = [], []
    for o in order:
        v, _ = spec_value(fields, o)
        raw.append(v)
        if o["kind"] == "date":
            part = iso(v)
        elif o["kind"] == "list":
            part = next(("%04d" % i for i, w in enumerate(o["values"]) if value_holds(v, w)), "") if v else ""
        else:
            part = ".".join(x.zfill(12) for x in re.findall(r"\d+", v))
        parts.append(part)
    return ("|".join(parts) if any(parts) else ""), " ".join(x for x in raw if x)


def label_of(fields, rule, raw):
    template = rule.get("label")
    if not template:
        return raw
    return re.sub(r"\{([^}]*)\}", lambda m: next((fields[f] for f in m.group(1).split("|") if fields.get(f)), ""), template).strip()


def marks_of(fields, rule):
    """the letters of the conditions a record meets; a word the owner gave a meaning beats the conditions on its field"""
    said, rest = "", fields
    for field, table in (rule.get("words") or {}).items():
        value = fields.get(field, "").lower()
        state = next((s for w, s in table.items() if w.lower() == value), None) if value else None
        if state is not None:
            rest = {k: v for k, v in rest.items() if k != field}
            said += MARK_LETTER.get(state, "")
    return "".join(m[2] if m == "notYet" else m[0] for m in MARKS if holds(rest, rule.get(m))) + said


def derive_record(row, rule, rank):
    """one record's identity, order, marks and dates under its rule"""
    key, fields = row[1], json.loads(row[3] or "{}")
    work, ver, label, series, marks, vf, vt = key, "", "", "", "", "", ""
    silent = "unknown"
    if rule:
        silent = rule.get("silentMeans", "unknown")
        parts = [spec_value(fields, s) for s in rule.get("work", [])]
        if parts and all(v or optional for v, optional in parts) and any(v for v, _ in parts):
            work = " | ".join(v for v, _ in parts)
        ver, raw = version_key(fields, rule.get("order", []))
        label = label_of(fields, rule, raw)
        series = " | ".join(v for v, _ in (spec_value(fields, s) for s in rule.get("series", [])) if v)
        marks = marks_of(fields, rule)
        vf = next((iso(fields.get(f, "")) for f in as_list(rule.get("validFrom")) if iso(fields.get(f, ""))), "")
        vt = next((iso(fields.get(f, "")) for f in as_list(rule.get("validTo")) if iso(fields.get(f, ""))), "")
    inclusive = 1 if rule and rule.get("validToInclusive") else 0
    return fields, (row[0], rank, work, ver, label, series, marks, vf, vt, silent, inclusive)


def is_past(vt, inclusive, today):
    return bool(vt) and (vt < today if inclusive else vt <= today)


def decide(marks, vf, vt, inclusive, later, behind, silent, today):
    """-> (state, why)"""
    if "e" in marks:
        return "ended", "the record says it ended"
    if "o" in marks:
        return "older version", "the record says a later text replaced it"
    if is_past(vt, inclusive, today):
        return ("older version" if later else "ended"), "its validity ended on " + vt
    if vf and vf > today:
        return "not yet in force", "it starts on " + vf
    if later:
        return "older version", "a later version of the work is in the corpus"
    if "t" in marks and not vf:
        return "not yet in force", "the record says so"
    if "u" in marks:
        return "unknown", "the record's mark does not say whether it is in force"
    if behind:
        return "unknown", "it is not in the newest edition of its series"
    if "c" in marks:
        return "current", "the record says it is in force"
    if silent == "current":
        return "current", SILENT_WHY
    return "unknown", NOTHING_WHY


# ---- facts the owner states
def fact_holds(o, row):
    """row: key, source, jurisdiction, doc_type, language, title, work, fields"""
    if "work" in o:
        return row["source"] == o["work"]["source"] and row["work"] == o["work"]["name"]

    def field(name):
        if name == "source":
            return row["source"]
        value = row["fields"].get(name, "")
        return value or (row[name] if name in COLUMN_FIELDS else "")

    return any(all(value_holds(field(f), want) for f, want in cond.items()) for cond in as_list(o["match"]))


def with_fact(state, why, vf, vt, o, today):
    """what the rules said, and then the stated fact about this record (o may be None)
    -> (state, why, valid_from, valid_to, basis, stated, own)"""
    basis = "silence" if why == SILENT_WHY else "quiet" if why == NOTHING_WHY else ""
    if o is None or (o["state"] == "ended" and state in ("ended", "older version")):  # it had ended or been replaced before
        return state, why, vf, vt, basis, "", ""
    own = json.dumps([state, vf, vt])  # what the rules alone said: asat answers for days before the stated end with it
    start, end = o.get("valid_from") or vf, o.get("valid_to") or ""
    if o["state"] == "ended":
        if end and vt and vt < end:
            end = vt
        if end and end >= today:  # the stated last day has not passed yet
            return state, why, start, end, "stated", fact_id(o), own
        return "ended", STATED_WHY, start, end or vt, "stated", fact_id(o), own
    return o["state"], STATED_WHY, start, end or vt, "stated", fact_id(o), own


# ---- the parts both a full pass and a partial pass use, so that the two cannot come to differ
Rec = namedtuple("Rec", "rid key rank work ver series marks vf vt silent inclusive wording source jurisdiction doc_type "
                        "language licence_needed unusable fact")


def work_states(group, newest, today, rules):
    """the records of one work, in version order then by key -> [[record, state, why, same_as, rep_by, vf, vt, basis, stated, own]]"""
    starts = [x.ver for x in group if x.ver and not (x.vf > today or ("t" in x.marks and not x.vf))]
    top = max(starts) if starts else ""
    work_top = max(x.ver for x in group)
    results = []
    for x in group:
        behind = bool(x.series) and work_top < newest.get((x.rank, x.series), "")
        state, why = decide(x.marks, x.vf, x.vt, x.inclusive, bool(top) and x.ver < top, behind, x.silent, today)
        o = facts(rules)[x.fact] if x.fact >= 0 else None
        state, why, vf, vt, basis, stated, own = with_fact(state, why, x.vf, x.vt, o, today)
        results.append([x, state, why, "", "", vf, vt, basis, stated, own])
    if len(group) > 1:
        by_wording = {}
        for res in results:  # group is in version order, so the first seen is the earliest
            if res[0].wording:
                by_wording.setdefault(res[0].wording, []).append(res)
        for same in by_wording.values():
            if len(same) < 2:
                continue
            for res in same[1:]:
                res[3] = same[0][0].key
            best = sorted(same, key=lambda s: s[0].key)
            best.sort(key=lambda s: s[0].ver, reverse=True)
            best.sort(key=lambda s: s[1] != "current")  # keep the current one, else the latest
            before = set()
            for res in best:
                x = res[0]
                res[4] = join_entries(before)
                before.add(entry(res[1], x.source, x.jurisdiction, x.doc_type, x.language, x.licence_needed, x.unusable))
    return results


def copies_of(members):
    """records of one wording, ordered by (licence needed, rank, key); each (rank, work, key, rowid, entry)
    -> [(dup_of, dup_by, rowid)] for those that are copies of an earlier work's record"""
    units = {}
    for m in members:
        units.setdefault((m[0], m[1]), []).append(m)
    out, first, before = [], None, set()
    for unit in units.values():
        if first is not None:
            out.extend((first, join_entries(before), m[3]) for m in unit)
        else:
            first = unit[0][2]
        before.update(m[4] for m in unit)
    return out


def covered_of(o, preferred, others):
    """preferred: (fields, state, source, jurisdiction, doc_type, language, licence, chars, unusable) of the side that is kept;
    others: (rowid, fields, chars) of the side that may be covered -> [(cov_by, rowid)]"""
    ignore = o.get("ignore", [])
    names = o.get("sameName")
    have, sizes, anyone = {}, Counter(), set()
    for fields, state, source, jur, dt, lang, lic, chars, why in preferred:
        name = norm_name(json.loads(fields).get(names[0], ""), ignore) if names else ""
        e = entry(state, source, jur, dt, lang, lic, why)
        anyone.add(e)
        if name:
            have.setdefault(name, set()).add(e)
            sizes[name] += chars
    losers, lost = {}, Counter()
    for rid, fields, chars in others:
        fields = json.loads(fields)
        if o.get("where") and not holds(fields, o["where"]):
            continue
        name = norm_name(fields.get(names[1], ""), ignore) if names else ""
        if names and name not in have:
            continue
        if not names and not anyone:
            continue
        losers.setdefault(name, []).append(rid)
        lost[name] += chars
    out = []
    for name, rids in losers.items():
        if names and o.get("atLeast") and sizes[name] < o["atLeast"] * lost[name]:
            continue
        cov = join_entries(have[name] if names else anyone)
        out.extend((cov, rid) for rid in rids)
    return out


def entry(state, source, jurisdiction, doc_type, language, lic, unusable):
    """what a selection needs to know about the record preferred over another"""
    return "\x1f".join((state, source, jurisdiction, doc_type, language, str(lic), unusable))


def join_entries(entries):
    return "\x1e".join(sorted(entries))


def norm_name(name, ignore):
    low = " ".join((name or "").lower().split())
    for word in ignore:
        if word.startswith("re:"):
            low = re.sub(word[3:], "", low)
        elif low.startswith(word.lower()):
            low = low[len(word):]
    return "".join(TOKEN.findall(low))


def rank_of(rules):
    ranks = {}
    for i, r in enumerate(rules.get("sources", [])):
        ranks.setdefault(r["name"], i)
    return ranks


# ---- which pass is needed
def outside(c, a, catalogue):
    """what the states take from outside versions.db and the rules: what the catalogue holds back and what is put aside
    for testing. By content, not by file size: a scan that only adds documents leaves a partial pass possible."""
    back = []
    if os.path.exists(catalogue):
        uri = "file:%s?immutable=1" % os.path.abspath(catalogue).replace("%", "%25").replace("?", "%3f").replace("#", "%23").replace("\\", "/")
        cat = sqlite3.connect(uri, uri=True)
        back = sorted(cat.execute("SELECT key, problem FROM docs WHERE problem IS NOT NULL"))
        cat.close()
    return [digest(json.dumps(x)) for x in ([c.get("heldOneIn"), c.get("kind")], back, sorted(keys_in(os.path.join(a.data, "held.txt"))))]


def derive_states(c, a, db, rules, read):
    """states, repeats, copies and overlaps. Works out only what changed when that is certain to give the same answer."""
    if meta_get(db, "reading") is None:  # a database from the version before this one: note what its read stored
        meta_set(db, "reading", reading_of({k: v for k, v in rules.items() if k != "overrides"}))
    today = a.today or time.strftime("%Y-%m-%d", time.gmtime())
    catalogue = a.catalogue or os.path.join(a.data, "catalogue.db")
    around = outside(c, a, catalogue)
    wanted = {k: v for k, v in rules.items() if k not in ("select", "near") + DISPLAY_KEYS}
    applied = meta_get(db, "applied")
    had = meta_get(db, "rules_applied")
    old_today = meta_get(db, "today")
    same = (not read and applied is not None and had is not None and meta_get(db, "engine") == ENGINE and meta_get(db, "around") == around)
    if same and had == wanted and old_today == today:
        say(stage="rules", progress=92, unchanged=True)
        info = {"how": "unchanged", "recomputed": 0}
    elif same and can_patch(had, wanted):
        info = {"how": "changed only", "recomputed": patch_states(c, a, db, rules, had, today, old_today)}
    else:
        if had is not None and not can_patch(had, wanted):
            meta_set(db, "near", None)  # which records belong together may have changed: the next build compares them again
        apply_rules(c, a, db, rules, today, catalogue)
        info = {"how": "everything", "recomputed": db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]}
    if info["how"] != "unchanged":
        meta_set(db, "applied", [rules_digest(rules), around[0], today, around[1:]])
        meta_set(db, "rules_applied", wanted)
        meta_set(db, "around", around)
        meta_set(db, "engine", ENGINE)
        meta_set(db, "today", today)
        meta_set(db, "derived", now_utc())
        db.commit()
    return info


def can_patch(had, wanted):
    """true when the only differences are ones that decide states: nothing about which records belong together"""
    a, b = had.get("sources", []), wanted.get("sources", [])
    if len(a) != len(b) or any(had.get(k) != wanted.get(k) for k in ("overlaps",)):
        return False
    plain = lambda r: {k: v for k, v in r.items() if k not in STATE_KEYS}
    return all(plain(x) == plain(y) for x, y in zip(a, b))


def apply_rules(c, a, db, rules, today, catalogue):
    """everything, from what the read phase stored; readers see the old result until commit"""
    t0 = time.time()
    say(stage="rules", progress=71)
    src_rules = rules.get("sources", [])
    ranks = rank_of(rules)
    db.execute("PRAGMA temp_store=FILE")
    db.executescript("""
        DROP TABLE IF EXISTS temp.t; DROP TABLE IF EXISTS temp.res; DROP TABLE IF EXISTS temp.unusable; DROP TABLE IF EXISTS temp.w;
        CREATE TEMP TABLE t(rid INTEGER PRIMARY KEY, rank INT, work TEXT, ver TEXT, ver_label TEXT, series TEXT, marks TEXT,
            vf TEXT, vt TEXT, silent TEXT, inclusive INT, fact INT);
        CREATE TEMP TABLE res(rid INTEGER PRIMARY KEY, state TEXT DEFAULT '', why TEXT DEFAULT '', same_as TEXT DEFAULT '',
            rep_by TEXT DEFAULT '', dup_of TEXT DEFAULT '', dup_by TEXT DEFAULT '', covered_by TEXT DEFAULT '', cov_by TEXT DEFAULT '',
            vf TEXT DEFAULT '', vt TEXT DEFAULT '', basis TEXT DEFAULT '', stated TEXT DEFAULT '', own TEXT DEFAULT '');
        CREATE TEMP TABLE w(rid INT, source TEXT, field TEXT, value TEXT);
        CREATE TEMP TABLE unusable(k TEXT PRIMARY KEY, why TEXT);
    """)
    if os.path.exists(catalogue):  # what catalogue.py will not train on whatever the selection says
        uri = "file:%s?immutable=1" % os.path.abspath(catalogue).replace("%", "%25").replace("?", "%3f").replace("#", "%23").replace("\\", "/")
        cat = sqlite3.connect(uri, uri=True)
        db.executemany("INSERT OR IGNORE INTO temp.unusable VALUES(?,?)", cat.execute("SELECT key, problem FROM docs WHERE problem IS NOT NULL"))
        cat.close()

    # 1: every record on its own
    matched, filled, unmapped, values = Counter(), Counter(), Counter(), Counter()
    fact_matched = Counter()
    stated = facts(rules)
    words_of = [sorted(word_fields(r)) for r in src_rules]
    last = 0
    while True:
        chunk = db.execute("SELECT rowid, key, rule, fields, source, jurisdiction, doc_type, language, title FROM docs "
                           "WHERE rowid>? ORDER BY rowid LIMIT 20000", (last,)).fetchall()
        if not chunk:
            break
        last = chunk[-1][0]
        out, words = [], []
        for row in chunk:
            ix = row[2]
            rule = src_rules[ix] if 0 <= ix < len(src_rules) else None
            fields, derived = derive_record(row, rule, ranks.get(rule["name"], 9999) if rule else 9999)
            matched[ix] += 1
            for f in fields:
                filled[(ix, f)] += 1
            if rule:
                count_rule(rule, ix, fields, unmapped, values)
                words.extend((row[0], rule["name"], f, fields[f]) for f in words_of[ix] if fields.get(f))
            which = -1
            if stated:
                about = {"key": row[1], "source": row[4], "jurisdiction": row[5], "doc_type": row[6], "language": row[7],
                         "title": row[8], "work": derived[2], "fields": fields}
                for n, o in enumerate(stated):
                    if fact_holds(o, about):
                        fact_matched[fact_id(o)] += 1
                        which = n  # the later of two facts about one record wins
            out.append(derived + (which,))
        db.executemany("INSERT INTO temp.t VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", out)
        db.executemany("INSERT INTO temp.w VALUES(?,?,?,?)", words)
    say(stage="rules", progress=75, records=sum(matched.values()), seconds=round(time.time() - t0))
    if stop_asked(a.data):
        db.rollback()
        raise Stop()
    db.execute("CREATE INDEX temp.t_work ON t(rank, work)")

    # 2: the newest edition of every series
    newest = {(rank, series): ver for rank, series, ver in db.execute("SELECT rank, series, MAX(ver) FROM temp.t WHERE series<>'' GROUP BY rank, series")}
    meta_set(db, "newest", [[k[0], k[1], v] for k, v in sorted(newest.items())])

    # 3: one work at a time: states, unchanged versions, and which of several identical versions to keep
    cursor = db.execute("SELECT d.rowid, d.key, t.rank, t.work, t.ver, t.series, t.marks, t.vf, t.vt, t.silent, t.inclusive, d.wording, "
                        "d.source, d.jurisdiction, d.doc_type, d.language, d.licence_needed, COALESCE(u.why,''), t.fact "
                        "FROM temp.t t JOIN docs d ON d.rowid=t.rid LEFT JOIN temp.unusable u ON u.k=d.key ORDER BY t.rank, t.work, t.ver, d.key")
    out, versioned = [], Counter()
    put = "INSERT INTO temp.res(rid,state,why,same_as,rep_by,vf,vt,basis,stated,own) VALUES(?,?,?,?,?,?,?,?,?,?)"
    for _key, group in groupby(map(Rec._make, cursor), key=lambda x: (x.rank, x.work)):
        group = list(group)
        if len(group) > 1:
            versioned[group[0].source] += 1
        out.extend((r[0].rid,) + tuple(r[1:]) for r in work_states(group, newest, today, rules))
        if len(out) >= 20000:
            db.executemany(put, out)
            out = []
    db.executemany(put, out)
    say(stage="rules", progress=80, seconds=round(time.time() - t0))

    # 4: identical wording in different works
    db.execute("CREATE INDEX IF NOT EXISTS docs_wording ON docs(wording)")
    db.execute("DROP TABLE IF EXISTS temp.shared")
    db.execute("CREATE TEMP TABLE shared(w TEXT PRIMARY KEY)")
    db.execute("INSERT INTO temp.shared SELECT d.wording FROM docs d JOIN temp.t t ON t.rid=d.rowid WHERE d.wording<>'' "
               "GROUP BY d.wording HAVING COUNT(*)>1 AND (MIN(t.rank)<>MAX(t.rank) OR MIN(t.work)<>MAX(t.work))")
    cursor = db.execute("SELECT d.wording, d.licence_needed, t.rank, d.key, t.work, d.rowid, r.state, d.source, d.jurisdiction, d.doc_type, "
                        "d.language, COALESCE(u.why,'') FROM temp.shared s CROSS JOIN docs d ON d.wording=s.w JOIN temp.t t ON t.rid=d.rowid "
                        "JOIN temp.res r ON r.rid=d.rowid LEFT JOIN temp.unusable u ON u.k=d.key ORDER BY d.wording, d.licence_needed, t.rank, d.key")
    out = []
    for _wording, group in groupby(cursor, key=lambda x: x[0]):
        out.extend(copies_of([(x[2], x[4], x[3], x[5], entry(x[6], x[7], x[8], x[9], x[10], x[1], x[11])) for x in group]))
    db.executemany("UPDATE temp.res SET dup_of=?, dup_by=? WHERE rid=?", out)
    say(stage="rules", progress=84, seconds=round(time.time() - t0))

    # 5: declared overlaps between sources
    overlap_counts = []
    db.execute("CREATE INDEX IF NOT EXISTS docs_source ON docs(source)")
    for o in rules.get("overlaps", []):
        preferred = db.execute("SELECT d.fields, r.state, d.source, d.jurisdiction, d.doc_type, d.language, d.licence_needed, d.chars, COALESCE(u.why,'') "
                               "FROM docs d JOIN temp.res r ON r.rid=d.rowid LEFT JOIN temp.unusable u ON u.k=d.key WHERE d.source=?", (o["prefer"],))
        others = db.execute("SELECT rowid, fields, chars FROM docs WHERE source=?", (o["over"],))
        out = covered_of(o, preferred, others)
        db.executemany("UPDATE temp.res SET covered_by=?, cov_by=? WHERE rid=?", [(o["prefer"], cov, rid) for cov, rid in out])
        overlap_counts.append([o["prefer"], o["over"], len(out)])
    say(stage="rules", progress=87, seconds=round(time.time() - t0))
    if stop_asked(a.data):
        db.rollback()
        raise Stop()

    # 6: into the table, in one pass
    held_listed = keys_in(os.path.join(a.data, "held.txt"))
    one_in = int(c.get("heldOneIn") or (20 if c.get("kind") == "folder" else 100))
    db.create_function("held", 1, lambda k: 1 if k in held_listed or (one_in > 0 and int(digest(k, 8), 16) % one_in == 0) else 0, deterministic=True)
    for name in ("docs_state", "docs_pick", "docs_type", "docs_dup", "docs_work", "docs_source", "docs_wording"):
        db.execute("DROP INDEX IF EXISTS %s" % name)
    db.execute("UPDATE docs SET work=t.work, ver=t.ver, ver_label=t.ver_label, valid_from=r.vf, valid_to=r.vt, state=r.state, why=r.why, "
               "same_as=r.same_as, rep_by=r.rep_by, dup_of=r.dup_of, dup_by=r.dup_by, covered_by=r.covered_by, cov_by=r.cov_by, "
               "basis=r.basis, stated=r.stated, own=r.own, "
               "dup=(r.dup_of<>''), covered=(r.covered_by<>''), same=(r.same_as<>''), held=held(docs.key), "
               "unusable=COALESCE((SELECT why FROM temp.unusable u WHERE u.k=docs.key),'') "
               "FROM temp.t t, temp.res r WHERE t.rid=docs.rowid AND r.rid=docs.rowid")
    say(stage="rules", progress=90, seconds=round(time.time() - t0))
    for sql in ("docs_work ON docs(source, work)", "docs_wording ON docs(wording)", "docs_state ON docs(state, source)",
                "docs_pick ON docs(jurisdiction, source, state)", "docs_type ON docs(doc_type)", "docs_dup ON docs(source) WHERE dup=1",
                "docs_source ON docs(source, state)"):
        db.execute("CREATE INDEX IF NOT EXISTS %s" % sql)
    db.execute("DROP TABLE IF EXISTS cube")
    db.execute("CREATE TABLE cube AS SELECT %s, COUNT(*) AS n, SUM(chars) AS chars FROM docs GROUP BY %s" % (", ".join(CUBE), ", ".join(CUBE)))
    db.execute("DELETE FROM words")
    db.execute("INSERT INTO words SELECT w.source, w.field, w.value, r.state, COUNT(*) FROM temp.w w JOIN temp.res r ON r.rid=w.rid "
               "GROUP BY w.source, w.field, w.value, r.state")

    meta_set(db, "versioned_works", dict(versioned))
    meta_set(db, "overlaps", overlap_counts)
    meta_set(db, "fact_matched", {fact_id(o): fact_matched[fact_id(o)] for o in stated})
    meta_set(db, "rule_matched", [matched[i] for i in range(len(src_rules))])
    meta_set(db, "unmatched", matched[-1])
    meta_set(db, "rule_filled", [sorted(f for (ix, f), n in filled.items() if ix == i and n) for i in range(len(src_rules))])
    meta_set(db, "rule_marked", [sorted(m for (ix, m) in values if ix == i) for i in range(len(src_rules))])
    meta_set(db, "unmapped", [[s, f, v, n] for (s, f, v), n in unmapped.most_common(100)])
    meta_set(db, "catalogue", catalogue if os.path.exists(catalogue) else "")
    db.commit()
    db.executescript("DROP TABLE temp.t; DROP TABLE temp.res; DROP TABLE temp.unusable; DROP TABLE temp.shared; DROP TABLE temp.w;")
    say(stage="rules", progress=93, seconds=round(time.time() - t0))


def count_rule(rule, ix, fields, unmapped, values):
    """what check reports about a rule: which of its conditions any record meets, and values nothing covers"""
    said = {f: {w.lower() for w in table} for f, table in (rule.get("words") or {}).items()}
    for f in rule.get("mapAll", []):
        v = fields.get(f, "")
        if v and v.lower() not in said.get(f, ()) and not any(value_holds(v, cond[f]) for m in MARKS for cond in as_list(rule.get(m)) if f in cond):
            unmapped[(rule["name"], f, v)] += 1
    for m in MARKS:
        if rule.get(m) and holds(fields, rule[m]):
            values[(ix, m)] += 1


def rows_of_fact(db, o):
    """the rowids one stated fact is about"""
    if "work" in o:
        return [r for r, in db.execute("SELECT rowid FROM docs WHERE source=? AND work=?", (o["work"]["source"], o["work"]["name"]))]
    select = "SELECT rowid, key, source, jurisdiction, doc_type, language, title, work, fields FROM docs"
    conditions = as_list(o["match"])
    if all("source" in cond for cond in conditions):  # the index finds them without reading the whole table
        names = [s for s, in db.execute("SELECT DISTINCT source FROM docs") if any(value_holds(s, cond["source"]) for cond in conditions)]
        rows = db.execute(select + " WHERE source IN (%s)" % ",".join("?" * len(names)), names)
    else:
        rows = db.execute(select)
    out = []
    for r in rows:
        about = dict(zip(("key", "source", "jurisdiction", "doc_type", "language", "title", "work"), r[1:8]), fields=json.loads(r[8] or "{}"))
        if fact_holds(o, about):
            out.append(r[0])
    return out


def patch_states(c, a, db, rules, had, today, old_today):
    """only the works a change can touch, then the copies and covered records that looked at their states -> records looked at"""
    t0 = time.time()
    say(stage="rules", progress=72)
    src_rules = rules.get("sources", [])
    ranks = rank_of(rules)
    changed = sorted({r["name"] for r, was in zip(src_rules, had.get("sources", []))
                      if any(r.get(k) != was.get(k) for k in STATE_KEYS if k != "note")})
    old_facts, new_facts = had.get("overrides") or [], facts(rules)
    text = lambda o: json.dumps(o, sort_keys=True)
    if [text(o) for o in old_facts] == [text(o) for o in new_facts]:
        moved_facts = []
    else:
        same = {text(o) for o in old_facts} & {text(o) for o in new_facts}
        kept_in_order = [text(o) for o in old_facts if text(o) in same] == [text(o) for o in new_facts if text(o) in same]
        moved_facts = [o for o in old_facts + new_facts if not kept_in_order or text(o) not in same]

    db.execute("PRAGMA temp_store=FILE")
    db.executescript("""
        DROP TABLE IF EXISTS temp.aff; DROP TABLE IF EXISTS temp.wk; DROP TABLE IF EXISTS temp.ww; DROP TABLE IF EXISTS temp.ch;
        CREATE TEMP TABLE aff(rid INTEGER PRIMARY KEY);
        CREATE TEMP TABLE wk(source TEXT, work TEXT, PRIMARY KEY(source, work));
        CREATE TEMP TABLE ww(w TEXT PRIMARY KEY);
        CREATE TEMP TABLE ch(rid INTEGER PRIMARY KEY);
    """)
    add = lambda rids: db.executemany("INSERT OR IGNORE INTO temp.aff VALUES(?)", ((r,) for r in rids))
    if changed:
        db.execute("INSERT OR IGNORE INTO temp.aff SELECT rowid FROM docs WHERE source IN (%s)" % ",".join("?" * len(changed)), changed)
    matched = meta_get(db, "fact_matched", {})
    for o in moved_facts:
        rids = rows_of_fact(db, o)
        add(rids)
    for o in new_facts:
        if o in moved_facts or fact_id(o) not in matched:
            matched[fact_id(o)] = len(rows_of_fact(db, o))
    if old_today != today:  # only a date between the two days can turn a state
        lo, hi = sorted((old_today, today))
        db.execute("INSERT OR IGNORE INTO temp.aff SELECT rowid FROM docs WHERE (valid_from>=? AND valid_from<=?) OR (valid_to>=? AND valid_to<=?) "
                   "OR stated<>''", (lo, hi, lo, hi))
    db.execute("INSERT OR IGNORE INTO temp.wk SELECT d.source, d.work FROM temp.aff a CROSS JOIN docs d ON d.rowid=a.rid")
    say(stage="rules", progress=76, works=db.execute("SELECT COUNT(*) FROM temp.wk").fetchone()[0], seconds=round(time.time() - t0))

    newest = {(rank, series): ver for rank, series, ver in meta_get(db, "newest", [])}
    cursor = db.execute("SELECT d.rowid, d.key, d.rule, d.fields, d.source, d.jurisdiction, d.doc_type, d.language, d.title, d.wording, "
                        "d.licence_needed, d.unusable, d.state, d.why, d.valid_from, d.valid_to, d.rep_by, d.basis, d.stated, d.own, d.work "
                        "FROM temp.wk w CROSS JOIN docs d ON d.source=w.source AND d.work=w.work ORDER BY d.source, d.work, d.ver, d.key")
    now = ("state", "why", "rep_by", "valid_from", "valid_to", "basis", "stated", "own")
    changes, turned = {}, {}  # rid -> {column: value}; rid -> (rule, fields, old state, new state) where the state changed
    recount, unmapped, values, words = set(changed), Counter(), Counter(), Counter()
    looked = 0

    def finish(rows):
        records, before, more = [], {}, {}
        for row in rows:
            ix = row[2]
            rule = src_rules[ix] if 0 <= ix < len(src_rules) else None
            rank = ranks.get(rule["name"], 9999) if rule else 9999
            fields, d = derive_record(row, rule, rank)
            about = {"key": row[1], "source": row[4], "jurisdiction": row[5], "doc_type": row[6], "language": row[7],
                     "title": row[8], "work": d[2], "fields": fields}
            which = -1
            for n, o in enumerate(new_facts):
                if fact_holds(o, about):
                    which = n
            records.append(Rec(row[0], row[1], rank, d[2], d[3], d[5], d[6], d[7], d[8], d[9], d[10], row[9], row[4], row[5],
                               row[6], row[7], row[10], row[11], which))
            before[row[0]] = dict(zip(now, (row[12], row[13], row[16], row[14], row[15], row[17], row[18], row[19])))
            more[row[0]] = (rule, ix, fields)
        records.sort(key=lambda x: (x.ver, x.key))
        for x, state, why, _same, rep_by, vf, vt, basis, stated, own in work_states(records, newest, today, rules):
            rule, ix, fields = more[x.rid]
            new = dict(zip(now, (state, why, rep_by, vf, vt, basis, stated, own)))
            diff = {k: v for k, v in new.items() if before[x.rid][k] != v}
            if diff:
                changes[x.rid] = diff
            if x.source in recount:  # its words and the rule's figures are counted afresh
                if rule:
                    count_rule(rule, ix, fields, unmapped, values)
                    words.update((x.source, f, fields[f], state) for f in word_fields(rule) if fields.get(f))
            elif "state" in diff and rule:
                for f in word_fields(rule):
                    if fields.get(f):
                        words[(x.source, f, fields[f], before[x.rid]["state"])] -= 1
                        words[(x.source, f, fields[f], state)] += 1
            if "state" in diff:
                turned[x.rid] = x.source
                if x.wording:
                    db.execute("INSERT OR IGNORE INTO temp.ww VALUES(?)", (x.wording,))

    for _key, group in groupby(cursor, key=lambda x: (x[4], x[20])):  # one (source, work) at a time
        rows = list(group)
        finish(rows)
        looked += len(rows)
    say(stage="rules", progress=82, records=looked, states_changed=len(turned), seconds=round(time.time() - t0))

    # copies across works whose preferred record changed state
    cursor = db.execute("SELECT d.wording, d.licence_needed, d.source, d.key, d.work, d.rowid, d.state, d.jurisdiction, d.doc_type, "
                        "d.language, d.unusable, d.dup_by FROM temp.ww w CROSS JOIN docs d ON d.wording=w.w ORDER BY d.wording")
    for _wording, group in groupby(cursor, key=lambda x: x[0]):
        group = sorted(group, key=lambda x: (x[1], ranks.get(x[2], 9999), x[3]))
        had_by = {x[5]: x[11] for x in group}
        members = [(ranks.get(x[2], 9999), x[4], x[3], x[5],
                    entry(changes.get(x[5], {}).get("state", x[6]), x[2], x[7], x[8], x[9], x[1], x[10])) for x in group]
        for _of, by, rid in copies_of(members):
            if had_by[rid] != by:
                changes.setdefault(rid, {})["dup_by"] = by

    cube = Counter()
    db.executemany("INSERT OR IGNORE INTO temp.ch VALUES(?)", ((r,) for r in changes))
    pick = "SELECT %s, d.chars FROM temp.ch h CROSS JOIN docs d ON d.rowid=h.rid" % ", ".join("d." + x for x in CUBE)
    for row in db.execute(pick):
        cube[row[:-1], "n"] -= 1
        cube[row[:-1], "chars"] -= row[-1]
    update(db, changes)

    # covered records whose preferred source has a record that changed state
    overs = {o["over"] for o in rules.get("overlaps", []) if o["prefer"] in set(turned.values())}
    covered = {}
    for o in rules.get("overlaps", []):
        if o["over"] not in overs:
            continue
        preferred = db.execute("SELECT fields, state, source, jurisdiction, doc_type, language, licence_needed, chars, unusable FROM docs WHERE source=?", (o["prefer"],))
        others = db.execute("SELECT rowid, fields, chars FROM docs WHERE source=?", (o["over"],))
        covered.update((rid, cov) for cov, rid in covered_of(o, preferred, others))
    late = {}
    for rid, cov in covered.items():
        if db.execute("SELECT cov_by FROM docs WHERE rowid=?", (rid,)).fetchone()[0] != cov:
            late[rid] = {"cov_by": cov}
    fresh = [r for r in late if r not in changes]
    for rid in fresh:  # not counted out above: their columns are still the old ones
        row = db.execute("SELECT %s, chars FROM docs WHERE rowid=?" % ", ".join(CUBE), (rid,)).fetchone()
        cube[row[:-1], "n"] -= 1
        cube[row[:-1], "chars"] -= row[-1]
        db.execute("INSERT OR IGNORE INTO temp.ch VALUES(?)", (rid,))
    update(db, late)
    for row in db.execute(pick):
        cube[row[:-1], "n"] += 1
        cube[row[:-1], "chars"] += row[-1]
    patch_cube(db, cube)

    # the word table and the figures check reports
    if changed:
        db.execute("DELETE FROM words WHERE source IN (%s)" % ",".join("?" * len(changed)), changed)
    table = Counter()
    for s, f, v, state, n in db.execute("SELECT source, field, value, state, n FROM words"):
        table[(s, f, v, state)] += n
    table.update(words)  # a Counter adds, so the falls of records that left a state are taken off
    db.execute("DELETE FROM words")
    db.executemany("INSERT INTO words VALUES(?,?,?,?,?)", [k + (n,) for k, n in table.items() if n > 0])
    if changed:
        marked = meta_get(db, "rule_marked", [])
        for i, r in enumerate(src_rules):
            if r["name"] in recount:
                marked[i] = sorted(m for (ix, m) in values if ix == i)
        meta_set(db, "rule_marked", marked)
        kept = [x for x in meta_get(db, "unmapped", []) if x[0] not in recount]
        meta_set(db, "unmapped", (kept + [[s, f, v, n] for (s, f, v), n in unmapped.most_common(100)])[:100])
    meta_set(db, "fact_matched", {fact_id(o): matched.get(fact_id(o), 0) for o in new_facts})
    db.commit()
    db.executescript("DROP TABLE temp.aff; DROP TABLE temp.wk; DROP TABLE temp.ww; DROP TABLE temp.ch;")
    say(stage="rules", progress=93, seconds=round(time.time() - t0))
    return looked


def update(db, changes):
    """changes: rowid -> {column: value}; rows that change the same columns go together"""
    groups = {}
    for rid, diff in changes.items():
        columns = tuple(sorted(diff))
        groups.setdefault(columns, []).append([diff[k] for k in columns] + [rid])
    for columns, rows in groups.items():
        db.executemany("UPDATE docs SET %s WHERE rowid=?" % ", ".join("%s=?" % k for k in columns), rows)


def patch_cube(db, delta):
    """take the changed records out of the summary table and put them back as they are now"""
    keys = {k for k, _what in delta}
    if not any(delta.values()):
        return
    table = {row[:-2]: [row[-2], row[-1]] for row in db.execute("SELECT %s, n, chars FROM cube" % ", ".join(CUBE))}
    for k in keys:
        box = table.setdefault(k, [0, 0])
        box[0] += delta[k, "n"]
        box[1] += delta[k, "chars"]
    db.execute("DELETE FROM cube")
    db.executemany("INSERT INTO cube VALUES(%s)" % ",".join("?" * (len(CUBE) + 2)), [k + tuple(v) for k, v in table.items() if v[0]])


def build_near(a, db, rules):
    """pairs of different works whose wording is nearly the same; reported, never acted on"""
    threshold = float(rules.get("near", {}).get("threshold", 0.85))
    if meta_get(db, "near") == threshold:
        return db.execute("SELECT COUNT(*) FROM near_pairs").fetchone()[0]
    t0 = time.time()
    rids, works, sigs = array("q"), array("q"), bytearray()
    ids = {}
    for rid, source, work, sig in db.execute("SELECT rowid, source, work, near FROM docs WHERE near IS NOT NULL AND dup=0 AND same=0"):
        rids.append(rid)
        works.append(ids.setdefault((source, work), len(ids)))
        sigs += sig
    del ids
    n, width = len(rids), BINS * 2
    best = [None] * n
    halves = memoryview(sigs).cast("H") if n else []
    quads = memoryview(sigs).cast("Q") if n else []
    per_band = BINS // BANDS // 4  # how many 8-byte words one band spans
    say(stage="near", step=0, of=BANDS, documents=n)
    for band in range(BANDS if n else 0):
        column = quads[band * per_band::width // 8].tolist()
        order = sorted(range(n), key=column.__getitem__)
        start = 0
        for end in range(1, n + 1):
            if end < n and column[order[end]] == column[order[start]]:
                continue
            if end - start > 1:
                bucket = sorted(order[start:end], key=lambda i: bytes(sigs[i * width:(i + 1) * width]))
                for at, i in enumerate(bucket):
                    for j in bucket[at + 1:at + 1 + NEIGHBOURS]:
                        if works[i] == works[j]:
                            continue
                        x, y = (i, j) if i < j else (j, i)
                        have = best[x]
                        if have is not None and y in have:
                            continue
                        sim = sum(map(eq, halves[x * BINS:(x + 1) * BINS], halves[y * BINS:(y + 1) * BINS])) / BINS
                        if sim < threshold:
                            continue
                        for p, q in ((x, y), (y, x)):
                            if best[p] is None:
                                best[p] = {}
                            best[p][q] = sim
                            if len(best[p]) > PARTNERS:
                                del best[p][min(best[p], key=best[p].get)]
            start = end
        say(stage="near", step=band + 1, of=BANDS, progress=93 + round(6 * (band + 1) / BANDS), seconds=round(time.time() - t0))
        if stop_asked(a.data):
            raise Stop()
    pairs = {}
    for i, partners in enumerate(best):
        for j, sim in (partners or {}).items():
            pairs[(min(i, j), max(i, j))] = sim
    key_of = {}
    wanted = sorted({rids[i] for p in pairs for i in p})
    for at in range(0, len(wanted), 900):
        part = wanted[at:at + 900]
        key_of.update(db.execute("SELECT rowid, key FROM docs WHERE rowid IN (%s)" % ",".join("?" * len(part)), part))
    db.execute("DELETE FROM near_pairs")
    db.executemany("INSERT INTO near_pairs VALUES(?,?,?)", ((key_of[rids[i]], key_of[rids[j]], round(s, 4)) for (i, j), s in sorted(pairs.items())))
    db.execute("CREATE INDEX IF NOT EXISTS near_a ON near_pairs(a)")
    db.execute("CREATE INDEX IF NOT EXISTS near_b ON near_pairs(b)")
    meta_set(db, "near", threshold)
    db.commit()
    return len(pairs)


# ---------------------------------------------------------------- the selection: one place for what goes into training
SELECT_DEFAULTS = {"states": list(STATES), "duplicates": "keep", "covered": "keep", "unchangedRepeats": "keep",
                   "off": {}, "history": "plain"}


def validate_select(sel):
    bad = []
    if not isinstance(sel, dict):
        return ["select is one object"]
    bad += ["select: unknown setting %r" % k for k in sel if k not in SELECT_DEFAULTS]
    states = sel.get("states", [])
    if not isinstance(states, list) or any(s not in STATES for s in states):
        bad.append("select.states: a list out of " + ", ".join(STATES))
    elif "states" in sel and not states:
        bad.append("select.states is empty: nothing would be trained on")
    for k in ("duplicates", "covered", "unchangedRepeats"):
        if sel.get(k, "keep") not in ("drop", "keep"):
            bad.append("select.%s is drop or keep" % k)
    if sel.get("history", "plain") not in ("tagged", "plain"):
        bad.append("select.history is tagged or plain")
    off = sel.get("off", {})
    if not isinstance(off, dict) or any(k not in BY_COLUMNS + ("within",) or not isinstance(v, list) for k, v in off.items()):
        bad.append("select.off: lists under " + ", ".join(BY_COLUMNS + ("within",)))
    elif not all(isinstance(x, dict) and len(x) == 2 and "jurisdiction" in x and ("source" in x or "doc_type" in x)
                 and all(isinstance(v, str) for v in x.values()) for x in off.get("within", [])):
        bad.append("select.off.within: each entry names a jurisdiction and either a source or a doc_type")
    return bad


def selection_of(c, path=""):
    """--select wins over the corpus's "select"; missing keys change nothing"""
    if path:
        with open(path, encoding="utf-8-sig") as f:
            sel = json.load(f)
    else:
        sel = (c.get("versions") or {}).get("select") or {}
    bad = validate_select(sel)
    if bad:
        raise SystemExit("; ".join(bad))
    return dict(SELECT_DEFAULTS, **sel)


def select_sql(db, c, sel):
    """THE one place a selection becomes SQL over versions' docs (or cube) columns.
    -> (where, args, reason, reason_args): "where" is true for what goes in; "reason" is a CASE giving why a row is out
    (NULL when it is in). Registers one SQL function on db. catalogue.py's cut uses this same function."""
    states = set(sel["states"])
    off = {k: set(sel.get("off", {}).get(k, [])) for k in BY_COLUMNS}
    within = {}  # "source" or "doc_type" -> {(jurisdiction, value)}: a row switched off inside one country only
    for x in sel.get("off", {}).get("within", []):
        other = "source" if "source" in x else "doc_type"
        within.setdefault(other, set()).add((x["jurisdiction"], x[other]))
    licence = c.get("licenceNeeded", "exclude") != "include"
    languages = set(c.get("languages") or [])

    @lru_cache(maxsize=None)
    def kept(entries):
        """is any of the preferred records itself in the selection?"""
        for e in entries.split("\x1e"):
            state, source, jur, dt, lang, lic, unusable = e.split("\x1f")
            if (state in states and not unusable and not (licence and lic == "1") and source not in off["source"]
                    and jur not in off["jurisdiction"] and dt not in off["doc_type"] and lang not in off["language"]
                    and (jur, source) not in within.get("source", ()) and (jur, dt) not in within.get("doc_type", ())
                    and (not languages or lang in languages)):
                return 1
        return 0

    db.create_function("sel_kept", 1, kept, deterministic=True)
    tests = []  # (condition that puts a row OUT, its args, the reason)
    tests.append(("unusable<>''", [], "'left out by the catalogue: ' || unusable"))
    if licence:
        tests.append(("licence_needed=1", [], "'licence needed: not included in this corpus'"))
    if languages:
        tests.append(("language NOT IN (%s)" % ",".join("?" * len(languages)), sorted(languages), "'language not in the corpus'"))
    for col in BY_COLUMNS:
        if off[col]:
            tests.append(("%s IN (%s)" % (col, ",".join("?" * len(off[col]))), sorted(off[col]), "'%s switched off'" % WORDS[col]))
    for col, pairs in sorted(within.items()):
        pairs = sorted(pairs)
        tests.append(("(%s)" % " OR ".join(["(jurisdiction=? AND %s=?)" % col] * len(pairs)), [x for p in pairs for x in p],
                      "'%s switched off'" % WORDS[col]))
    if states != set(STATES):
        tests.append(("state NOT IN (%s)" % ",".join("?" * len(states)), sorted(states), "'state not chosen: ' || state"))
    if sel["duplicates"] == "drop":
        tests.append(("(dup_by<>'' AND sel_kept(dup_by))", [], "'duplicate'"))
    if sel["covered"] == "drop":
        tests.append(("(cov_by<>'' AND sel_kept(cov_by))", [], "'covered by another source'"))
    if sel["unchangedRepeats"] == "drop":
        tests.append(("(rep_by<>'' AND sel_kept(rep_by))", [], "'unchanged repeat'"))
    where = " AND ".join("NOT (%s)" % t for t, _, _ in tests)
    reason = "CASE %s END" % " ".join("WHEN %s THEN %s" % (t, why) for t, _, why in tests)
    args = [x for _, ar, _ in tests for x in ar]
    return where, args, reason, list(args)


def history_line(state, valid_from, valid_to, ver_label):
    """the line catalogue.py adds to a record's header when the selection says history: tagged ("" for a current record)"""
    if state == "current" or not state:
        return ""
    words = {"older version": "older version", "ended": "ended (no longer in force, or withdrawn)",
             "not yet in force": "not yet in force", "unknown": "not known whether in force"}[state]
    out = "state: " + words
    if state == "not yet in force":
        if valid_from:
            out += ", from " + valid_from
    elif valid_from and valid_to:
        out += ", in force %s to %s" % (valid_from, valid_to)
    elif valid_from:
        out += ", in force from " + valid_from
    elif valid_to:
        out += ", until " + valid_to
    if ver_label and not (valid_from or valid_to):
        out += " (version %s)" % ver_label
    return out


def tags(db, keys):
    """{key: history line} for the given keys, those that need one"""
    out = {}
    keys = list(keys)
    for at in range(0, len(keys), 900):
        part = keys[at:at + 900]
        for k, state, vf, vt, label in db.execute("SELECT key, state, valid_from, valid_to, ver_label FROM docs WHERE key IN (%s)" % ",".join("?" * len(part)), part):
            line = history_line(state, vf, vt, label)
            if line:
                out[k] = line
    return out


# ---------------------------------------------------------------- what the page asks
def built(db):
    if meta_get(db, "built") is None:
        raise SystemExit("the build has not finished: run build again")
    if meta_get(db, "rules_applied") is None:
        raise SystemExit("the version list was made by an earlier version of this program, or is not worked out yet: run derive")


def amount():
    return {"records": 0, "chars": 0}


def add(box, n, chars, ratio=None):
    box["records"] += n
    box["chars"] += chars or 0
    if ratio is not None:  # tokens are an estimate: this group's characters times the measured tokens per character
        box["tokens"] = box.get("tokens", 0) + (chars or 0) * ratio


def new_group(with_select):
    g = {"records": 0, "chars": 0, "states": {s: amount() for s in STATES}, "duplicates": amount(), "covered": amount(),
         "unchangedRepeats": amount(), "licenceNeeded": amount(), "notice": amount(),
         "stated": amount(), "statedStates": {}, "bySilence": amount()}  # how much rests on a stated fact, or on silence
    if with_select:
        g.update({"in": amount(), "out": amount(), "why": {}, "heldForTesting": amount()})
    return g


def tally(g, row, n, chars, why, held, ratio=None):
    add(g, n, chars, ratio)
    add(g["states"][row["state"]], n, chars, ratio)
    for col, name in (("dup", "duplicates"), ("covered", "covered"), ("same", "unchangedRepeats"), ("licence_needed", "licenceNeeded"), ("notice", "notice")):
        if row[col]:
            add(g[name], n, chars, ratio)
    if row["basis"] == "stated":
        add(g["stated"], n, chars, ratio)
        g["statedStates"][row["state"]] = g["statedStates"].get(row["state"], 0) + n
    elif row["basis"] == "silence":
        add(g["bySilence"], n, chars, ratio)
    if "in" in g:
        if why is None:
            add(g["in"], n, chars, ratio)
            if held:
                add(g["heldForTesting"], n, chars, ratio)
        else:
            add(g["out"], n, chars, ratio)
            add(g["why"].setdefault(why, amount()), n, chars, ratio)


def token_ratios(db):
    """(tokens per character by language, the figure for a language that was not sampled), or None before tokens ran"""
    have = meta_get(db, "tokens")
    if not have or not have.get("languages"):
        return None
    by = {k: v["tokens"] / v["chars"] for k, v in have["languages"].items() if v["chars"]}
    chars = sum(v["chars"] for v in have["languages"].values())
    return (by, sum(v["tokens"] for v in have["languages"].values()) / chars) if chars else None


def rounded(node):
    if isinstance(node, dict):
        return {k: round(v) if k == "tokens" else rounded(v) for k, v in node.items()}
    return [rounded(v) for v in node] if isinstance(node, list) else node


def grouping(block, db):
    """the "jurisdictions" map against the codes the corpus holds, whatever their case
    -> {code: (the code it is listed under, the code again when its rows stay apart there, else "")}"""
    given = {k.lower(): v for k, v in (block.get("jurisdictions") or {}).items()}
    if not given:
        return {}
    held = {code.lower(): code for code, in db.execute("SELECT DISTINCT jurisdiction FROM cube")}
    out = {}
    for low, code in held.items():
        entry = given.get(low) or {}
        under = held.get(entry.get("as", "").lower(), entry.get("as")) or code
        out[code] = (under, code if under != code and entry.get("name") else "")
    return out


def breakdown(c, a, db, by, sel, grouped=False):
    """records and characters per state for every group, at every level, from the summary table. grouped: countries
    are put together as the definition's "jurisdictions" says, and each group names the codes that are in it"""
    unknown = [b for b in by if b not in BY_COLUMNS]
    if unknown:
        raise SystemExit("--by takes " + ", ".join(BY_COLUMNS))
    reason, args = "NULL", []
    if sel is not None:
        _where, _a, reason, args = select_sql(db, c, sel)
    total, tree = new_group(sel is not None), {}
    ratios = token_ratios(db)
    places = grouping(c.get("versions") or {}, db) if grouped else {}

    def key_of(row, depth):
        """(value, part) of a row at one level of the tree"""
        value = row[by[depth]]
        if by[depth] == "jurisdiction":
            return places.get(value, (value, ""))[0], ""
        apart = "jurisdiction" in by[:depth]
        return value, places.get(row["jurisdiction"], ("", ""))[1] if apart else ""

    def ratio_of(row):
        return None if ratios is None else ratios[0].get(row["language"], ratios[1])

    def put(row, n, chars, why):
        tally(total, row, n, chars, why, row["held"], ratio_of(row))
        level = tree
        for depth in range(len(by)):
            key = key_of(row, depth)
            node = level.get(key)
            if node is None:
                node = level[key] = (new_group(sel is not None), {}, set())
            tally(node[0], row, n, chars, why, row["held"], ratio_of(row))
            if grouped:
                node[2].add(row["jurisdiction"])
            level = node[1]

    names = list(CUBE) + ["n", "chars"]
    for values in db.execute("SELECT %s, n, chars, %s FROM cube" % (", ".join(CUBE), reason), args):
        row = dict(zip(names, values))
        put(row, row["n"], row["chars"], values[-1])

    def listed_docs(keys):
        """(row, chars, why) of the named documents: a short list of the owner's own, taken off the summary here"""
        keys = sorted(keys)
        for at in range(0, len(keys), 900):
            part = keys[at:at + 900]
            sql = "SELECT %s, chars, %s, key FROM docs WHERE key IN (%s)" % (", ".join(CUBE), reason, ",".join("?" * len(part)))
            for values in db.execute(sql, args + part):
                yield dict(zip(CUBE, values)), values[len(CUBE)], values[len(CUBE) + 1], values[-1]

    if sel is not None:
        excluded = keys_in(os.path.join(a.data, "excluded.txt"))
        for row, chars, why, _key in listed_docs(excluded):
            if why is None:
                r = ratio_of(row)
                for g in [total] + path_groups(tree, by, row, key_of):
                    add(g["in"], -1, -chars, None if r is None else r)
                    add(g["out"], 1, chars, r)
                    add(g["why"].setdefault("excluded by you", amount()), 1, chars, r)
                    if row["held"]:
                        add(g["heldForTesting"], -1, -chars, r)
        # documents put aside for testing since the states were worked out (a cut can add some)
        for row, chars, why, key in listed_docs(keys_in(os.path.join(a.data, "held.txt")) - excluded):
            if why is None and not row["held"]:
                for g in [total] + path_groups(tree, by, row, key_of):
                    add(g["heldForTesting"], 1, chars, ratio_of(row))

    def listed(level, depth):
        out = []
        for (value, part), (g, below, codes) in sorted(level.items(), key=lambda kv: -kv[1][0]["records"]):
            item = dict({"key": {by[depth]: value}}, **g)
            if grouped:
                item["codes"] = sorted(codes)
            if part:
                item["part"] = part
            if below:
                item["groups"] = listed(below, depth + 1)
            out.append(item)
        return out

    return rounded({"by": by, "total": total, "groups": listed(tree, 0) if by else []})


def path_groups(tree, by, row, key_of):
    out, level = [], tree
    for depth in range(len(by)):
        g, level, _codes = level[key_of(row, depth)]
        out.append(g)
    return out


def cmd_status(c, a):
    db = open_db(a.data)
    built(db)
    by = [b.strip() for b in a.by.split(",") if b.strip()]
    base = {"ok": True, "built": meta_get(db, "built"), "today": meta_get(db, "today")}
    catalogue = meta_get(db, "catalogue")
    if catalogue and os.path.exists(catalogue) and os.path.getmtime(catalogue) > os.path.getmtime(os.path.join(a.data, "versions.db")):
        base["note"] = "the catalogue was scanned after this build: run build again"
    if by or a.select:
        sel = selection_of(c, a.select) if a.select or (c.get("versions") or {}).get("select") is not None else None
        out = dict(base, **breakdown(c, a, db, by or ["source"], sel))
        if sel is not None:
            out["select"] = sel
        return out
    total = breakdown(c, a, db, ["source"], None)
    versioned = meta_get(db, "versioned_works", {})
    sources = []
    for g in total["groups"]:
        name = g["key"]["source"]
        sources.append({"source": name, "records": g["records"], "chars": g["chars"],
                        "states": {s: v["records"] for s, v in g["states"].items()}, "duplicates": g["duplicates"]["records"],
                        "covered": g["covered"]["records"], "worksWithVersions": versioned.get(name, 0)})
    t = total["total"]
    block = c.get("versions") or {}
    return dict(base, total={"records": t["records"], "chars": t["chars"], "states": t["states"],
                             "stated": t["stated"]["records"], "bySilence": t["bySilence"]["records"],
                             "duplicates": t["duplicates"]["records"], "covered": t["covered"]["records"],
                             "worksWithVersions": sum(versioned.values())},
                sources=sources, overrides=stated_facts(db, block),
                **{"stated in the corpus definition": t["stated"]["records"]}, nearPairs=db.execute("SELECT COUNT(*) FROM near_pairs").fetchone()[0])


def fact_info(o):
    return {"id": fact_id(o), "state": o.get("state"), "valid_from": o.get("valid_from") or "", "valid_to": o.get("valid_to") or "",
            "replaced_by": o.get("replaced_by") or "", "note": o.get("note") or "", "source": o.get("source") or ""}


def stated_facts(db, block):
    """the facts of the corpus definition, each with the number of records it matched"""
    matched = meta_get(db, "fact_matched", {})
    return [dict(fact_info(o), match=o.get("match"), work=o.get("work"), matched=matched.get(fact_id(o), 0)) for o in facts(block)]


LIST_COLUMNS = ("key source jurisdiction doc_type language work ver_label state why valid_from valid_to same_as dup_of covered_by "
                "title chars licence_needed notice basis held stated").split()
ONLY = {"dup": "dup=1", "covered": "covered=1", "repeat": "same=1", "stated": "basis='stated'", "silence": "basis='silence'",
        "licence": "licence_needed=1", "notice": "notice=1"}


def cmd_list(c, a):
    db = open_db(a.data)
    built(db)
    where, args = [], []
    for col, value in (("state", a.state), ("source", a.source), ("doc_type", a.doc_type), ("language", a.language)):
        if value:
            where.append(col + "=?")
            args.append("" if value == "(none)" else value)
    if a.jurisdiction:  # one code, or several with commas: the page's countries can be made of more than one
        codes = ["" if x == "(none)" else x for x in a.jurisdiction.split(",")]
        where.append("jurisdiction IN (%s)" % ",".join("?" * len(codes)))
        args += codes
    if a.dup:
        where.append("dup=1")
    if a.only:
        where.append(ONLY[a.only])
    for word in a.q.split():
        where.append("title LIKE ? ESCAPE '\\'")
        args.append("%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    left, left_args = "NULL", []
    if a.set or a.select:
        chosen, chosen_args, reason, reason_args = select_sql(db, c, selection_of(c, a.select))
        for table, name in (("excl", "excluded.txt"), ("put_aside", "held.txt")):
            db.execute("CREATE TEMP TABLE %s(k TEXT PRIMARY KEY)" % table)
            db.executemany("INSERT OR IGNORE INTO temp.%s VALUES(?)" % table, ((k,) for k in keys_in(os.path.join(a.data, name))))
        excl, aside = "key IN (SELECT k FROM temp.excl)", "(held=1 OR key IN (SELECT k FROM temp.put_aside))"
        left = "CASE WHEN %s IS NOT NULL THEN %s WHEN %s THEN 'excluded by you' END" % (reason, reason, excl)
        left_args = reason_args + reason_args
        if a.set in ("in", "held"):
            where += ["(%s)" % chosen, "NOT " + excl, aside if a.set == "held" else "NOT " + aside]
            args += chosen_args
        elif a.set == "out":
            if a.why == "excluded by you":
                where += ["(%s)" % chosen, excl]
                args += chosen_args
            elif a.why:
                where.append("(%s) = ?" % reason)
                args += reason_args + [a.why]
            else:
                where.append("(NOT (%s) OR %s)" % (chosen, excl))
                args += chosen_args
    clause = " WHERE " + " AND ".join(where) if where else ""
    total = db.execute("SELECT COUNT(*) FROM docs" + clause, args).fetchone()[0]
    order = "title, work, ver" if a.q.split() else "rowid"  # a search reads better in order; a whole list is not sorted
    rows = db.execute("SELECT %s, %s FROM docs%s ORDER BY %s LIMIT ? OFFSET ?" % (", ".join(LIST_COLUMNS), left, clause, order),
                      left_args + args + [a.limit, a.offset])
    by_id = {fact_id(o): fact_info(o) for o in facts(c.get("versions") or {})}
    out = []
    for r in rows:
        item = dict(zip(LIST_COLUMNS + ["left"], r))
        item["stated"] = by_id.get(item["stated"]) if item["stated"] else None
        out.append(item)
    return {"ok": True, "total": total, "rows": out}


def cmd_keys(c, a):
    db = open_db(a.data)
    built(db)
    sel = selection_of(c, a.select)
    where, args, _r, _ra = select_sql(db, c, sel)
    excluded = keys_in(os.path.join(a.data, "excluded.txt"))
    total, keys, limit = 0, [], a.limit if a.limit_given else 0
    for k, in db.execute("SELECT key FROM docs WHERE %s ORDER BY key" % where, args):
        if k in excluded:
            continue
        total += 1
        if not limit or len(keys) < limit:
            keys.append(k)
    return {"ok": True, "total": total, "keys": keys}


def work_rows(db, a):
    """the versions of one work, in order, and its source"""
    if a.key:
        row = db.execute("SELECT source, work FROM docs WHERE key=?", (a.key[0],)).fetchone()
        if not row:
            raise SystemExit("no such document")
        source, work = row
    else:
        if not a.work:
            raise SystemExit("give --key or --work")
        found = db.execute("SELECT DISTINCT source FROM docs WHERE work=? AND (?='' OR source=?)", (a.work, a.source, a.source)).fetchall()
        if not found:
            raise SystemExit("no such work")
        if len(found) > 1:
            raise SystemExit("this work name is in several sources (%s): add --source" % ", ".join(s for s, in found))
        source, work = found[0][0], a.work
    names = "key ver ver_label state why valid_from valid_to chars wording same_as title paras rule basis stated own dup_of covered_by language".split()
    rows = [dict(zip(names, r)) for r in db.execute("SELECT %s FROM docs WHERE source=? AND work=? ORDER BY ver, key" % ", ".join(names), (source, work))]
    return source, work, rows


def changed_chars(before, after):
    """characters in paragraphs that were added or removed (paragraphs compared by their letters and digits)"""
    if before is None or after is None:
        return None
    a, b = array("I"), array("I")
    a.frombytes(before)
    b.frombytes(after)
    x, y = Counter(zip(a[::2], a[1::2])), Counter(zip(b[::2], b[1::2]))
    hx, hy = Counter(), Counter()
    for (h, _n), k in x.items():
        hx[h] += k
    for (h, _n), k in y.items():
        hy[h] += k
    total = 0
    for side, other in ((x, hy), (y, hx)):
        left = Counter(other)
        for (h, n), k in side.items():
            take = min(k, left[h])
            left[h] -= take
            total += (k - take) * n
    return total


def cmd_work(c, a):
    db = open_db(a.data)
    built(db)
    source, work, rows = work_rows(db, a)
    by_id = {fact_id(o): fact_info(o) for o in facts(c.get("versions") or {})}
    out, before = [], None
    for r in rows:
        changed = None if before is None else r["wording"] != before["wording"]
        item = {k: r[k] for k in ("key", "ver_label", "state", "why", "valid_from", "valid_to", "chars", "same_as", "title",
                                  "basis", "dup_of", "covered_by", "language")}
        item["stated"] = by_id.get(r["stated"]) if r["stated"] else None
        item["changed"] = changed
        item["changedChars"] = changed_chars(before["paras"], r["paras"]) if changed else 0 if changed is False else None
        out.append(item)
        before = r
    return {"ok": True, "source": source, "work": work, "versions": out, "measure": "characters in paragraphs added or removed"}


def cmd_asat(c, a):
    db = open_db(a.data)
    built(db)
    date = iso(a.date)
    if not date:
        raise SystemExit("--date is YYYY-MM-DD")
    source, work, rows = work_rows(db, a)
    rules = (c.get("versions") or {}).get("sources", [])
    rule = rules[rows[0]["rule"]] if 0 <= rows[0]["rule"] < len(rules) else {}
    order = rule.get("order") or [{}]
    brief = lambda r: {k: r[k] for k in ("key", "ver_label", "state", "valid_from", "valid_to", "title")}
    out = {"ok": True, "source": source, "work": work, "date": date, "version": None, "inForce": None}
    by_id = {fact_id(o): fact_info(o) for o in facts(c.get("versions") or {})}
    ending = [r for r in rows if r["stated"] and by_id.get(r["stated"], {}).get("state") == "ended"]
    newest = [r for r in ending if r["ver"] == rows[-1]["ver"] and r["valid_to"] and date > r["valid_to"]]
    if newest:  # the owner says the work itself had ended by that day: no version of it was in force
        said = by_id[newest[-1]["stated"]]
        out.update(inForce=False, stated=said, last=brief(newest[-1]),
                   how="it had ended on %s%s. This is stated in the corpus definition: %s (from: %s)" % (
                       newest[-1]["valid_to"], ", replaced by " + said["replaced_by"] if said["replaced_by"] else "",
                       said["note"].rstrip("."), said["source"].rstrip(".")))
        return out
    for r in ending:  # for a day before the stated end, each version counts as the rules alone read it
        r["state"], r["valid_from"], r["valid_to"] = json.loads(r["own"])
    result = dated_answer(out, rows, rule, order, date, brief)
    chosen = result.get("version")
    told = by_id.get(next((r["stated"] for r in rows if chosen and r["key"] == chosen["key"]), ""))
    if told:
        result["stated"] = told
        result["how"] += ". A fact stated in the corpus definition also bears on this version: %s" % told["note"].rstrip(".")
    return result


def dated_answer(out, rows, rule, order, date, brief):
    """the version in force on a date, from the versions' own dates and order"""
    dated = [r for r in rows if r["valid_from"] or r["valid_to"]]
    if dated:
        inclusive = rule.get("validToInclusive")
        covering = [r for r in dated if (not r["valid_from"] or r["valid_from"] <= date)
                    and (not r["valid_to"] or (date <= r["valid_to"] if inclusive else date < r["valid_to"]))]
        if covering:
            best = max(covering, key=lambda r: (r["valid_from"], r["ver"]))
            out.update(version=brief(best), inForce=True, how="by the publisher's dates of validity")
            if not best["valid_from"]:
                out.update(inForce=None, how="only an end date is given: it had not ended by then, but when it began is not in the records")
        else:
            starts = [r["valid_from"] for r in dated if r["valid_from"]]
            if starts and date < min(starts):
                out["how"] = "no version in the corpus had started by then (the earliest starts %s)" % min(starts)
            else:
                out["how"] = "no version in the corpus covers that date: the versions held had ended or had not started"
        undated = len(rows) - len(dated)
        if undated:
            out["how"] += "; %d version(s) without dates were not considered" % undated
        return out
    kind = order[0].get("kind")
    if kind in ("year", "date"):
        years = []
        for r in rows:
            m = re.match(r"(\d+)", r["ver"].split("|")[0])
            if m:
                years.append((int(m.group(1)) if kind == "year" else r["ver"].split("|")[0], r))
        if years:
            limit = int(date[:4]) if kind == "year" else date
            before = [(y, r) for y, r in years if y <= limit]
            if not before:
                out["how"] = "the corpus's earliest version is %s, after that date" % years[0][1]["ver_label"]
                return out
            y, best = before[-1]
            out.update(version=brief(best), how="by the version's own %s: the records carry no dates of validity" % kind)
            if kind == "year":
                same = [r["ver_label"] for v, r in before if v == y]
                if len(same) > 1:
                    out["how"] += "; %d versions are of that year (%s), the last is taken and the records do not say from which day" % (len(same), ", ".join(same))
            out["inForce"] = False if best["state"] == "ended" else True
            if best["state"] == "ended":
                out["how"] += "; that version says it had ended, so nothing of this work was in force"
            elif y == years[-1][0] and limit > y:
                out["inForce"] = True if best["state"] == "current" else None
                out["how"] += "; this is the latest version the corpus holds, later changes would not show"
            elif best["state"] == "unknown":
                out["inForce"] = None
            return out
    out["how"] = "cannot be told: the records carry no dates of validity and nothing that places the versions in time"
    out["candidates"] = [brief(r) for r in rows[:50]]
    return out


def record_of(c, a, db, key):
    """one document's text, without generated leading paragraphs"""
    row = db.execute("SELECT file, line, rule FROM docs WHERE key=?", (key,)).fetchone()
    if not row:
        raise SystemExit("no such document: %s" % key)
    rel, line, rule_ix = row
    sources = (c.get("versions") or {}).get("sources", [])
    rule = sources[rule_ix] if 0 <= rule_ix < len(sources) else None
    if rel.startswith(ADDED):
        path = os.path.join(a.data, "added", rel[len(ADDED):])
    else:
        path = os.path.join(c["path"], rel)
    if not rel.lower().endswith(LINE_EXT):
        return document_text(a.data, rel, path) or ""
    with read_lines(path) as f:
        for n, text in enumerate(f):
            if n == line:
                r = json.loads(text)
                return wording_body(r, rule, record_text(r))
    raise SystemExit("the line is not in the file any more: run build again")


def snippets(before, after, most, width=300):
    """changed passages as (before, after), paragraph by paragraph"""
    a, b = [p for p in before.split("\n") if p.strip()], [p for p in after.split("\n") if p.strip()]
    plain = lambda ps: ["".join(TOKEN.findall(p.lower())) for p in ps]
    out, total = [], 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, plain(a), plain(b), autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        total += 1
        if len(out) >= most:
            continue
        old, new = "\n".join(a[i1:i2]), "\n".join(b[j1:j2])
        same = 0
        while same < min(len(old), len(new)) and old[same] == new[same]:
            same += 1
        start = max(0, same - 80)
        cut = lambda t: ("..." if start else "") + t[start:start + width] + ("..." if len(t) > start + width else "")
        out.append({"before": cut(old), "after": cut(new)})
    return out, total


def cmd_diff(c, a):
    db = open_db(a.data)
    built(db)
    if len(a.key) != 2:
        raise SystemExit("diff takes --key A --key B")
    changes, total = snippets(record_of(c, a, db, a.key[0]), record_of(c, a, db, a.key[1]), a.max)
    return {"ok": True, "a": a.key[0], "b": a.key[1], "changes": changes, "passages": total}


def cmd_check(c, a):
    db = open_db(a.data)
    built(db)
    rules = c.get("versions") or {}
    problems = [["rules", p] for p in validate_rules(rules)]
    notes = []
    sources = rules.get("sources", [])
    inputs = meta_get(db, "applied") or [None]
    unread = needs_read(db, rules) if not validate_rules(rules) else ""
    if unread:
        problems.append(["needs a full read", "run build: " + unread])
    elif inputs[0] != rules_digest(rules):
        problems.append(["stale", "the rules changed after the states were last worked out: run derive"])
    else:
        matched, filled, marked = meta_get(db, "rule_matched", []), meta_get(db, "rule_filled", []), meta_get(db, "rule_marked", [])
        for i, r in enumerate(sources):
            where = "rule %d (%s)" % (i + 1, r.get("name"))
            if not matched[i]:
                problems.append(["rule matches nothing", where])
                continue
            need = rule_fields(r) - set(r.get("match", {}))
            optional = {s["field"] for s in as_list(r.get("work")) if isinstance(s, dict) and s.get("optional")}
            # a field offered as one of several alternatives may be empty as long as one of them is filled
            groups = [set(spec_fields(x)) for name in ("work", "series") for x in r.get(name, []) if isinstance(x, list)]
            groups += [set(spec_fields(r.get(n))) for n in ("validFrom", "validTo") if isinstance(r.get(n), list)]
            groups += [set(g.split("|")) for g in re.findall(r"\{([^}]*)\}", r.get("label", ""))]
            for f in sorted(need):
                if f in filled[i] or f in optional or any(f in g and g & set(filled[i]) for g in groups):
                    continue
                if any(f in cond for m in MARKS for cond in as_list(r.get(m))):
                    notes.append("%s: no record fills %s, so the conditions on it match nothing" % (where, f))
                else:
                    problems.append(["field never filled", "%s: %s" % (where, f)])
            for m in MARKS:
                if r.get(m) and m not in marked[i]:
                    notes.append("%s: no record meets %s" % (where, m))
        n = meta_get(db, "unmatched", 0)
        if n:
            sample = [k for k, in db.execute("SELECT key FROM docs WHERE rule=-1 LIMIT 5")]
            problems.append(["records no rule matches", "%d, for example %s" % (n, sample)])
        for source, field, value, n in meta_get(db, "unmapped", []):
            problems.append(["value no condition covers", "%s %s=%r (%d records)" % (source, field, value, n)])
        for i, o in enumerate(facts(rules)):
            if not meta_get(db, "fact_matched", {}).get(fact_id(o)):
                problems.append(["stated fact matches nothing", "stated fact %d (%s)" % (i + 1, o.get("note", "")[:80])])
        for prefer, over, n in meta_get(db, "overlaps", []):
            if not n:
                problems.append(["overlap matches nothing", "%s over %s" % (prefer, over)])
        twice = db.execute("SELECT source, work, COUNT(*) FROM docs WHERE state='current' AND same=0 AND work<>key "
                           "GROUP BY source, work HAVING COUNT(*)>1 ORDER BY 3 DESC").fetchall()
        if twice:
            problems.append(["works with two current versions", "%d, for example %s" % (len(twice), [list(x) for x in twice[:3]])])
    errors = meta_get(db, "file_errors", [])
    if errors:
        problems.append(["files that could not be read", str(errors[:5])])
    if meta_get(db, "collided", 0):
        notes.append("%d records share a key with another record; the last one read is kept, as catalogue.py does" % meta_get(db, "collided"))
    return {"ok": not problems, "problems": problems, "notes": notes[:100]}


# ---------------------------------------------------------------- what the Finetuner's page reads in one go
def fresh(c, a, db):
    """whether files of the corpus were added, changed or removed since it was read"""
    have = {f: (s, m) for f, s, m in db.execute("SELECT file, size, mtime FROM files")}
    seen = {}
    for rel, path, _kind in corpus_files(c, a.data):
        st = os.stat(path)
        seen[rel] = (st.st_size, int(st.st_mtime))
    return {"files": len(seen), "added": sum(1 for f in seen if f not in have),
            "changed": sum(1 for f in seen if f in have and have[f] != seen[f]), "removed": sum(1 for f in have if f not in seen)}


def reading_of_word(rule, field, value):
    """what the rules say one status word means: the owner's own reading, or the conditions on that field alone"""
    for f, table in (rule.get("words") or {}).items():
        if f == field:
            for word, state in table.items():
                if word.lower() == value.lower():
                    return state, True
    names = {"ended": "ended", "older": "older version", "notYet": "not yet in force", "current": "current", "unknown": "unknown"}
    for mark in MARKS:
        for cond in as_list(rule.get(mark)):
            if set(cond) == {field} and value_holds(value, cond[field]):
                return names[mark], False
    return "", False


def status_words(db, block):
    """every status word each source uses: how often, what state its records ended up in, and what the rules read it as"""
    rules = {}
    for r in block.get("sources", []):
        rules.setdefault(r["name"], []).append(r)
    notes = block.get("wordNotes", [])
    out = {}
    for source, field, value, state, n in db.execute("SELECT source, field, value, state, n FROM words"):
        row = out.get((source, field, value))
        if row is None:
            reads, changed = "", False
            for rule in rules.get(source, []):
                if field in word_fields(rule):
                    reads, changed = reading_of_word(rule, field, value)
                    if reads:
                        break
            note = next((x for x in notes if x["source"] == source and str(x.get("word", "")).lower() == value.lower()), None)
            row = out[source, field, value] = {"source": source, "field": field, "value": value, "count": 0, "states": {},
                                               "reads": reads, "changed": changed}
            if note:
                row.update(meaning=note.get("meaning", ""), check=bool(note.get("check")), note=note.get("note", ""))
        row["count"] += n
        row["states"][state] = row["states"].get(state, 0) + n
    return sorted(out.values(), key=lambda r: (r["source"], r["field"], -r["count"], r["value"]))


def rule_silence(db, block):
    """per rule: what silence means there, and how many records rest on it, or on nothing at all"""
    out = [{"index": i, "name": r["name"], "match": r.get("match"), "note": r.get("note", ""), "silentMeans": r.get("silentMeans", "unknown"),
            "records": 0, "bySilence": 0, "nothingSaid": 0, "unknown": 0, "stated": 0} for i, r in enumerate(block.get("sources", []))]
    for ix, basis, state, n in db.execute("SELECT rule, basis, state, SUM(n) FROM cube GROUP BY rule, basis, state"):
        if not 0 <= ix < len(out):
            continue
        row = out[ix]
        row["records"] += n
        for wanted, name in (("silence", "bySilence"), ("quiet", "nothingSaid"), ("stated", "stated")):
            if basis == wanted:
                row[name] += n
        if state == "unknown":
            row["unknown"] += n
    return out


def cmd_overview(c, a):
    """the breakdown under a selection, by country then source and by country then document type; with --brief nothing
    else, otherwise also the problems, the rules' readings, the stated facts and whether the files have changed"""
    db = open_db(a.data)
    built(db)
    block = c.get("versions") or {}
    sel = selection_of(c, a.select)
    by_source = breakdown(c, a, db, ["jurisdiction", "source"], sel, grouped=True)
    out = {"ok": True, "built": meta_get(db, "built"), "derived": meta_get(db, "derived"), "today": meta_get(db, "today"),
           "select": sel, "total": by_source["total"], "bySource": by_source["groups"],
           "byType": breakdown(c, a, db, ["jurisdiction", "doc_type"], sel, grouped=True)["groups"],
           "names": block.get("names", {}), "jurisdictions": block.get("jurisdictions", {})}
    tokens = meta_get(db, "tokens")
    if tokens:
        out["tokens"] = {"tokenizer": tokens["tokenizer"], "date": tokens["date"],
                         "documents": sum(v["docs"] for v in tokens["languages"].values()), "languages": tokens["languages"]}
    if a.brief:
        return out
    check = cmd_check(c, a)
    catalogue = meta_get(db, "catalogue")
    missing = 0
    if catalogue and os.path.exists(catalogue):  # listed here but not checked by the corpus page's last read: a cut leaves them out
        db.execute("ATTACH DATABASE ? AS cat", (catalogue,))
        missing = db.execute("SELECT COUNT(*) FROM docs WHERE key NOT IN (SELECT key FROM cat.docs)").fetchone()[0]
        db.execute("DETACH DATABASE cat")
    out.update(problems=check["problems"], notes=check["notes"], fresh=fresh(c, a, db), rules=rule_silence(db, block), notInCatalogue=missing,
               words=status_words(db, block), wordNotes=block.get("wordNotes", []), overrides=stated_facts(db, block),
               nearPairs=db.execute("SELECT COUNT(*) FROM near_pairs").fetchone()[0],
               scannedSince=bool(catalogue and os.path.exists(catalogue)
                                 and os.path.getmtime(catalogue) > os.path.getmtime(os.path.join(a.data, "versions.db"))))
    return out


def cmd_fresh(c, a):
    db = open_db(a.data)
    built(db)
    return dict({"ok": True, "built": meta_get(db, "built")}, **fresh(c, a, db))


# ---------------------------------------------------------------- how many tokens a character is, measured
SAMPLE_CHARS = 10000  # of each sampled document
SAMPLE_FILES = 8      # a language's sample comes from at most this many files, so that little of the corpus is read


def token_counter(folder):
    """text -> number of tokens, with the tokeniser in that folder"""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import tokens
    encode, other = tokens.load(folder)
    if encode:
        return lambda text: len(encode(text, add_special_tokens=False).ids)
    return lambda text: len(other.encode(text, add_special_tokens=False))


def token_sample(db, per):
    """{file: {line: language}}: up to per documents of each language, chosen the same way every time"""
    files = {}  # language -> file -> [(digest of the key, line)]
    for key, language, rel, line in db.execute("SELECT key, language, file, line FROM docs WHERE licence_needed=0 AND unusable='' AND dup=0"):
        files.setdefault(language, {}).setdefault(rel, []).append((digest(key), line))
    wanted = {}
    for language, held in files.items():
        chosen = sorted(held, key=digest)
        chosen = sorted(chosen, key=lambda f: -min(len(held[f]), per))[:SAMPLE_FILES]  # the fuller files first
        share, left = [], per
        for n, rel in enumerate(sorted(chosen, key=lambda f: len(held[f]))):
            take = heapq.nsmallest(-(-left // (len(chosen) - n)), held[rel])
            left -= len(take)
            share += [(rel, line) for _d, line in take]
        for rel, line in share:
            wanted.setdefault(rel, {})[line] = language
    return wanted


def cmd_tokens(c, a):
    """tokens per character for each language, on a sample, with one tokeniser"""
    if not a.tokenizer or not os.path.isdir(a.tokenizer):
        raise SystemExit("--tokenizer names the folder of a tokeniser")
    db = open_db(a.data)
    built(db)
    wanted = token_sample(db, a.per)
    db.close()
    count = token_counter(a.tokenizer)
    out = {}

    def took(language, text):
        text = text[:SAMPLE_CHARS]
        if text:
            box = out.setdefault(language, {"docs": 0, "chars": 0, "tokens": 0})
            box["docs"] += 1
            box["chars"] += len(text)
            box["tokens"] += count(text)

    for at, rel in enumerate(sorted(wanted)):
        lines = wanted[rel]
        path = os.path.join(a.data, "added", rel[len(ADDED):]) if rel.startswith(ADDED) else os.path.join(c["path"], rel)
        if not os.path.exists(path):
            continue
        if not rel.lower().endswith(LINE_EXT):
            took(lines[0], document_text(a.data, rel, path) or "")
        else:
            last = max(lines)
            with read_lines(path) as f:
                for n, text in enumerate(f):
                    if n in lines:
                        took(lines[n], record_text(json.loads(text)))
                    if n >= last:
                        break
        say(stage="tokens", step=at + 1, of=len(wanted), progress=round(100 * (at + 1) / len(wanted)))
        if stop_asked(a.data):
            return {"ok": True, "stopped": True, "finished": False, "note": "a STOP file is in the data folder"}
    if not out:
        raise SystemExit("no document could be sampled: the corpus folder may have moved")
    db = open_db(a.data, write=True)
    meta_set(db, "tokens", {"tokenizer": a.name or os.path.basename(os.path.normpath(a.tokenizer)), "date": now_utc(), "languages": out})
    db.commit()
    db.close()
    return {"ok": True, "documents": sum(v["docs"] for v in out.values()), "languages": len(out),
            "tokensPerChar": {k: round(v["tokens"] / v["chars"], 4) for k, v in out.items()}}


COMMANDS = {"build": cmd_build, "derive": cmd_derive, "status": cmd_status, "overview": cmd_overview, "list": cmd_list,
            "work": cmd_work, "asat": cmd_asat, "diff": cmd_diff, "keys": cmd_keys, "check": cmd_check, "fresh": cmd_fresh,
            "tokens": cmd_tokens}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=tuple(COMMANDS))
    ap.add_argument("--def", dest="definition", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--catalogue", default="")
    ap.add_argument("--today", default="")
    ap.add_argument("--by", default="")
    ap.add_argument("--select", default="")
    ap.add_argument("--state", default="", choices=("",) + STATES)
    ap.add_argument("--source", default="")
    ap.add_argument("--jurisdiction", default="")
    ap.add_argument("--doc-type", default="")
    ap.add_argument("--dup", action="store_true")
    ap.add_argument("--language", default="")
    ap.add_argument("--only", default="", choices=("",) + tuple(ONLY))
    ap.add_argument("--set", default="", choices=("", "in", "held", "out"))
    ap.add_argument("--why", default="")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--per", type=int, default=300)
    ap.add_argument("--q", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--key", action="append", default=[])
    ap.add_argument("--work", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--max", type=int, default=20)
    a = ap.parse_args()
    a.limit_given = a.limit is not None
    a.limit = 50 if a.limit is None else a.limit
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    low_priority()
    try:
        with open(a.definition, encoding="utf-8-sig") as f:
            c = json.load(f)
        result = COMMANDS[a.command](c, a)
        say(result=result)
        return 0 if result.get("ok") else 1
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
