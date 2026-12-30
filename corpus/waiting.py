"""waiting.py: how many more papers could be fetched right now, counted at the source. Nothing is downloaded or stored.

  python -I waiting.py --root "<science folder>/live"

It reads where the watcher (paper_watch.py) got to, then asks each free source how much is newer. No login, no key,
and a generic program name in the request: nothing about you is sent. The last line printed is {"result": ...}.
"""
import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = "paper-corpus-fetcher/1.0"
OAI = "https://oaipmh.arxiv.org/oai"
RXIV = "https://api.biorxiv.org/details/"
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/"
PMC_PAGES = 30  # 1,000 files a page


def get(url, timeout=60):
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(4 * (attempt + 1))
    raise last


def state(root, name, sql):
    path = os.path.join(root, name)
    if not os.path.exists(path):
        return None
    db = sqlite3.connect("file:%s?mode=ro" % path.replace("\\", "/"), uri=True, timeout=60)
    try:
        row = db.execute(sql).fetchone()
        return row[0] if row else None
    finally:
        db.close()


def kv(root, name, key):
    return state(root, name, "SELECT v FROM kv WHERE k='%s'" % key)


def next_day(d):
    return (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()


def arxiv(root):
    since = kv(root, "state.db", "arxiv_meta_through")
    if not since:
        return {"note": "arXiv has never been fetched into this folder"}
    ns = {"o": "http://www.openarchives.org/OAI/2.0/"}
    q = {"verb": "ListIdentifiers", "metadataPrefix": "arXivRaw", "from": since}
    root_xml = ET.fromstring(get(OAI + "?" + urllib.parse.urlencode(q), 120))
    error = root_xml.find("o:error", ns)
    if error is not None:
        return {"since": since, "count": 0} if error.get("code") == "noRecordsMatch" else {"since": since, "note": (error.text or error.get("code"))[:200]}
    here = len(root_xml.findall(".//o:header", ns))
    token = root_xml.find(".//o:resumptionToken", ns)
    total = token.get("completeListSize") if token is not None else None
    more = token is not None and (token.text or "").strip()
    return {"since": since, "count": int(total) if total else here, "atLeast": bool(more and not total),
            "what": "records new or changed on arXiv (title, abstract, licence; full text where the public copy has it)"}


def rxiv(root, server):
    through = kv(root, "state-rxiv.db", server + "_through")
    if not through:
        return {"note": "%s has never been fetched into this folder" % server}
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    j = json.loads(get("%s%s/%s/%s/0" % (RXIV, server, through, today), 120))
    total = int((j.get("messages") or [{}])[0].get("total") or 0)
    return {"since": through, "count": total, "what": "preprint records (title and abstract only); the last fetched day is counted again"}


def pmc(root):
    top = state(root, "state-pmc.db", "SELECT MAX(id) FROM pmc")
    waiting = state(root, "state-pmc.db", "SELECT COUNT(*) FROM pmc WHERE ok=0 AND tries<5") or 0
    if not top:
        return {"note": "PubMed Central has never been fetched into this folder"}
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    ids, token, pages, p3, empty = set(), None, 0, top // 100000, 0
    truncated = False
    while p3 < 1000 and empty < 2:
        url = "%s?list-type=2&max-keys=1000&prefix=metadata/PMC%d" % (PMC, p3)
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        elif p3 == top // 100000:
            url += "&start-after=" + urllib.parse.quote("metadata/PMC%d" % top, safe="")
        x = ET.fromstring(get(url))
        pages += 1
        found = 0
        for k in x.iterfind("s:Contents/s:Key", ns):
            m = re.match(r"PMC(\d+)\.\d+\.json$", k.text.rsplit("/", 1)[1])
            if m and int(m[1]) > top:
                ids.add(int(m[1]))
                found += 1
        token = x.findtext("s:NextContinuationToken", default="", namespaces=ns)
        if pages >= PMC_PAGES:
            truncated = True
            break
        if not token:
            empty = 0 if found else empty + 1
            p3 += 1
    return {"since": "article PMC%d" % top, "count": len(ids), "atLeast": truncated, "listedButNotFetched": waiting,
            "what": "newer open-access articles with full text (older ones released late are found by the weekly full listing)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the live folder of the science corpus")
    a = ap.parse_args()
    out = {"ok": True, "checkedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sources": {}}
    for name, fn in (("arxiv", lambda: arxiv(a.root)), ("pmc", lambda: pmc(a.root)), ("biorxiv", lambda: rxiv(a.root, "biorxiv")), ("medrxiv", lambda: rxiv(a.root, "medrxiv"))):
        print(json.dumps({"stage": "asking " + name}), flush=True)
        try:
            out["sources"][name] = fn()
        except Exception as e:  # noqa: BLE001  one source that does not answer is said, the others are still counted
            out["sources"][name] = {"note": "the source did not answer (%s)" % type(e).__name__}
    print(json.dumps({"result": out}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
