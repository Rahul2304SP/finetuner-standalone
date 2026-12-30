"""The preparing stage: a PDF with text, a scanned PDF and a blank picture go in, clean text and a train-ready file
come out. Runs on the processor only (Tesseract). Start it with the Python that reads pages (settings: ocr.python):

    <ocr python> -I tests/test_prep.py
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
passed = 0


def check(name, ok, why=""):
    global passed
    if not ok:
        raise SystemExit("FAIL  %s  %s" % (name, why))
    passed += 1
    print("PASS  " + name)


def settings():
    ocr = {}
    for f in ("settings.json", "settings.local.json"):
        path = os.path.join(ROOT, f)
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as fh:
                ocr.update(json.load(fh).get("ocr") or {})
    return ocr


def text_pdf(path, pages):
    """a small PDF with a real text layer, written by hand"""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        stream = "BT /F1 11 Tf 14 TL 60 790 Td " + " ".join("(%s) Tj T*" % x for x in lines) + " ET"
        objs.append("<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        n = len(objs)
        objs.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % n)
        kids.append(len(objs))
    objs[1] = "<< /Type /Pages /Count %d /Kids [%s] >>" % (len(kids), " ".join("%d 0 R" % k for k in kids))
    buf, at = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        at.append(len(buf))
        buf += ("%d 0 obj\n%s\nendobj\n" % (i, o)).encode("latin-1")
    x = len(buf)
    buf += ("xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + "".join("%010d 00000 n \n" % a for a in at)
            + "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, x)).encode()
    with open(path, "wb") as f:
        f.write(buf)


def scanned_pdf(path, words):
    im = Image.new("RGB", (1240, 1754), (248, 246, 240))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/times.ttf", 34)
    except OSError:
        font = ImageFont.load_default(34)
    for i, line in enumerate(textwrap.wrap(words, 60)):
        d.text((110, 160 + 52 * i), line, font=font, fill=(25, 22, 20))
    im.save(path, resolution=150)


def main():
    work = tempfile.mkdtemp(prefix="finetuner-prep-")
    src, data = os.path.join(work, "src"), os.path.join(work, "data")
    os.makedirs(src)
    os.makedirs(data)
    weeks = ["first", "second", "third", "fourth", "fifth"]
    page = lambda p, w: ["Small Office Handbook", "In the %s week the ledger is written up so that nothing is for-" % w,
                         "gotten and every amount of the %s week can be traced to a paper." % w,
                         "A balance that does not agree in the %s week is looked into" % w,
                         "before the month is closed, and the %s week is then signed." % w, str(p)]
    pages = [page(p, w) for p, w in enumerate(weeks, 1)]
    pages[0].insert(1, "The word forgotten is written whole here.")
    text_pdf(os.path.join(src, "guide.pdf"), pages)
    scanned_pdf(os.path.join(src, "scan.pdf"), "A cost that belongs to this year is recorded this year although the invoice has not yet arrived from the supplier.")
    Image.new("RGB", (800, 1100), "white").save(os.path.join(src, "blank.png"))

    definition = os.path.join(work, "corpus.json")
    with open(definition, "w", encoding="utf-8") as f:
        json.dump({"id": "t", "name": "t", "kind": "folder", "path": src, "heldOneIn": 1000000}, f)
    cfg = os.path.join(work, "ocr.json")
    with open(cfg, "w", encoding="utf-8") as f:
        json.dump(settings(), f)
    opts = os.path.join(work, "options.json")
    with open(opts, "w", encoding="utf-8") as f:
        json.dump({"engine": "tesseract", "device": "processor"}, f)

    def run(script, command, *more):
        argv = [sys.executable, "-I", "-X", "utf8", os.path.join(ROOT, "corpus", script), command, "--def", definition, "--data", data] + list(more)
        out = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8").stdout
        results = [json.loads(x)["result"] for x in out.splitlines() if x.startswith('{"result"')]
        assert results, out
        return results[-1]

    r = run("catalogue.py", "scan")
    check("before preparing, the scan cannot be used", run("catalogue.py", "status")["usable"] == 1, r)
    r = run("prep.py", "read", "--options", opts)
    check("reading finds the two pages that need OCR", r["ok"] and r["queuedPages"] == 2, r)
    r = run("prep.py", "ocr", "--options", opts, "--settings", cfg)
    check("Tesseract reads them; the blank page is left out", r["ok"] and r["finished"] and r["leftOut"] == 1, r)
    r = run("prep.py", "finish", "--options", opts)
    check("headers and page numbers come off", r["ok"] and r["removed"]["headers"] >= 5 and r["removed"]["pageNumbers"] == 5, r)
    r = run("catalogue.py", "scan")
    check("the prepared text is what the corpus now holds", run("catalogue.py", "status")["usable"] == 2, r)
    r = run("catalogue.py", "export")
    check("the train-ready file is written", r["ok"] and r["documents"] == 2, r)
    with open(r["file"], encoding="utf-8") as f:
        docs = {x["id"]: x["text"] for x in map(json.loads, f)}
    guide, scan = docs["guide.pdf"], docs["scan.pdf"]
    check("a word split at a line end is mended", guide.count("forgotten and every") == 5 and "for-\n" not in guide, repr(guide))
    check("the running header is gone", "Small Office Handbook" not in guide, guide[:300])
    check("the scan's words are there", "recorded this year" in " ".join(scan.split()), scan)
    st = run("prep.py", "status")
    check("the status counts it all", st["files"] == 3 and st["prepared"] == 3 and st["waiting"] == 0 and st["leftOutPages"] == 1, st)
    png = run("prep.py", "page", "--id", st["documents"][0]["id"], "--n", "0")
    check("a picture of a page can be made", png["ok"] and os.path.getsize(png["png"]) > 500, png)
    print("%d checks passed. Test folder: %s" % (passed, work))


if __name__ == "__main__":
    main()
