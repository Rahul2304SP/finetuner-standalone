"""prep.py: turn PDFs and pictures of pages into clean, train-ready text.

It only READS the source files. Everything it writes goes into <data>/prepared:
  docs/<id>.json         one file per source document: every page, how it was read, what was left out and why
  queue.json             exists while some pages still need OCR
  pages/<id>-<n>.png     pictures of pages, made when the web page asks to see one
The train-ready file itself is written by catalogue.py export, after the checks every document goes through.

  python -I prep.py status --def corpus.json --data DIR                 what is prepared, what is waiting
  python -I prep.py read   --def ... --data DIR [--options file.json]   text layers; marks the pages that need OCR
  python -I prep.py ocr    --def ... --data DIR [--options file.json] [--settings file.json]
                           [--stop-file F] [--max-seconds N]            OCR the marked pages (resumes where it stopped)
  python -I prep.py finish --def ... --data DIR [--options file.json]   clean, put each document together
  python -I prep.py show   --def ... --data DIR --id ID                 one document, page by page
  python -I prep.py page   --def ... --data DIR --id ID --n N           a picture of one page

Rule: a page that cannot be read properly is LEFT OUT and listed. Its wording is never guessed.
The last line printed is {"result": ...}.

Needs: pypdfium2 and Pillow for reading; surya-ocr plus a llama-server and the Surya 2.5 GGUF files, or tesserocr
plus its language files, for OCR.
"""
import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import unicodedata
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from catalogue import ADDED, BAD_CHARS, LEADERS, SYMBOLS, file_path, low_priority, say  # noqa: E402

PDF = (".pdf",)
IMAGES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")
DEFAULTS = {"mode": "auto", "engine": "surya", "device": "card", "headers": True, "pageNumbers": True, "joinWords": True, "joinLines": True,
            "dpi": 192, "languages": "eng", "minConfidence": 0.0}
MAX_PIXELS = 3500  # the longest side of a rendered page


# ---------------------------------------------------------------- the source files and their cache
def source_files(c, data):
    """(rel, path) of every PDF and page picture: the corpus folder's and the attached ones"""
    roots = []
    added = os.path.join(data, "added")
    root = c["path"]
    if c["kind"] == "folder" and os.path.isdir(root) and not (os.path.isdir(added) and os.path.samefile(added, root)):
        roots.append(("", root))
    if os.path.isdir(added):
        roots.append((ADDED, added))
    for prefix, base in roots:
        for folder, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
            for name in sorted(files):
                if not name.startswith((".", "_", "~$")) and name.lower().endswith(PDF + IMAGES):
                    path = os.path.join(folder, name)
                    yield prefix + os.path.relpath(path, base).replace(os.sep, "/"), path


def doc_id(rel):
    return hashlib.blake2b(rel.encode("utf-8", "replace"), digest_size=8).hexdigest()


def doc_file(data, rel):
    return os.path.join(data, "prepared", "docs", doc_id(rel) + ".json")


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def stamp(path):
    st = os.stat(path)
    return [st.st_size, int(st.st_mtime)]


def cached(data, rel, path):
    """the prepared document, if it was made from this very file"""
    d = read_json(doc_file(data, rel))
    return d if d and d.get("stamp") == stamp(path) else None


def pending_pages(doc):
    return [p for p in doc["pages"] if p["method"] == "waiting"]


def write_queue(c, data):
    n = 0
    for rel, path in source_files(c, data):
        d = cached(data, rel, path)
        if d:
            n += len(pending_pages(d))
    q = os.path.join(data, "prepared", "queue.json")
    if n:
        write_json(q, {"pages": n})
    elif os.path.exists(q):
        os.remove(q)
    return n


# ---------------------------------------------------------------- is this text any good
def poor(text):
    """None when the text is usable, else why it is not"""
    body = text.strip()
    if len(body) < 25:
        return "no text on the page"
    look = LEADERS.sub(r"\1", body[:100_000])
    if len(BAD_CHARS.findall(look)) > max(2, len(look) * 0.01):
        return "garbled characters"
    if len(SYMBOLS.findall(look)) > len(look) * 0.5:
        return "mostly symbols"
    words = look.split()
    if len(words) > 40 and sum(1 for w in words if len(w) == 1 and w.isalpha()) > len(words) * 0.45:
        return "letters spaced apart"
    return None


def tidy(text):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    text = "\n".join(re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ---------------------------------------------------------------- read
def cmd_status(c, a):
    files = waiting = prepared = pages = ocr = left = queued = 0
    rows = []
    for rel, path in source_files(c, a.data):
        files += 1
        d = cached(a.data, rel, path)
        name = rel[len(ADDED):] if rel.startswith(ADDED) else rel
        row = {"id": doc_id(rel), "file": name, "kind": "picture" if rel.lower().endswith(IMAGES) else "pdf"}
        if not d or d.get("state") != "done":
            waiting += 1
            row["state"] = "waiting"
            if d:
                queued += len(pending_pages(d))
                row["pages"] = len(d["pages"])
        else:
            prepared += 1
            methods = {}
            for p in d["pages"]:
                methods[p["method"]] = methods.get(p["method"], 0) + 1
            pages += len(d["pages"])
            ocr += methods.get("surya", 0) + methods.get("tesseract", 0)
            left += methods.get("left out", 0)
            row.update(state="done", pages=len(d["pages"]), methods=methods, chars=d.get("chars", 0),
                       problem=d.get("problem"), check=sum(1 for p in d["pages"] if p.get("check")))
        rows.append(row)
    order = {"waiting": 0, "done": 1}
    rows.sort(key=lambda r: (order[r["state"]], -(r.get("methods", {}).get("left out", 0)), r["file"].lower()))
    out = {"ok": True, "files": files, "prepared": prepared, "waiting": waiting, "pages": pages, "ocrPages": ocr,
           "leftOutPages": left, "queuedPages": queued, "documents": rows[:400]}
    exported = os.path.join(a.data, "prepared", "train-ready.json")
    info = read_json(exported)
    if info:
        out["file"] = info
    return out


def cmd_read(c, a, o):
    import pypdfium2 as pdfium

    todo = [(rel, path) for rel, path in source_files(c, a.data) if a.again or not cached(a.data, rel, path)]
    say(stage="reading", step=0, of=len(todo))
    last = time.time()
    broken = 0
    for i, (rel, path) in enumerate(todo, 1):
        doc = {"rel": rel, "stamp": stamp(path), "state": "read", "pages": []}
        try:
            if rel.lower().endswith(IMAGES):
                doc["pages"] = [{"n": 0, "method": "waiting" if o["mode"] != "text" else "left out", "why": "a picture of a page", "text": ""}]
            else:
                pdf = pdfium.PdfDocument(path)
                try:
                    for n in range(len(pdf)):
                        page = pdf[n]
                        tp = page.get_textpage()
                        # pdfium marks a word split at a line's end with a control character: make it a hyphen and a line break again
                        text = tidy(re.sub(r"[\x02\ufffe]", "-\n", tp.get_text_bounded()))
                        tp.close()
                        page.close()
                        why = poor(text)
                        if o["mode"] == "ocr":
                            doc["pages"].append({"n": n, "method": "waiting", "why": "every page is read with OCR", "text": "", "layer": text})
                        elif why is None:
                            doc["pages"].append({"n": n, "method": "text", "text": text})
                        elif o["mode"] == "auto":
                            doc["pages"].append({"n": n, "method": "waiting", "why": why, "text": ""})
                        else:
                            doc["pages"].append({"n": n, "method": "left out", "why": why + " (OCR is switched off)", "text": ""})
                finally:
                    pdf.close()
        except Exception as e:  # noqa: BLE001  one bad file never stops the rest
            broken += 1
            text = str(e)
            doc["pages"] = []
            doc["problem"] = "password protected" if "password" in text.lower() else "the file could not be opened"
        write_json(doc_file(a.data, rel), doc)
        if time.time() - last > 2 or i == len(todo):
            last = time.time()
            say(stage="reading", step=i, of=len(todo), progress=round(100 * i / max(1, len(todo))))
    queued = write_queue(c, a.data)
    return {"ok": True, "files": len(todo), "unreadable": broken, "queuedPages": queued}


# ---------------------------------------------------------------- pictures of pages
def render(path, n, dpi):
    from PIL import Image

    if path.lower().endswith(IMAGES):
        im = Image.open(path)
        if n:
            im.seek(n)
        im = im.convert("RGB")
    else:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(path)
        try:
            page = pdf[n]
            w, h = page.get_size()
            scale = min(dpi / 72, MAX_PIXELS / max(w, h))
            im = page.render(scale=scale).to_pil().convert("RGB")
            page.close()
        finally:
            pdf.close()
    if max(im.size) > MAX_PIXELS:
        im.thumbnail((MAX_PIXELS, MAX_PIXELS))
    return im


# ---------------------------------------------------------------- OCR engines
def free_port(wanted):
    for p in [wanted] + list(range(wanted + 1, wanted + 20)):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise SystemExit("no free port for the OCR server near %d" % wanted)


class Surya:
    """the Surya 2.5 page reader: a small vision model served by llama-server, started and stopped here"""
    name = "surya"

    def __init__(self, cfg, o, log_dir):
        exe, model = cfg.get("llamaServer") or "", cfg.get("modelDir") or ""
        gguf, mmproj = os.path.join(model, "surya-2.5.gguf"), os.path.join(model, "surya-2.5-mmproj.gguf")
        for what, p in (("llama-server", exe), ("Surya model", gguf), ("Surya picture part", mmproj)):
            if not p or not os.path.isfile(p):
                raise SystemExit("Surya cannot run: the %s is not set up on this PC (This PC page, Page reading)" % what)
        cpu = o["device"] == "processor"
        self.batch = 1 if cpu else 4
        port = free_port(int(cfg.get("port") or 8771))
        env = dict(os.environ)
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"  # not one byte on the graphics card
        cmd = [exe, "-m", gguf, "--mmproj", mmproj, "-ngl", "0" if cpu else "99", "--host", "127.0.0.1", "--port", str(port),
               "--parallel", str(self.batch), "--image-max-tokens", "4096", "--ctx-size", str(self.batch * 12288),
               "--alias", "datalab-to/surya-ocr-2.5", "--jinja", "--special"]
        if cpu:
            cmd += ["--no-mmproj-offload", "--threads", str(max(2, (os.cpu_count() or 8) // 2))]
        os.makedirs(log_dir, exist_ok=True)
        self.log = open(os.path.join(log_dir, "ocr-server.log"), "ab")
        flags = 0x00004000 | 0x08000000 if os.name == "nt" else 0  # below normal priority, no window
        self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(exe), env=env, stdout=self.log, stderr=subprocess.STDOUT, creationflags=flags)
        url = self.url = "http://127.0.0.1:%d" % port
        try:
            for _ in range(300):
                if self.proc.poll() is not None:
                    raise SystemExit("the OCR server stopped while starting: see %s" % self.log.name)
                try:
                    with urllib.request.urlopen(url + "/health", timeout=3) as r:
                        if json.loads(r.read()).get("status") == "ok":
                            break
                except Exception:  # noqa: BLE001  not up yet
                    pass
                time.sleep(1)
            else:
                raise SystemExit("the OCR server did not come up in 5 minutes")
            os.environ.update(SURYA_INFERENCE_BACKEND="llamacpp", SURYA_INFERENCE_URL=url + "/v1", SURYA_INFERENCE_PARALLEL=str(self.batch),
                              SURYA_INFERENCE_TIMEOUT_SECONDS="1800" if cpu else "600")
            from surya.inference import SuryaInferenceManager
            from surya.recognition import RecognitionPredictor

            self.predict = RecognitionPredictor(SuryaInferenceManager())
        except BaseException:
            self.close()
            raise

    def read(self, images):
        out = []
        for r in self.predict(images, full_page=True):
            paras, weight, total, failed = [], 0.0, 0, not r.blocks
            for b in r.blocks:
                if getattr(b, "error", False):
                    failed = True
                if getattr(b, "skipped", False) or not b.html or b.label in ("PageHeader", "PageFooter", "Picture", "Figure", "BlankPage"):
                    continue
                got = html_text(b.html)
                paras.extend(got)
                if b.confidence is not None:
                    n = sum(len(p) for p in got)
                    weight += b.confidence * n
                    total += n
            out.append({"text": "\n\n".join(paras), "confidence": round(weight / total, 4) if total else None, "failed": failed})
        return out

    def alive(self):
        if self.proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=20) as r:
                return json.loads(r.read()).get("status") == "ok"
        except Exception:  # noqa: BLE001
            return False

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()  # only the server this script started
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


class Tesseract:
    """classic OCR on the processor: lighter and rougher than Surya"""
    name = "tesseract"
    batch = 1

    def __init__(self, cfg, o, log_dir):
        import tesserocr

        data = cfg.get("tessdata") or ""
        langs = [x for x in re.split(r"[+, ]+", str(o["languages"])) if x] or ["eng"]
        missing = [x for x in langs if not os.path.isfile(os.path.join(data, x + ".traineddata"))]
        if missing:
            raise SystemExit("Tesseract has no language file for %s in %s" % (", ".join(missing), data or "(no folder set)"))
        self.api = tesserocr.PyTessBaseAPI(path=data.replace("\\", "/").rstrip("/") + "/", lang="+".join(langs))

    def alive(self):
        return True

    def read(self, images):
        out = []
        for im in images:
            self.api.SetImage(im)
            text = self.api.GetUTF8Text() or ""
            out.append({"text": text, "confidence": max(0, self.api.MeanTextConf()) / 100, "failed": False})
        return out

    def close(self):
        self.api.End()


def html_text(html):
    """a block of Surya's HTML -> paragraphs; a table row becomes one line, cells joined by ' | '"""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    rows = [" | ".join(" ".join(c.get_text(" ", strip=True).split()) for c in tr.find_all(["td", "th"])) for tr in soup.find_all("tr")]
    if rows:
        for t in soup.find_all("table"):
            t.decompose()
        rest = " ".join(soup.get_text(" ", strip=True).split())
        return ([rest] if rest else []) + ["\n".join(rows)]
    for br in soup.find_all("br"):
        br.replace_with("\n")
    blocks = [b for b in soup.find_all(["p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]) if not b.find(["p", "li"])]
    texts = [b.get_text("", strip=False) for b in blocks] if blocks else [soup.get_text("", strip=False)]
    return [t for t in (" ".join(x.split()) for x in texts) if t]


ENGINES = {"surya": Surya, "tesseract": Tesseract}


def cmd_ocr(c, a, o):
    work = []  # (rel, path, page number)
    for rel, path in source_files(c, a.data):
        d = cached(a.data, rel, path)
        if d:
            work += [(rel, path, p["n"]) for p in pending_pages(d)]
    if not work:
        write_queue(c, a.data)
        return {"ok": True, "finished": True, "step": 0, "max_steps": 0, "pages": 0}
    cfg = read_json(a.settings) or {}
    say(stage="starting the OCR", step=0, of=len(work))
    engine = ENGINES[o["engine"]](cfg, o, os.path.join(a.data, "prepared"))
    t0 = time.time()
    done = 0
    stopped = False
    failures = 0
    try:
        for at in range(0, len(work), engine.batch):
            if (a.stop_file and os.path.exists(a.stop_file)) or (a.max_seconds and time.time() - t0 > a.max_seconds):
                stopped = True
                break
            batch = work[at:at + engine.batch]
            images, good = [], []
            results = {}
            for rel, path, n in batch:
                try:
                    images.append(render(path, n, int(o["dpi"])))
                    good.append((rel, n))
                except Exception:  # noqa: BLE001
                    results[(rel, n)] = {"text": "", "confidence": None, "failed": True}
            if images:
                for key, res in zip(good, engine.read(images)):
                    results[key] = res
                # an OCR program that went away gives empty answers: that says nothing about the pages
                if not engine.alive():
                    raise SystemExit("the OCR server stopped partway (something else on this PC closed it, or it crashed). "
                                     "The pages not yet read are still waiting: press Continue.")
            for rel, path, n in batch:
                res = results[(rel, n)]
                d = cached(a.data, rel, path)
                if not d:
                    continue
                page = next(p for p in d["pages"] if p["n"] == n)
                text = tidy(res["text"])
                conf = res["confidence"]
                why = "the OCR failed on this page" if res["failed"] and not text else poor(text)
                if not why and conf is not None and conf < float(o["minConfidence"] or 0):
                    why = "the OCR was not sure enough (%d%%)" % round(conf * 100)
                page.pop("layer", None)
                page["confidence"] = conf
                if why:
                    page.update(method="left out", why=why, text=text[:2000])
                    failures += 1
                else:
                    page.update(method=engine.name, text=text)
                    if res["failed"] or (conf is not None and conf < 0.7):
                        page["check"] = True  # kept, and marked for a person to look at
                write_json(doc_file(a.data, rel), d)
            done += len(batch)
            each = (time.time() - t0) / done
            say(stage="ocr", step=done, of=len(work), progress=round(100 * done / len(work)), eta_s=round(each * (len(work) - done)))
    finally:
        engine.close()
    write_queue(c, a.data)
    # "step" must grow from leg to leg, so the pages still waiting are counted from the whole list
    total = done_before = 0
    for rel, path in source_files(c, a.data):
        d = cached(a.data, rel, path)
        if d:
            total += len(d["pages"])
            done_before += len(d["pages"]) - len(pending_pages(d))
    return {"ok": True, "finished": not stopped, "stopped": stopped, "step": done_before, "max_steps": total, "pages": done, "leftOut": failures,
            "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- clean and put together
def shape(line):
    return re.sub(r"\d+", "#", line.strip().lower())


PAGE_NUMBER = re.compile(r"^\W{0,3}(page\s+|p\.\s*)?(\d{1,4}|[ivxl]{1,6})(\s*(of|/)\s*\d{1,4})?\W{0,3}$", re.I)


def edge_lines(lines):
    """positions of the first two and last two non-empty lines"""
    full = [i for i, x in enumerate(lines) if x.strip()]
    return set(full[:2] + full[-2:])


def clean_pages(pages, o):
    """-> (text of each page, what was taken off)"""
    split = [p.split("\n") for p in pages]
    taken = {"headers": 0, "pageNumbers": 0, "joinedWords": 0, "joinedLines": 0, "lines": []}
    if o["pageNumbers"]:
        for lines in split:
            for i in sorted(edge_lines(lines), reverse=True):
                if PAGE_NUMBER.match(lines[i].strip()) and (len(split) > 1 or len(lines) > 3):
                    del lines[i]
                    taken["pageNumbers"] += 1
    if o["headers"] and len(split) >= 4:
        seen = {}
        for lines in split:
            for s in {shape(lines[i]) for i in edge_lines(lines)}:
                seen[s] = seen.get(s, 0) + 1
        repeated = {s for s, n in seen.items() if n >= max(3, len(split) * 0.5) and s != "#"}
        for lines in split:
            # only from the edges inwards, two lines at most: a repeated line in the middle of the text stays
            for end in (0, -1):
                for _ in range(2):
                    full = [i for i, x in enumerate(lines) if x.strip()]
                    if not full or shape(lines[full[end]]) not in repeated:
                        break
                    line = lines.pop(full[end])
                    if len(taken["lines"]) < 6 and not any(shape(x) == shape(line) for x in taken["lines"]):
                        taken["lines"].append(line.strip()[:160])  # shown to the owner: what was taken off
                    taken["headers"] += 1
    out = ["\n".join(lines).strip() for lines in split]
    if o["joinWords"]:
        words = set(re.findall(r"[^\W\d_]{4,}", " ".join(out).lower()))

        def join(m):
            whole = (m[1] + m[2]).lower()
            taken["joinedWords"] += 1
            # joined only when the document itself writes it as one word; else the hyphen stays
            return m[1] + m[2] + "\n" if whole in words else m[1] + "-" + m[2] + "\n"

        out = [re.sub(r"([^\W\d_]{2,})-\n([a-z\u00df-\u00ff]{2,})[ ]?", join, t).strip() for t in out]
    if o["joinLines"]:
        # only where the break is plainly inside a sentence: no full stop before it and a small letter after it
        for i, t in enumerate(out):
            out[i], n = re.subn(r"(?m)^([^\n]{40,}[^\n.:;!?|\-])\n\n?(?=[a-z\u00df-\u00ff])(?![a-z]\)|[ivx]+\))", r"\1 ", t)
            taken["joinedLines"] += n
    return out, taken


def cmd_finish(c, a, o):
    changed, documents, left, checked, chars = [], 0, 0, 0, 0
    taken = {"headers": 0, "pageNumbers": 0, "joinedWords": 0, "joinedLines": 0}
    for rel, path in source_files(c, a.data):
        d = cached(a.data, rel, path)
        if not d or pending_pages(d):
            continue
        kept = [p for p in d["pages"] if p["method"] != "left out"]
        texts, took = clean_pages([p["text"] for p in kept], o)
        for k in taken:
            taken[k] += took[k]
        d["text"] = "\n\n".join(t for t in texts if t)
        d["chars"] = len(d["text"])
        d["removed"] = took
        d["state"] = "done"
        if not d["text"] and not d.get("problem"):
            d["problem"] = d["pages"][0].get("why", "no page could be read") if d["pages"] else "no pages"
        write_json(doc_file(a.data, rel), d)
        changed.append(rel)
        documents += 1 if d["text"] else 0
        left += sum(1 for p in d["pages"] if p["method"] == "left out")
        checked += sum(1 for p in d["pages"] if p.get("check"))
        chars += d["chars"]
    forget(a.data, changed)
    queued = write_queue(c, a.data)
    return {"ok": True, "documents": documents, "chars": chars, "leftOutPages": left, "pagesToCheck": checked, "removed": taken, "queuedPages": queued}


def forget(data, rels):
    """the corpus list reads a file again when its row is gone"""
    import sqlite3

    db_path = os.path.join(data, "catalogue.db")
    if not rels or not os.path.exists(db_path):
        return
    db = sqlite3.connect(db_path, timeout=60)
    try:
        db.executemany("DELETE FROM files WHERE file=?", ((r,) for r in rels))
        db.commit()
    except sqlite3.OperationalError:
        pass  # no list yet
    finally:
        db.close()


# ---------------------------------------------------------------- looking
def find(c, a):
    for rel, path in source_files(c, a.data):
        if doc_id(rel) == a.id:
            return rel, path
    raise SystemExit("no such document")


def cmd_show(c, a):
    rel, path = find(c, a)
    d = cached(a.data, rel, path)
    if not d:
        return {"ok": False, "error": "this document has not been prepared yet"}
    return {"ok": True, "id": a.id, "file": rel[len(ADDED):] if rel.startswith(ADDED) else rel, "problem": d.get("problem"), "removed": d.get("removed"),
            "pages": [{"n": p["n"], "method": p["method"], "why": p.get("why"), "confidence": p.get("confidence"), "check": p.get("check", False),
                       "text": p["text"][:6000]} for p in d["pages"][:300]]}


def cmd_page(c, a):
    rel, path = find(c, a)
    out = os.path.join(a.data, "prepared", "pages", "%s-%d-%d.png" % (a.id, a.n, stamp(path)[1]))
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        im = render(path, a.n, 110)
        im.thumbnail((1400, 1400))
        im.save(out + ".tmp", "PNG")
        os.replace(out + ".tmp", out)
    return {"ok": True, "png": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("status", "read", "ocr", "finish", "show", "page"))
    ap.add_argument("--def", dest="definition", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--options")
    ap.add_argument("--settings")
    ap.add_argument("--stop-file")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--again", action="store_true", help="prepare documents again that were already done")
    ap.add_argument("--id", default="")
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    low_priority()
    try:
        with open(a.definition, encoding="utf-8-sig") as f:
            c = json.load(f)
        c["_data"] = a.data
        o = dict(DEFAULTS, **(read_json(a.options) or {} if a.options else {}))
        if o["engine"] not in ENGINES:
            raise SystemExit("unknown OCR engine: %s" % o["engine"])
        fn = {"status": lambda: cmd_status(c, a), "read": lambda: cmd_read(c, a, o), "ocr": lambda: cmd_ocr(c, a, o),
              "finish": lambda: cmd_finish(c, a, o), "show": lambda: cmd_show(c, a), "page": lambda: cmd_page(c, a)}[a.command]
        say(result=fn())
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
