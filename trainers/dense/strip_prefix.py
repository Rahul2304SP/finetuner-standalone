"""TASK-271 (Krea 2 recipe): make a copy of a .safetensors file whose tensor names have a prefix taken off.

The Lustify Krea 2 file carries ComfyUI's prefix `model.diffusion_model.` on all 430 tensor names; musubi-tuner loads the DiT with
strict=True and no renaming, so it needs the names without it. A safetensors file is: 8 bytes (little-endian header length), a JSON
header, then the data section. Offsets in the header are relative to the START OF THE DATA SECTION, so a new header with new names and
the same offsets in front of the byte-for-byte copied data section is a valid file. No torch, standard library only.

    python strip_prefix.py --src A.safetensors --dst B.safetensors --prefix model.diffusion_model. [--verify] [--reuse-if-fresh]
    python strip_prefix.py --selftest

--verify compares the SHA-256 of every tensor's byte range in the copy with the same range of the source.
--reuse-if-fresh keeps an earlier copy while the source's size and mtime still match the note written beside it (<dst>.meta.json).
--keep-free-gb N refuses, before writing anything, a copy that would leave the drive with under N GB free. The Krea 2 recipe makes
the copy in the job's work folder at the start of the job's GPU time and the job runner deletes it when the job ends (owner 26-Nov:
not kept on disk between jobs).
Prints one JSON object per line: {"stage":..,"progress":..}, and a last {"result":{...}}. Content-blind (counts and sizes only).
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile

CHUNK = 64 * 1024 * 1024
MAX_HEADER = 100 * 1024 * 1024


def emit(**kw):
    print(json.dumps(kw), flush=True)


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError("not a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n < 2 or n > MAX_HEADER:
            raise ValueError("the safetensors header length is not believable")
        header = json.loads(f.read(n))
    return header, 8 + n


def strip_header(header, prefix):
    """-> (new header, number of names changed). Offsets are untouched. A name that already lacks the prefix is kept as it is."""
    out, changed = {}, 0
    for k, v in header.items():
        if k == "__metadata__":
            out[k] = v
            continue
        nk = k[len(prefix):] if k.startswith(prefix) else k
        changed += nk != k
        if nk in out:
            raise ValueError("two tensors would get the same name after the prefix is taken off")
        out[nk] = v
    return out, changed


def encode_header(header):
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((8 - len(blob) % 8) % 8)  # the data section starts on an 8-byte boundary, as the format advises
    return struct.pack("<Q", len(blob)) + blob


def tensor_ranges(header):
    return sorted(((v["data_offsets"][0], v["data_offsets"][1], k) for k, v in header.items() if k != "__metadata__"))


def range_hash(path, data_start, begin, end):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(data_start + begin)
        left = end - begin
        while left > 0:
            b = f.read(min(CHUNK // 4, left))
            if not b:
                raise ValueError("the file ended inside a tensor")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def check_room(dst_dir, need_bytes, keep_free_gb):
    """refuses before writing anything when the copy would leave the drive under keep_free_gb free"""
    import shutil
    free = shutil.disk_usage(dst_dir).free
    if free - need_bytes < keep_free_gb * 1e9:
        raise ValueError(f"not enough free disk: the training copy needs {need_bytes / 1e9:.1f} GB and would leave {(free - need_bytes) / 1e9:.0f} GB free on that drive (the floor is {keep_free_gb:g} GB)")


def strip_file(src, dst, prefix, verify=False, progress=lambda stage, pct: None, keep_free_gb=None):
    header, src_start = read_header(src)
    new, changed = strip_header(header, prefix)
    if changed == 0:
        raise ValueError("no tensor name carries that prefix: nothing to strip")
    total = os.path.getsize(src) - src_start
    head = encode_header(new)
    part = dst + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if keep_free_gb is not None:
        check_room(os.path.dirname(os.path.abspath(dst)), total + len(head), keep_free_gb)
    with open(src, "rb") as fi, open(part, "wb") as fo:
        fo.write(head)
        fi.seek(src_start)
        done = 0
        while done < total:
            b = fi.read(min(CHUNK, total - done))
            if not b:
                raise ValueError("the source ended early")
            fo.write(b)
            done += len(b)
            progress("copying", round(100 * done / max(1, total) * (0.5 if verify else 1)))
    dst_start = len(head)
    if os.path.getsize(part) - dst_start != total:
        raise ValueError("the copy's data section is not the size of the source's")
    if verify:
        ranges = tensor_ranges(header)
        for i, (b, e, name) in enumerate(ranges):
            if range_hash(src, src_start, b, e) != range_hash(part, dst_start, b, e):
                os.remove(part)
                raise ValueError("a tensor's bytes differ between the source and the copy")
            progress("verifying", 50 + round(50 * (i + 1) / len(ranges)))
    os.replace(part, dst)
    return {"tensors": len(header) - ("__metadata__" in header), "renamed": changed, "bytes": os.path.getsize(dst), "verified": bool(verify)}


def meta_path(dst):
    return dst + ".meta.json"


def fresh(src, dst, prefix):
    try:
        with open(meta_path(dst)) as f:
            m = json.load(f)
        st = os.stat(src)
        return os.path.exists(dst) and m.get("src_size") == st.st_size and m.get("src_mtime_ns") == st.st_mtime_ns and m.get("prefix") == prefix and m.get("dst_size") == os.path.getsize(dst) and m.get("complete") is True
    except Exception:
        return False


def write_meta(src, dst, prefix, info):
    st = os.stat(src)
    tmp = meta_path(dst) + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"src": os.path.basename(src), "src_size": st.st_size, "src_mtime_ns": st.st_mtime_ns, "prefix": prefix, "dst_size": os.path.getsize(dst), "complete": True, **info}, f)
    os.replace(tmp, meta_path(dst))


def make_fixture(path, names, prefix, tensors=3):
    """a tiny safetensors file built with struct and json only (used by the selftest and by the tests)"""
    header, data, off = {}, b"", 0
    for i, n in enumerate(names[:tensors]):
        blob = bytes((i * 31 + j) % 251 for j in range(64 + 16 * i))
        header[prefix + n] = {"dtype": "U8", "shape": [len(blob)], "data_offsets": [off, off + len(blob)]}
        data += blob
        off += len(blob)
    header["__metadata__"] = {"format": "pt"}
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + data)


def selftest():
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "a.safetensors"), os.path.join(d, "a-dit.safetensors")
        make_fixture(src, ["blocks.0.attn.qknorm.knorm.scale", "blocks.0.mod.lin", "txtfusion.refiner_blocks.1.mlp.down.weight"], "model.diffusion_model.")
        info = strip_file(src, dst, "model.diffusion_model.", verify=True)
        h1, s1 = read_header(src)
        h2, s2 = read_header(dst)
        names2 = sorted(k for k in h2 if k != "__metadata__")
        assert names2 == sorted(k[len("model.diffusion_model."):] for k in h1 if k != "__metadata__"), names2
        assert all(not k.startswith("model.diffusion_model.") for k in names2)
        assert [v["data_offsets"] for k, v in sorted(h1.items()) if k != "__metadata__"] == [v["data_offsets"] for k, v in sorted(((("model.diffusion_model." + k), v) for k, v in h2.items() if k != "__metadata__"))], "offsets changed"
        with open(src, "rb") as a, open(dst, "rb") as b:
            a.seek(s1)
            b.seek(s2)
            assert a.read() == b.read(), "the data section differs"
        assert s2 % 8 == 0
        write_meta(src, dst, "model.diffusion_model.", info)
        assert fresh(src, dst, "model.diffusion_model.")
        os.utime(src, ns=(1, 1))
        assert not fresh(src, dst, "model.diffusion_model."), "a changed source must not be reused"
        try:
            strip_file(dst, os.path.join(d, "b.safetensors"), "model.diffusion_model.")
            raise SystemExit("a file without the prefix must be refused")
        except ValueError:
            pass
        try:  # a floor no drive can meet: refused before anything is written
            strip_file(src, os.path.join(d, "c.safetensors"), "model.diffusion_model.", keep_free_gb=1e12)
            raise SystemExit("a copy that would break the free-disk floor must be refused")
        except ValueError as e:
            assert "not enough free disk" in str(e) and not os.path.exists(os.path.join(d, "c.safetensors.part")), e
        strip_file(src, os.path.join(d, "e.safetensors"), "model.diffusion_model.", keep_free_gb=0)
    emit(result={"ok": True, "selftest": "strip_prefix"})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--prefix", default="model.diffusion_model.")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--reuse-if-fresh", action="store_true")
    ap.add_argument("--keep-free-gb", type=float, default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.src or not a.dst:
        ap.error("--src and --dst are required")
    if a.reuse_if_fresh and fresh(a.src, a.dst, a.prefix):
        emit(stage="reuse", progress=100)
        emit(result={"ok": True, "reused": True, "bytes": os.path.getsize(a.dst)})
        return 0
    last = [-1]

    def prog(stage, pct):
        if pct != last[0] and (pct % 5 == 0):
            last[0] = pct
            emit(stage=stage, progress=pct)
    info = strip_file(a.src, a.dst, a.prefix, verify=a.verify, progress=prog, keep_free_gb=a.keep_free_gb)
    write_meta(a.src, a.dst, a.prefix, info)
    emit(result={"ok": True, "reused": False, **info})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # the kind of error and the message (no file content is ever in it)
        emit(result={"ok": False, "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)
