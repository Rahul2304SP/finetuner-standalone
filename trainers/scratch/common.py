"""Small pieces shared by the trainlab programs: the size table, the JSON summary line, hashing, windows."""
import hashlib
import json
import os
import sys
import time
import traceback

# name -> (hidden, layers, heads, intermediate)
SIZES = {
    "tiny": (128, 4, 4, 512),
    "s50": (512, 8, 8, 2048),
    "s125": (768, 12, 12, 3072),
    "s350": (1024, 24, 16, 4096),
    "s1b": (1536, 36, 24, 6144),
}
# The input and output embeddings share one matrix (see BUILD-REPORT.md: this is what keeps s125 near 125 million).
TIE_EMBEDDINGS = True
TOKENIZER_FILES = ("tokenizer.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


SHAPE_KEYS = ("hidden", "layers", "heads", "inter", "experts", "per_token", "expert_inter")


def shape_of(size, text=""):
    """The shape of one of the named sizes, or of any other size as web/size.js wrote it out:
    kind,hidden,layers,heads,inter,experts,perToken,expertInter (kind is dense or moe)."""
    if size != "custom":
        hidden, layers, heads, inter = SIZES[size]
        return {"kind": "dense", "hidden": hidden, "layers": layers, "heads": heads, "inter": inter,
                "experts": 0, "per_token": 0, "expert_inter": 0}
    parts = str(text).split(",")
    if len(parts) != 1 + len(SHAPE_KEYS) or parts[0] not in ("dense", "moe") or not all(p.isdigit() for p in parts[1:]):
        raise Fail("--shape must be kind,hidden,layers,heads,inter,experts,perToken,expertInter", 2)
    shape = {"kind": parts[0], **{k: int(v) for k, v in zip(SHAPE_KEYS, parts[1:])}}
    needed = ("hidden", "layers", "heads") + (("experts", "per_token", "expert_inter") if parts[0] == "moe" else ("inter",))
    if not all(shape[k] >= 1 for k in needed) or shape["hidden"] % shape["heads"] or shape["per_token"] > shape["experts"]:
        raise Fail("--shape: a part is missing, or the hidden size does not divide by the heads", 2)
    return shape


def param_count(size, vocab, tie=TIE_EMBEDDINGS):
    """Exact parameter count of the model train.py builds (no bias terms). size: a name, or a shape."""
    s = shape_of(size) if isinstance(size, str) else size
    hidden = s["hidden"]
    per_layer = 4 * hidden * hidden + 2 * hidden
    if s["kind"] == "moe":  # attention also scales its two query figures; then the router and the experts
        per_layer += 2 * (hidden // s["heads"]) + s["experts"] * hidden + 3 * s["experts"] * hidden * s["expert_inter"]
    else:
        per_layer += 3 * hidden * s["inter"]
    return (1 if tie else 2) * vocab * hidden + s["layers"] * per_layer + hidden


def emit(summary):
    """The one JSON line every program ends with. ASCII, so no console can choke on it."""
    sys.stdout.write(json.dumps(summary, ensure_ascii=True) + "\n")
    sys.stdout.flush()


class Fail(Exception):
    def __init__(self, message, code=1, **extra):
        super().__init__(message)
        self.code = code
        self.extra = extra


def run_main(program, main):
    """Run main(); whatever happens, the last line of output is a JSON summary.
    When the work is split across cards, only the first process reports success."""
    try:
        summary = main() or {}
        code = summary.pop("_exit", 0)
        if code or not int(os.environ.get("RANK", 0)):
            emit({"program": program, "ok": code == 0, **summary})
    except Fail as e:
        emit({"program": program, "ok": False, "error": str(e), **e.extra})
        code = e.code
    except KeyboardInterrupt:
        emit({"program": program, "ok": False, "error": "interrupted"})
        code = 130
    except Exception as e:  # noqa: BLE001 - the summary line must still be printed
        traceback.print_exc()
        emit({"program": program, "ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:500])})
        code = 1
    sys.exit(code)


def note(message):
    sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), message))
    sys.stderr.flush()


def tok_file(folder):
    """the file that identifies a tokenizer folder: our own SentencePiece model, or a ready-made tokenizer.json"""
    model = os.path.join(folder, "tokenizer.model")
    return model if os.path.exists(model) else os.path.join(folder, "tokenizer.json")


class Tok:
    """one face for both kinds of tokenizer: encode(list of texts) -> list of id lists, bos, eos, size"""

    def __init__(self, folder):
        model = os.path.join(folder, "tokenizer.model")
        self.sp = None
        if os.path.exists(model):
            try:
                import sentencepiece as spm
                sp = spm.SentencePieceProcessor(model_file=model)
                self.sp, self.bos, self.eos, self.size = sp, sp.bos_id(), sp.eos_id(), sp.vocab_size()
                if self.bos >= 0 and self.eos >= 0:
                    return
                self.sp = None
            except (ImportError, RuntimeError, OSError):
                self.sp = None
        from transformers import AutoTokenizer
        self.hf = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
        eos = self.hf.eos_token_id
        bos = self.hf.bos_token_id
        self.eos = eos if eos is not None else (bos if bos is not None else 0)
        self.bos = bos if bos is not None else self.eos
        self.size = len(self.hf)

    def encode(self, texts):
        if self.sp:
            return self.sp.encode(texts)
        return self.hf(texts, add_special_tokens=False, verbose=False)["input_ids"]


def dtype_for(vocab):
    return "uint16" if vocab < 65536 else "uint32"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def replace(src, dst):
    """os.replace with a few retries: on Windows a virus scanner can hold a new file for a moment."""
    for attempt in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def write_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
    replace(tmp, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def default_workers():
    return max(1, min(8, (os.cpu_count() or 4) - 2))


def fixed_window_starts(n_tokens, ctx, windows):
    """The same window starts every time: up to `windows` non-overlapping windows of ctx+1, spread over the data."""
    if n_tokens < ctx + 1:
        raise Fail("the data holds %d tokens, fewer than one window of %d" % (n_tokens, ctx + 1))
    n = max(1, min(windows, (n_tokens - 1) // ctx))
    if n == 1:
        return [0]
    last = n_tokens - ctx - 1
    return [i * last // (n - 1) for i in range(n)]


def window_loss(model, tokens, starts, ctx, batch, device, rank=0, world=1):
    """Mean cross-entropy per predicted token over the given windows of a token array.
    Split across cards, each takes its share of the windows and all of them get the same answer."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    # every card must make the same number of passes: short shares are padded with windows that are not counted
    padded = list(starts) + [None] * (-len(starts) % world)
    mine = padded[rank::world]
    with torch.no_grad():
        for i in range(0, len(mine), batch):
            part = mine[i:i + batch]
            rows = np.stack([np.asarray(tokens[(s or 0):(s or 0) + ctx + 1], dtype=np.int64) for s in part])
            x = torch.from_numpy(rows).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(input_ids=x[:, :-1], use_cache=False).logits
            real = torch.tensor([s is not None for s in part], device=device)
            each = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
            total += each.reshape(len(part), -1)[real].sum().item()
            count += int(real.sum()) * ctx
    if world > 1:
        import torch.distributed as dist

        both = torch.tensor([total, count], dtype=torch.float64, device=device)
        dist.all_reduce(both)
        total, count = float(both[0]), float(both[1])
    if was_training:
        model.train()
    return total / count
