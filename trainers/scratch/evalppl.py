"""Measure a checkpoint: loss and perplexity over the fixed held-back windows, or over any text file.

    python -I evalppl.py --ckpt <ckpt dir> --packed <dir> [--windows 200] [--ctx 1024] [--device cuda|cpu]
    python -I evalppl.py --ckpt <ckpt dir> --text <file> [--windows 200] [--ctx 1024]

Without --ctx: 1024, or the length the model was trained at if that is shorter.
A model too big for one card is split across the cards there are (--procs, spread.py).
The windows are the same as train.py's, so the numbers can be compared with its log.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import spread  # noqa: E402


def outline(folder):
    """The model's config, how many weights it has and whether they are 16-bit, without loading it."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(folder)
    with torch.device("meta"):
        params = sum(p.numel() for p in AutoModelForCausalLM.from_config(config).parameters())
    kind = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    return config, params, "bfloat16" in str(kind)


def cards_needed(folder):
    import torch

    _, params, half = outline(folder)
    have = torch.cuda.get_device_properties(0).total_memory * 0.8
    return max(1, math.ceil(params * (2 if half else 4) / have))


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--packed")
    ap.add_argument("--text", help="measure this text file instead of the held-back part")
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", choices=["cuda", "cpu"])
    ap.add_argument("--procs", default="auto", help="processes on this machine, one per card")
    return ap


def main():
    a = parser().parse_args()
    if not a.packed and not a.text:
        raise common.Fail("give --packed or --text", 2)

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cards, me = spread.world(), spread.rank()
    if cards > 1:
        config, _, half = outline(a.ckpt)
        spread.start(device)
        model = spread.build(config, device, half, 0)
        spread.read_weights(model, a.ckpt)
        model.eval()
    else:
        config, _, half = outline(a.ckpt)
        model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16 if half else torch.float32).to(device).eval()
    trained = model.config.max_position_embeddings
    ctx = a.ctx or min(1024, trained)
    warnings = []
    if ctx > trained:
        warnings.append("ctx %d is longer than the %d the model was trained at" % (ctx, trained))
    if a.text:
        tk = common.Tok(a.ckpt)
        with open(a.text, "r", encoding="utf-8", errors="replace") as f:
            body = f.read()
            tokens = np.asarray([tk.bos] + tk.encode([body])[0] + [tk.eos], dtype=np.int64)
        per_token = len(body) / max(1, len(tokens))  # standalone: lets two tokenizers be compared, in bits per character
        if len(tokens) < ctx + 1:
            ctx = len(tokens) - 1
    else:
        meta = common.read_json(os.path.join(a.packed, "meta.json"))
        if common.sha256_file(common.tok_file(a.ckpt)) != meta["tokenizer_sha256"]:
            raise common.Fail("the data was packed with another tokenizer than this checkpoint's", 2)
        tokens = np.memmap(os.path.join(a.packed, "held.bin"), dtype=meta.get("dtype", "uint16"), mode="r")
    starts = common.fixed_window_starts(len(tokens), ctx, a.windows)
    loss = common.window_loss(model, tokens, starts, ctx, a.batch, device, me, cards)
    extra = {"chars_per_token": per_token, "bits_per_char": loss / math.log(2) / max(per_token, 1e-9)} if a.text else {}
    return {**extra, "checkpoint": a.ckpt, "measured": a.text or "held-back", "loss": loss, "ppl": math.exp(min(loss, 700)),
            "windows": len(starts), "ctx": ctx, "predicted_tokens": len(starts) * ctx,
            "vocab_size": model.config.vocab_size, "cards": cards, "warnings": warnings}


if __name__ == "__main__":
    args = parser().parse_args()
    if args.procs != "auto":
        spread.relaunch(args.procs)
    elif args.device != "cpu":
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            need = min(cards_needed(args.ckpt), torch.cuda.device_count())
            spread.relaunch(need)
    common.run_main("evalppl", main)
