"""Size a run before starting it: parameters, steps, hours, disk for checkpoints. No model is built.

    python -I plan.py --size <name> --tokens <N> [--ctx 1024] [--batch 32] [--accum 1]
                      [--speed <tokens per second> | --from-run <run dir>] [--vocab 32000]
"""
import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", required=True, choices=list(common.SIZES))
    ap.add_argument("--tokens", required=True, type=int)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--vocab", type=int, default=32000)
    speed = ap.add_mutually_exclusive_group()
    speed.add_argument("--speed", type=float, help="tokens per second")
    speed.add_argument("--from-run", help="take the measured speed from this run folder's log")
    a = ap.parse_args()
    if min(a.tokens, a.ctx, a.batch, a.accum) <= 0:
        raise common.Fail("tokens, ctx, batch and accum must be above zero", 2)

    warnings, measured, source = [], a.speed, "--speed" if a.speed else None
    if a.from_run:
        with open(os.path.join(a.from_run, "log.jsonl"), "r", encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        speeds = [r["tokens_per_s"] for r in rows if r.get("type") == "train" and r["step"] > 1]
        if speeds:
            measured, source = statistics.median(speeds), "median of %d log lines of %s" % (len(speeds), a.from_run)
        run_file = os.path.join(a.from_run, "run.json")
        if os.path.exists(run_file):
            run = common.read_json(run_file)
            differs = ["%s %s" % (k, run.get(k)) for k, v in (("size", a.size), ("ctx", a.ctx)) if run.get(k) != v]
            if differs:
                warnings.append("the measured run had %s: its speed does not carry over" % " and ".join(differs))

    params = common.param_count(a.size, a.vocab)
    per_step = a.ctx * a.batch * a.accum
    steps = math.ceil(a.tokens / per_step)
    # a checkpoint holds float32 weights (4 bytes) and AdamW's two moments (8 bytes) per parameter
    checkpoint = params * 12
    result = {"size": a.size, "parameters": params, "parameters_millions": round(params / 1e6, 1), "vocab": a.vocab,
              "tokens": a.tokens, "ctx": a.ctx, "batch": a.batch, "accum": a.accum, "steps": steps,
              "tokens_per_s": measured, "speed_from": source,
              "hours": round(a.tokens / measured / 3600, 3) if measured else None,
              "checkpoint_gb": round(checkpoint / 1e9, 3),
              "checkpoints_disk_gb": round(4 * checkpoint / 1e9, 3),
              "disk_note": "peak: the last 2 and the best, plus one being written", "warnings": warnings}
    if not measured:
        result["note"] = "no speed is known, so no hours are given: pass --speed or --from-run <run dir>"
    print("%s: %.1f million parameters, %d steps" % (a.size, params / 1e6, steps))
    return result


if __name__ == "__main__":
    common.run_main("plan", main)
