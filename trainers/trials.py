"""Bounded successive training trials. Use a development slice of training data only."""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def tune(a, emit):
    if not a.trials or a.trial_steps:
        return
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    report = root / "trials.json"
    if report.exists():
        best = json.loads(report.read_text(encoding="utf8"))["selected"]
    else:
        from itertools import islice
        with open(a.train, encoding="utf8") as f:
            rows = list(islice((line for line in f if line.strip()), 256))
        if len(rows) < 4:
            raise ValueError("Trials need at least four training rows.")
        results = []
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dev = Path(tmp) / "dev.jsonl"
            train = Path(tmp) / "train.jsonl"
            # Include at least one long row so a tiny development set survives minimum-length filtering.
            longest = max(range(len(rows)), key=lambda i: len(rows[i]))
            rows[0], rows[longest] = rows[longest], rows[0]
            n = max(1, len(rows) // 8)
            dev.write_text("".join(rows[:n]), encoding="utf8")
            train.write_text("".join(rows[n:]), encoding="utf8")
            original = sys.argv[1:]
            args = []
            i = 0
            while i < len(original):
                if original[i] in ("--eval", "--trials", "--max-seconds", "--patience", "--eval-steps"):
                    i += 2
                elif original[i] == "--resume":
                    i += 1
                else:
                    args.append(original[i])
                    i += 1
            group = a.batch * a.grad_accum
            choices = sorted(b for b in range(1, min(64, group) + 1) if group % b == 0)
            for index, scale in enumerate((1., .5, 1.5)):
                if (root / "STOP").exists():
                    raise RuntimeError("Stopped during tuning")
                batch = [a.batch, max([b for b in choices if b < a.batch] or [a.batch]),
                         min([b for b in choices if b > a.batch] or [a.batch])][index]
                rank = a.rank if a.init_adapter or getattr(a, "full", False) else max(1, round(a.rank * scale))
                settings = dict(rank=rank, batch=batch, grad_accum=group//batch, lr=a.lr*scale)
                folder = Path(tmp) / str(index)
                command = [sys.executable, sys.argv[0], *args, "--out", str(folder), "--train", str(train),
                           "--eval", "dev=" + str(dev), "--trial-steps", str(a.trials), "--save-steps", "0"]
                for k, v in settings.items():
                    command.extend(["--" + k.replace("_","-"), str(v)])
                emit(stage="trial", step=index+1, of=3, message="Benchmarking candidate")
                start = time.monotonic()
                with open(root / ("trial-%d.log" % index), "w", encoding="utf8") as log:
                    rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
                elapsed = time.monotonic() - start
                score = folder / "eval-after.json"
                loss = json.loads(score.read_text(encoding="utf8")).get("dev", {}).get("loss") if rc == 0 and score.exists() else None
                if loss is None or not math.isfinite(loss):
                    emit(stage="note", message="Trial %d failed. See trial-%d.log." % (index+1,index))
                    continue
                results.append(dict(settings=settings, loss=loss, seconds=elapsed, updates=a.trials))
        if not results:
            raise RuntimeError("No trial produced a development score. Check trial logs, row lengths and available memory.")
        best = min(results, key=lambda r: (r["loss"], r["seconds"]))["settings"]
        pending = root / "trials.tmp"
        pending.write_text(json.dumps(dict(selected=best, trials=results), indent=2), encoding="utf8")
        pending.replace(report)
    for k, v in best.items():
        setattr(a, k, v)
    emit(stage="note", message="Best development loss selected " + json.dumps(best))
