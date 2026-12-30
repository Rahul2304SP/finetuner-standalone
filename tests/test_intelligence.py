"""Offline smoke tests of preparation, tuning, held-out prompts and local merging."""
from pathlib import Path
import json
import os
import sys
import tempfile
import subprocess
from test_trainers_cpu import tiny_tokenizer, run, jsonl, ROOT, ENV


def smoke(root):
    import torch
    import transformers
    torch.manual_seed(2)
    base = root / "base"
    config = transformers.LlamaConfig(vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                      num_attention_heads=2, max_position_embeddings=192)
    transformers.LlamaForCausalLM(config).save_pretrained(base)
    tiny_tokenizer(str(base))
    docs = root / "docs"
    docs.mkdir()
    for i in range(12):
        subdir = docs / ("a" if i % 2 else "b")
        subdir.mkdir(exist_ok=True)
        (subdir / ("%d.txt" % i)).write_text("Example %d. " % i + "the quick brown fox jumps over the lazy dog. " * 8)
    definition = root / "corpus.json"
    definition.write_text(json.dumps(dict(kind="folder", path=str(docs), id="demo")))
    cat = str(Path(ROOT) / "corpus" / "catalogue.py")
    args = ["--def", str(definition), "--data", str(root)]
    run(cat, "scan", *args, "--workers", "1")
    run(cat, "quality", *args, "--tokenizer", str(base), "--encoder", str(base))
    report = json.loads((root / "quality.json").read_text())
    assert report["documents"] == 12 and report["exact"] and report["semantic"] and report["flags"]["repetition"]
    run(cat, "cut", *args, "--balance", "subject", "--max-docs", "4", "--out", str(root / "sample"))
    keys = json.loads((root / "sample" / "manifest.json").read_text())["keys"]
    assert len(keys) == 4
    print("PASS  local embeddings, tokenizer counts, quality issues and balanced cut", flush=True)
    train, held = str(root / "train.jsonl"), str(root / "held.jsonl")
    jsonl(train, ["the quick brown fox jumps " * (i+1) for i in range(10)])
    jsonl(held, ["the turtle walks under the bridge. " * 5] * 2)
    dense = Path(ROOT) / "trainers" / "dense"
    out = root / "model"
    try:
        result, _ = run(str(dense / "train_llm.py"), "--base", str(base), "--train", train, "--device", "cpu", "--out", str(out),
                    "--batch", "2", "--grad-accum", "1", "--rank", "4", "--epochs", "1", "--max-len", "64", "--eval", "held=" + held,
                    "--trials", "1", "--curriculum", "--eval-steps", "1", "--patience", "1")
    except AssertionError:
        print((out / "trial-0.log").read_text(encoding="utf8")[-1600:], flush=True)
        raise
    assert result["finished"] and (out / "best" / "adapter_config.json").is_file()
    assert len(json.loads((out / "trials.json").read_text())["trials"]) == 3
    assert json.loads((out / "selection.json").read_text())["best"]["step"] > 0
    print("PASS  tuning, curriculum and validation checkpoint", flush=True)
    before = dict(base=str(base), bits=16)
    spec = dict(before=before, after=dict(**before, adapter=str(out / "adapter")),
                cases=[dict(prompt="hello", required=["hello"], forbidden=["turtle"])])
    plan = root / "comparison.json"
    plan.write_text(json.dumps(spec))
    result, _ = run(str(dense / "compare.py"), str(plan))
    assert result["scored"] == 1
    subprocess.run([sys.executable, str(dense / "merge.py"), str(base), str(out / "adapter"), str(root / "merged")],
                   env=ENV, check=True)
    assert (root / "merged" / "model.safetensors").exists()
    print("PASS  before/after benchmark and CPU adapter merge", flush=True)
    if os.getenv("TEST_QUANTIZER"):
        # llama.cpp recognises SentencePiece but not the custom BPE used for chat tests.
        # Create a separate compatible synthetic fixture for the converter.
        import sentencepiece as spm
        fixture = root / "export"
        fixture.mkdir()
        spm.SentencePieceTrainer.train(input=train, model_prefix=str(fixture / "tokenizer"), vocab_size=64,
                                      model_type="bpe", hard_vocab_limit=False, minloglevel=2)
        config.vocab_size = 64
        transformers.LlamaForCausalLM(config).save_pretrained(fixture)
        gguf = root / "model.gguf"
        subprocess.run([sys.executable, os.environ["TEST_CONVERTER"], str(fixture), "--outfile",str(gguf),"--outtype","f16"],env=ENV,check=True)
        target = root / "quant.gguf"
        subprocess.run([os.environ["TEST_QUANTIZER"], str(gguf), str(target), "Q8_0"],env=ENV,check=True)
        assert target.read_bytes().startswith(b"GGUF")
        print("PASS  llama.cpp export and quantisation")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        smoke(Path(folder))
