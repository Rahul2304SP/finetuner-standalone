"""Train a SentencePiece BPE tokenizer on a sample of the TRAINING part of a dataset.

    python -I tok.py --data <dataset dir> --out <tok dir> --vocab 32000 [--sample-chars 300000000]

Only train-*.jsonl.gz is opened, never held.jsonl.gz. Byte fallback, unk=0 bos=1 eos=2 pad=3, text kept as it is.
Writes tokenizer.model (used by pack.py, evalppl.py and the GGUF file) and tokenizer.json,
tokenizer_config.json, special_tokens_map.json so AutoTokenizer.from_pretrained(<tok dir>) works.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

SPECIALS = ("<unk>", "<s>", "</s>", "<pad>")
PIECE = 2000  # characters given to SentencePiece as one "sentence"


def chunks(text):
    """Cut at line ends into pieces of about PIECE characters (SentencePiece drops very long sentences)."""
    start = 0
    while start < len(text):
        end = start + PIECE
        if end < len(text):
            cut = text.rfind("\n", start + PIECE // 2, end)
            if cut < 0:
                cut = text.rfind(" ", start + PIECE // 2, end)
            if cut > 0:
                end = cut
        yield text[start:end]
        start = end


def sample(files, total_chars, want, seed, opened, taken):
    """Texts from the training files until `want` characters: first a hash-picked share, then the rest if short."""
    keep = 1.0 if total_chars <= want else min(1.0, 1.05 * want / total_chars)
    for wanted_side in (True, False):
        if taken["chars"] >= want or (not wanted_side and keep >= 1.0):
            return
        for path in files:
            if path not in opened:
                opened.append(path)
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    h = hashlib.blake2b(("%s:tok:%s" % (seed, row["id"])).encode("utf-8", "replace"),
                                        digest_size=8).digest()
                    if (int.from_bytes(h, "big") / 2.0 ** 64 < keep) != wanted_side:
                        continue
                    text = row["text"][:want - taken["chars"]]
                    taken["chars"] += len(text)
                    taken["docs"] += 1
                    yield text
                    if taken["chars"] >= want:
                        return


def merges_from_pieces(pieces, ranked):
    """The BPE merge list, in order, that SentencePiece learned: replay each piece with the pieces ranked before it."""
    rank = {pieces[i]: n for n, i in enumerate(ranked)}
    merges = []
    for n, i in enumerate(ranked):
        parts = list(pieces[i])
        while len(parts) > 2:
            best = None
            for j in range(len(parts) - 1):
                r = rank.get(parts[j] + parts[j + 1])
                if r is not None and r < n and (best is None or r < best[0]):
                    best = (r, j)
            if best is None:
                break
            parts[best[1]:best[1] + 2] = [parts[best[1]] + parts[best[1] + 1]]
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))
    return merges


def write_hf_files(out, sp):
    """tokenizer.json and friends, built from tokenizer.model (the env has no protobuf to convert it on load)."""
    from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers, processors
    from tokenizers.models import BPE

    size = sp.vocab_size()
    pieces = [sp.id_to_piece(i) for i in range(size)]
    vocab = {p: i for i, p in enumerate(pieces)}
    # learned pieces carry scores -0, -1, -2 ... in merge order; single characters follow them
    learned = [i for i in range(size) if len(pieces[i]) > 1 and not (sp.is_control(i) or sp.is_unknown(i)
                                                                      or sp.is_byte(i) or sp.is_unused(i))]
    learned.sort(key=lambda i: -sp.get_score(i))
    tk = Tokenizer(BPE(vocab=vocab, merges=merges_from_pieces(pieces, learned), unk_token="<unk>",
                       fuse_unk=True, byte_fallback=True))
    tk.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=False)
    tk.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
                                    decoders.Strip(content=" ", left=1)])
    tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIALS])
    tk.post_processor = processors.TemplateProcessing(single="<s> $A", pair="<s> $A $B", special_tokens=[("<s>", 1)])
    tk.save(os.path.join(out, "tokenizer.json"))
    names = {"unk_token": "<unk>", "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"}
    common.write_json(os.path.join(out, "tokenizer_config.json"),
                      {"tokenizer_class": "LlamaTokenizer", "add_bos_token": True, "add_eos_token": False,
                       "clean_up_tokenization_spaces": False, "legacy": False, **names})
    common.write_json(os.path.join(out, "special_tokens_map.json"), names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--sample-chars", type=int, default=300_000_000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--threads", type=int, default=common.default_workers())
    a = ap.parse_args()
    if a.vocab > 1_000_000:
        raise common.Fail("vocab must be at most 1,000,000", 2)
    import sentencepiece as spm

    files = sorted(p.replace("\\", "/") for p in glob.glob(glob.escape(a.data) + "/train-[0-9]*.jsonl.gz"))
    if not files:
        raise common.Fail("no train-*.jsonl.gz in %s" % a.data, 2)
    total = common.read_json(os.path.join(a.data, "manifest.json"))["parts"]["train"]["chars"]
    os.makedirs(a.out, exist_ok=True)
    opened, taken, parity = [], {"chars": 0, "docs": 0}, []

    def sentences():
        for text in sample(files, total, a.sample_chars, a.seed, opened, taken):
            if len(parity) < 200:
                parity.append(text[:1500].strip())
            yield from chunks(text)

    spm.SentencePieceTrainer.train(
        sentence_iterator=sentences(), model_prefix=os.path.join(a.out, "tokenizer"), vocab_size=a.vocab,
        model_type="bpe", byte_fallback=True, character_coverage=0.9999, unk_id=0, bos_id=1, eos_id=2, pad_id=3,
        unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>", pad_piece="<pad>", normalization_rule_name="identity",
        remove_extra_whitespaces=False, max_sentence_length=4 * PIECE + 16, input_sentence_size=0,
        num_threads=a.threads, minloglevel=1)
    model = os.path.join(a.out, "tokenizer.model")
    sp = spm.SentencePieceProcessor(model_file=model)
    write_hf_files(a.out, sp)

    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(a.out)
    equal = sum(1 for t in parity if hf(t)["input_ids"] == [sp.bos_id()] + sp.encode(t))
    return {"out": a.out, "vocab": sp.vocab_size(), "sampled_chars": taken["chars"], "sampled_docs": taken["docs"],
            "train_chars": total, "files_opened": [os.path.basename(p) for p in opened],
            "hf_parity": "%d/%d" % (equal, len(parity)), "tokenizer_sha256": common.sha256_file(model)}


if __name__ == "__main__":
    common.run_main("tok", main)
