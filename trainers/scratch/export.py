"""Turn a checkpoint into a GGUF file and check that llama.cpp can run it.

    python -I export.py --ckpt <ckpt dir> --out <file.gguf> [--outtype f16] [--no-try]

Runs llama.cpp's convert_hf_to_gguf.py, then (unless --no-try) llama-completion on the CPU for 24 tokens.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

LLAMA_CPP = os.environ.get("TRAINLAB_LLAMA_CPP") or "tools/llama.cpp"
LLAMA_BIN = os.environ.get("TRAINLAB_LLAMA_BIN") or "tools/llama.cpp"


def run(command, env, timeout):
    try:
        return subprocess.run(command, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:  # subprocess.run has already ended the process it started
        raise common.Fail("%s did not finish within %d s" % (os.path.basename(command[0]), timeout))


def tail(data, lines=8):
    return data.decode("utf-8", "replace").strip().splitlines()[-lines:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0", "auto"])
    ap.add_argument("--no-try", action="store_true")
    ap.add_argument("--prompt", default="The results of our study show that")
    ap.add_argument("--converter", default=LLAMA_CPP, help="llama.cpp source folder with convert_hf_to_gguf.py")
    ap.add_argument("--llama-bin", default=LLAMA_BIN, help="folder with llama-completion.exe")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=os.path.join(a.converter, "gguf-py"),
               CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")  # no cache files in the converter's folder
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    command = [sys.executable, os.path.join(a.converter, "convert_hf_to_gguf.py"), os.path.abspath(a.ckpt),
               "--outfile", out, "--outtype", a.outtype]
    done = run(command, env, 3600)
    if done.returncode or not os.path.exists(out):
        raise common.Fail("the converter failed (exit %d)" % done.returncode, output=tail(done.stderr))
    result = {"gguf": out, "bytes": os.path.getsize(out), "outtype": a.outtype, "tried": not a.no_try}
    if a.no_try:
        return result
    command = [os.path.join(a.llama_bin, "llama-completion.exe"), "-m", out, "-p", a.prompt, "-n", "24", "-no-cnv",
               "--no-warmup", "-ngl", "0", "--no-display-prompt", "--seed", "1"]
    done = run(command, env, 600)
    if done.returncode:
        raise common.Fail("llama-completion failed (exit %d)" % done.returncode, gguf=out, output=tail(done.stderr))
    text = done.stdout.decode("utf-8", "replace").replace("\r", "")
    if not text:
        raise common.Fail("llama-completion wrote nothing", gguf=out, output=tail(done.stderr))
    lines = [l for l in text.split("\n") if l.strip()]
    result.update(prompt=a.prompt, first_line=lines[0][:500] if lines else "", completion_chars=len(text))
    if not lines:
        result["warnings"] = ["the model wrote only blank space (a barely trained model does this)"]
    return result


if __name__ == "__main__":
    common.run_main("export", main)
