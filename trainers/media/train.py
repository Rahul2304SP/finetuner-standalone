"""Teaches a picture or video model from a folder of files and captions, with that model's own trainer.

    python train.py --family flux2-dev|wan22-i2v-14b|wan21-i2v-14b|ltx25 --data <folder> --out <folder> --name <name>
                    --work <this run's folder> [--models <downloads, kept>] [--steps N] [--lr X] [--rank N] [--token-file F] [--plan]
                    [--weights <a model folder already here>] [--musubi <a musubi-tuner already installed>]

The folder holds pictures or clips, each with a .txt of the same name that says what it shows. The script downloads the
model and the trainer into --models (files already there are kept), prepares the files in --work, trains, and leaves the
LoRA in --out. Progress and loss are printed as one JSON object a line.
It is what a rented machine runs (app/rentmedia.mjs sends it), and it needs Linux for LTX. --plan prints what would run,
without downloading or running anything.

Trainers: musubi-tuner (FLUX.2, Wan) and Lightricks' ltx-trainer (LTX-2.5), each pinned to one commit below.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request

MUSUBI = ("kohya-ss/musubi-tuner", "f8a1b03794a49239a3539015075f5123d6c07d66")
LTX = ("Lightricks/LTX-2", "c3a7efb18256cba2d76cc32f5b47811d7c9ad642")
PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
CLIPS = (".mp4", ".mov", ".mkv", ".webm", ".avi")
WAN_RES, WAN_FRAMES = (480, 272), 81  # as this PC's own Wan recipe: 5 seconds at 16 frames a second
LTX_BUCKET = [768, 512, 49]

WAN_REPO = "Wan-AI/Wan2.1-I2V-14B-720P"
WAN_T5 = (WAN_REPO, "models_t5_umt5-xxl-enc-bf16.pth")
WAN_VAE = (WAN_REPO, "Wan2.1_VAE.pth")
WAN_CLIP = (WAN_REPO, "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth")
W22 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
W21 = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
FLUX = "black-forest-labs/FLUX.2-dev"  # asks for a Hugging Face sign-in
LTXR = "Lightricks/LTX-2.5"  # asks for a Hugging Face sign-in

FILES = {
    "flux2-dev": {"dit": (FLUX, "flux2-dev.safetensors"), "vae": (FLUX, "ae.safetensors"),
                  **{"te%d" % i: (FLUX, "text_encoder/model-%05d-of-00010.safetensors" % i) for i in range(1, 11)}},
    "wan22-i2v-14b": {"high": (W22, "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors"),
                      "low": (W22, "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors"), "t5": WAN_T5, "vae": WAN_VAE},
    "wan21-i2v-14b": {"dit": (W21, "split_files/diffusion_models/wan2.1_i2v_480p_14B_fp16.safetensors"), "t5": WAN_T5, "vae": WAN_VAE, "clip": WAN_CLIP},
    "ltx25": {"dit": (LTXR, "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"), "te": (LTXR, "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
              "vae": (LTXR, "vae/ltx-2.5-video-vae-bf16.safetensors")},
}
KIND = {"flux2-dev": "pictures", "wan22-i2v-14b": "clips", "wan21-i2v-14b": "clips", "ltx25": "clips"}
DEFAULTS = {"flux2-dev": (1500, 1e-4, 32), "wan22-i2v-14b": (240, 2e-4, 32), "wan21-i2v-14b": (400, 2e-4, 32), "ltx25": (2000, 1e-4, 32)}  # steps, learning rate, rank


class Fail(Exception):
    pass


def say(stage, **more):
    print(json.dumps({"stage": stage, **more}), flush=True)


def card_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def swap_blocks(free, full_free, per_block, most):
    """How many of the model's blocks to keep in ordinary memory so that the rest fit on the card."""
    if free is None:
        return most
    return 0 if free >= full_free else max(1, min(most, math.ceil((full_free - free) / per_block)))


def items(data, kind):
    exts = PICTURES if kind == "pictures" else CLIPS
    found = sorted(n for n in os.listdir(data) if n.lower().endswith(exts))
    if not found:
        raise Fail("no %s in %s" % (kind, data))
    return [os.path.join(data, n) for n in found]


def caption_of(path, name):
    side = os.path.splitext(path)[0] + ".txt"
    if os.path.exists(side):
        with open(side, encoding="utf-8-sig") as f:
            text = f.read().strip()
        if text:
            return text
    return "a %s of %s" % ("video" if path.lower().endswith(CLIPS) else "photo", name)


def toml_path(p):
    return p.replace("\\", "/")


def musubi_dataset(family, folder, cache):
    head = '[general]\nresolution = [%d, %d]\ncaption_extension = ".txt"\nbatch_size = 1\nenable_bucket = true\n'
    if KIND[family] == "pictures":
        return head % (1024, 1024) + '\n[[datasets]]\nimage_directory = "%s"\ncache_directory = "%s"\nnum_repeats = 1\n' % (toml_path(folder), toml_path(cache))
    return head % WAN_RES + 'bucket_no_upscale = false\n\n[[datasets]]\nvideo_directory = "%s"\ncache_directory = "%s"\nframe_extraction = "full"\nmax_frames = %d\n' % (toml_path(folder), toml_path(cache), WAN_FRAMES)


def musubi_commands(a, paths, toml, count, free, python):
    """[(label, argv, file that shows it was already done)]"""
    script = lambda n: os.path.join("src", "musubi_tuner", n)  # noqa: E731
    launch = lambda precision: [python, "-m", "accelerate.commands.launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", precision]  # noqa: E731
    epochs = max(1, min(400, math.ceil(a.steps / count)))
    common = ["--dataset_config", toml, "--network_dim", str(a.rank), "--network_alpha", str(a.rank), "--sdpa", "--optimizer_type", "adamw8bit", "--gradient_checkpointing",
              "--learning_rate", str(a.lr), "--max_data_loader_n_workers", "2", "--persistent_data_loader_workers", "--max_train_epochs", str(epochs),
              "--save_every_n_epochs", str(max(1, epochs // 4)), "--seed", "42", "--output_dir", a.out]
    if a.family == "flux2-dev":
        version = ["--model_version", "dev"]
        te = paths["te1"]
        blocks = swap_blocks(free, 44000, 400, 29)  # 29 is all musubi can move off the card for FLUX.2 dev
        return [
            ("reading the pictures", [python, script("flux_2_cache_latents.py"), "--dataset_config", toml, "--vae", paths["vae"], *version], None),
            ("reading the captions", [python, script("flux_2_cache_text_encoder_outputs.py"), "--dataset_config", toml, "--text_encoder", te, "--batch_size", "4",
                                      *version, *(["--device", "cpu"] if free is None or free < 60000 else [])], None),
            ("training", [*launch("bf16"), script("flux_2_train_network.py"), *version, "--dit", paths["dit"], "--vae", paths["vae"], "--text_encoder", te,
                          "--network_module", "networks.lora_flux_2", "--mixed_precision", "bf16", "--timestep_sampling", "flux2_shift", "--weighting_scheme", "none",
                          "--fp8_base", "--fp8_scaled", "--blocks_to_swap", str(blocks), *common, "--output_name", a.name], os.path.join(a.out, a.name + ".safetensors")),
        ]
    wan22 = a.family == "wan22-i2v-14b"
    blocks = swap_blocks(free, 40000, 350, 39)
    shared = ["--network_module", "networks.lora_wan", "--mixed_precision", "fp16", "--fp8_base", "--timestep_sampling", "shift", "--discrete_flow_shift", "3.0",
              "--preserve_distribution_shape", "--blocks_to_swap", str(blocks), "--vae", paths["vae"], "--t5", paths["t5"]]
    task = "i2v-A14B" if wan22 else "i2v-14B"
    train = lambda label, dit, name, extra: (label, [*launch("fp16"), script("wan_train_network.py"), "--task", task, "--dit", dit, *shared, *extra, *common,  # noqa: E731
                                                     "--output_name", name], os.path.join(a.out, name + ".safetensors"))
    clip = [] if wan22 else ["--clip", paths["clip"]]
    steps = [("reading the clips", [python, script("wan_cache_latents.py"), "--dataset_config", toml, "--vae", paths["vae"], "--i2v", *clip], None),
             ("reading the captions", [python, script("wan_cache_text_encoder_outputs.py"), "--dataset_config", toml, "--t5", paths["t5"], "--batch_size", "16"], None)]
    if wan22:  # two experts, one for the noisy early steps and one for the late ones: each gets its own LoRA
        steps.append(train("training the low-noise expert", paths["low"], a.name + "_low_noise", ["--min_timestep", "0", "--max_timestep", "900"]))
        steps.append(train("training the high-noise expert", paths["high"], a.name + "_high_noise", ["--min_timestep", "900", "--max_timestep", "1000"]))
    else:
        steps.append(train("training", paths["dit"], a.name, []))
    return steps


def ltx_config(base, a, paths, dataset, cache):
    """The trainer's own example settings with our files, sizes and switches put in."""
    s = base["training_strategy"]
    s["model"].update(model_path=paths["dit"], text_encoder_path=paths["te"], video_vae_path=paths["vae"], audio_vae_path=None, load_text_encoder_in_8bit=True)
    s["lora"].update(rank=a.rank, alpha=a.rank)
    s["data"].update(preprocessed_data_root=cache, dataset_file=dataset, resolution_buckets=[LTX_BUCKET])
    s["video"]["is_generated"] = True
    s["audio"]["is_generated"] = False  # clips in a corpus need not have sound
    s["optimizer"]["learning_rate"] = a.lr
    base["optimization"]["steps"] = a.steps
    base["validation"] = {**base.get("validation", {}), "interval": None, "skip_initial_validation": True}
    base["checkpoints"].update(interval=max(100, a.steps // 4), keep_last_n=1)
    base["wandb"]["enabled"] = False
    base["output_dir"] = os.path.join(a.work, "ltx-output")
    return base


def fetch_source(repo, commit, work):
    os.makedirs(work, exist_ok=True)
    """The trainer's code at one commit, as an archive (the machine need not have git)."""
    folder = os.path.join(work, "%s-%s" % (repo.split("/")[1], commit))
    if os.path.isdir(folder):
        return folder
    say("fetching the trainer")
    archive = folder + ".tar.gz"
    urllib.request.urlretrieve("https://github.com/%s/archive/%s.tar.gz" % (repo, commit), archive)
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
    os.remove(archive)
    return folder


def model_paths(family, models):
    return {k: os.path.join(models, repo.replace("/", "--"), *name.split("/")) for k, (repo, name) in FILES[family].items()}


def download(family, models, token):
    from huggingface_hub import hf_hub_download

    for key, (repo, name) in FILES[family].items():
        target = os.path.join(models, repo.replace("/", "--"))
        if os.path.exists(os.path.join(target, *name.split("/"))):
            continue
        say("downloading %s" % name.split("/")[-1])
        try:
            hf_hub_download(repo, name, local_dir=target, token=token or None)
        except Exception as e:  # the library's own error types differ between versions
            if repo in (FLUX, LTXR):
                raise Fail("%s asks for a Hugging Face sign-in: accept its terms on huggingface.co and start a new run with a token of that account (%s)" % (repo, type(e).__name__)) from None
            raise


def prepare(a, files, folder, fps_change):
    """Copies the files and their captions into the work folder; clips for Wan are re-encoded to 16 frames a second."""
    os.makedirs(folder, exist_ok=True)
    out = []
    for i, source in enumerate(files, 1):
        ext = ".mkv" if fps_change else os.path.splitext(source)[1].lower()
        target = os.path.join(folder, "%04d%s" % (i, ext))
        if not os.path.exists(target):
            if fps_change:
                import imageio_ffmpeg

                subprocess.run([shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", source, "-vf", "fps=16", "-an",
                                "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv420p", target + ".part.mkv"], check=True)
                os.replace(target + ".part.mkv", target)
            else:
                shutil.copyfile(source, target)
        caption = caption_of(source, a.trigger or a.name)
        with open(os.path.splitext(target)[0] + ".txt", "w", encoding="utf-8") as f:
            f.write(caption)
        out.append((target, caption))
    return out


LOSS = re.compile(r"(?:avr_loss|loss)[=:] ?([0-9.]+(?:e-?\d+)?)", re.I)


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def progress(line, label, seen):
    """A trainer's own progress bar, as the step and loss the dashboard draws; None for any other line."""
    m = re.match(r"\s*steps:.*?\b(\d+)/(\d+) \[", line) or re.match(r"\s*Training\s+(\d+)/(\d+)\b", line)  # musubi's bar, LTX's bar
    if not m:
        return None
    step, of = int(m.group(1)), int(m.group(2))
    if step == seen.get(label):
        return None
    seen[label] = step
    loss = LOSS.search(line)
    before = seen.get("before", 0)  # Wan 2.2 trains two experts one after the other: one line on the chart, not two
    return {"stage": label, "step": before + step, "of": before + of, **({"loss": float(loss.group(1))} if loss else {})}


def run(label, argv, cwd, env=None, before=0):
    """Runs one program, passing its lines on. Returns how many training steps it reported."""
    say(label)
    seen, rest = {"before": before}, b""
    with subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        while True:
            chunk = p.stdout.read1(65536)
            parts = re.split(rb"[\r\n]+", rest + chunk)
            rest = parts.pop() if chunk else b""
            for part in parts:
                line = ANSI.sub("", part.decode("utf-8", "replace")).rstrip()
                if not line:
                    continue
                point = progress(line, label, seen)
                if point:
                    print(json.dumps(point), flush=True)
                elif "%|" not in line or "100%|" in line:  # other progress bars only when they finish
                    print(line, flush=True)
            if not chunk:
                break
    code = p.returncode
    if code:
        raise Fail("%s ended with code %d: the lines above say why" % (label, code))
    return seen.get(label, 0)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=list(FILES))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", help="where the model and trainer are downloaded to and kept (default: inside --work)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--trigger", help="the word for files that have no caption (default: the name)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--rank", type=int)
    ap.add_argument("--token-file", help="a file holding a Hugging Face token; deleted once the downloads are done")
    ap.add_argument("--weights", help="the model already on this computer, laid out as on Hugging Face: nothing is downloaded")
    ap.add_argument("--musubi", help="a musubi-tuner already installed, with its venv: nothing is installed")
    ap.add_argument("--plan", action="store_true")
    return ap


def main(a):
    a.data, a.out, a.work = (os.path.abspath(p) for p in (a.data, a.out, a.work))
    a.models = os.path.abspath(a.models or os.path.join(a.work, "models"))
    steps, lr, rank = DEFAULTS[a.family]
    a.steps, a.lr, a.rank = a.steps or steps, a.lr or lr, a.rank or rank
    files = items(a.data, KIND[a.family])
    paths = model_paths(a.family, a.models)
    if a.weights:
        paths = {k: os.path.join(os.path.abspath(a.weights), *name.split("/")) for k, (_, name) in FILES[a.family].items()}
        missing = [p for p in paths.values() if not os.path.exists(p)]
        if missing and not a.plan:
            raise Fail("the model folder is not complete: %s is not there" % missing[0])
    prepared, cache = os.path.join(a.work, "files"), os.path.join(a.work, "cache")
    free = card_free_mib()
    ltx = a.family == "ltx25"
    toml = os.path.join(a.work, "dataset.toml")
    if a.plan:
        if ltx:
            return {"files": len(files), "needs": [list(v) for v in FILES[a.family].values()], "trainer": "%s@%s" % LTX,
                    "commands": [["uv", "run", "python", "scripts/preprocess.py", "config.yaml"], ["uv", "run", "python", "scripts/train.py", "config.yaml"]]}
        return {"files": len(files), "needs": [list(v) for v in FILES[a.family].values()], "trainer": "%s@%s" % MUSUBI,
                "dataset": musubi_dataset(a.family, prepared, cache), "commands": [c for _, c, _ in musubi_commands(a, paths, toml, len(files), free, "python")]}

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    token = ""
    if a.musubi and ltx:
        raise Fail("LTX-2.5 has its own trainer, not musubi-tuner")
    if a.token_file and os.path.exists(a.token_file):
        with open(a.token_file, encoding="utf-8") as f:
            token = f.read().strip()
    try:
        if not a.weights:
            download(a.family, a.models, token)
    finally:
        if a.token_file and os.path.exists(a.token_file):
            os.remove(a.token_file)  # not kept on a rented machine
    source = os.path.abspath(a.musubi) if a.musubi else fetch_source(*(LTX if ltx else MUSUBI), a.models)
    ready = prepare(a, files, prepared, a.family.startswith("wan"))

    if ltx:
        import yaml

        run("installing the trainer", [sys.executable, "-m", "pip", "install", "-q", "uv"], a.work)
        run("installing the trainer", [sys.executable, "-m", "uv", "sync"], source)
        trainer = os.path.join(source, "packages", "ltx-trainer")
        dataset = os.path.join(a.work, "dataset.json")
        with open(dataset, "w", encoding="utf-8") as f:
            json.dump([{"video": p, "caption": c} for p, c in ready], f)
        with open(os.path.join(trainer, "configs", "t2v_lora_low_vram.yaml" if (free or 0) < 70000 else "t2v_lora.yaml"), encoding="utf-8") as f:
            config = ltx_config(yaml.safe_load(f), a, paths, dataset, cache)
        cfg = os.path.join(a.work, "config.yaml")
        with open(cfg, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        uv = [sys.executable, "-m", "uv", "run", "python"]
        run("reading the clips and captions", [*uv, "scripts/preprocess.py", cfg], trainer)
        live = dict(os.environ, TTY_COMPATIBLE="1", TTY_INTERACTIVE="1", COLUMNS="200")  # or its progress bar is silent in a pipe
        run("training", [*uv, "scripts/train.py", cfg], trainer, live)
        made = sorted((os.path.getmtime(os.path.join(d, n)), os.path.join(d, n)) for d, _, names in os.walk(config["output_dir"]) for n in names if n.endswith(".safetensors"))
        if not made:
            raise Fail("the trainer finished without writing a LoRA")
        shutil.copyfile(made[-1][1], os.path.join(a.out, a.name + ".safetensors"))
    else:
        python = sys.executable
        if a.musubi:
            python = os.path.join(source, "venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join(source, "venv", "bin", "python")
        else:
            marker = os.path.join(source, ".installed")
            if not os.path.exists(marker):
                run("installing the trainer", [sys.executable, "-m", "pip", "install", "-q", "-e", "."], source)
                open(marker, "w").close()
        with open(toml, "w", encoding="utf-8") as f:
            f.write(musubi_dataset(a.family, prepared, cache))
        env = dict(os.environ, PYTHONPATH=os.path.join(source, "src"))
        trained = 0
        for label, argv, done in musubi_commands(a, paths, toml, len(files), card_free_mib(), python):
            if done and os.path.exists(done):
                continue  # an expert trained before the run was interrupted
            steps_run = run(label, argv, source, env, trained)
            trained += steps_run if done else 0

    loras = sorted(n for n in os.listdir(a.out) if n.endswith(".safetensors") and not re.search(r"-\d{6}\.safetensors$", n))  # not the in-between saves
    if not loras:
        raise Fail("no LoRA was written")
    return {"files": loras, "items": len(files), "steps": a.steps}


if __name__ == "__main__":
    args = parser().parse_args()
    try:
        out = main(args)
    except Fail as e:
        print(json.dumps({"program": "media", "ok": False, "error": str(e)}), flush=True)
        sys.exit(1)
    print(json.dumps({"program": "media", "ok": True, **out}), flush=True)
