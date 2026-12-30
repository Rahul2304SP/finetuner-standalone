"""Training a from-scratch model split across several cards, or several machines, with PyTorch's FSDP2.

Every card holds its share of the weights and of the optimiser's figures, and fetches one layer at a time in full to
work on it. No process ever holds the whole model, which is what lets the size be chosen freely: the model is built as
an empty outline, each card fills in its own share, saves are written in pieces (torch.distributed.checkpoint), and the
finished weights are written out a few gigabytes at a time in the usual Hugging Face layout.

One machine with several cards: train.py starts itself once per card (relaunch). Several machines: each runs the same
command under torchrun, which sets RANK and WORLD_SIZE.
"""
import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

SHARD_BYTES = 4_000_000_000  # one file of the finished weights
INIT_ROWS = 64  # the starting weights are drawn in blocks of this many rows, each from its own seed


def world():
    return int(os.environ.get("WORLD_SIZE", 1))


def rank():
    return int(os.environ.get("RANK", 0))


def relaunch(procs="auto"):
    """One process per card: start this same program once for each and leave with their exit code.
    Not through torchrun --standalone, whose meeting point does not work with PyTorch's Windows build."""
    if "WORLD_SIZE" in os.environ:
        return
    if procs == "auto":
        import torch

        n = torch.cuda.device_count() if torch.cuda.is_available() else 1
    else:
        n = int(procs)
    if n <= 1:
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = [sys.executable, *(["-I"] if sys.flags.isolated else []), os.path.abspath(sys.argv[0]), *sys.argv[1:]]
    children, code = [], 1
    try:
        for i in range(n):
            env = dict(os.environ, RANK=str(i), LOCAL_RANK=str(i), WORLD_SIZE=str(n), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
            if os.name == "nt":
                env["USE_LIBUV"] = "0"
            children.append(subprocess.Popen(command, env=env))
        while True:
            codes = [c.poll() for c in children]
            failed = [c for c in codes if c]
            if failed or all(c == 0 for c in codes):
                code = failed[0] if failed else 0
                break
            time.sleep(0.5)
    finally:  # one that failed leaves the others waiting for it: end the ones this program started
        for c in children:
            try:
                c.wait(timeout=30)
            except subprocess.TimeoutExpired:
                c.kill()
    sys.exit(code)


def start(device):
    """Join the other processes. Needed for split saves even when there is only one process."""
    import torch
    import torch.distributed as dist

    if os.name == "nt":
        os.environ.setdefault("USE_LIBUV", "0")
    how = {}
    if "MASTER_ADDR" not in os.environ:  # not under torchrun: a group of one, met through a file
        import tempfile

        store = os.path.join(tempfile.mkdtemp(), "store").replace("\\", "/")
        how = {"init_method": "file:///" + store.lstrip("/"), "rank": 0, "world_size": 1}
    if device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    backend = "nccl" if device == "cuda" and dist.is_nccl_available() else "gloo"
    # a save of a very large model can take a long while, and the other cards wait for it
    dist.init_process_group(backend, timeout=datetime.timedelta(hours=3), **how)


def stop():
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier():
    import torch.distributed as dist

    if dist.is_initialized():
        dist.barrier()


def from_first(value):
    """Every process gets what the first one decided."""
    import torch.distributed as dist

    box = [value]
    if dist.is_initialized():
        dist.broadcast_object_list(box, src=0)
    return box[0]


def average(value, device):
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return float(t[0]) / world()


def _rows(p):
    """Which rows (first dimension) of a split weight this process holds: (first, after last)."""
    import math

    n = p.shape[0]
    local = p.to_local().shape[0]
    per = math.ceil(n / world())
    first = min(rank() * per, n)
    if local != min(first + per, n) - first:
        raise RuntimeError("the weights are not split the way this program expects")
    return first, first + local


def _fill(local, first, name, seed, std):
    """Starting weights for rows first.. of one weight. The same whatever the number of cards."""
    import torch

    n = local.shape[0]
    for block in range(first // INIT_ROWS, (first + n + INIT_ROWS - 1) // INIT_ROWS):
        key = hashlib.sha256(("%d|%s|%d" % (seed, name, block)).encode()).digest()
        gen = torch.Generator().manual_seed(int.from_bytes(key[:7], "big"))
        rows = torch.empty((INIT_ROWS, *local.shape[1:])).normal_(0.0, std, generator=gen)
        lo, hi = max(first, block * INIT_ROWS), min(first + n, (block + 1) * INIT_ROWS)
        local[lo - first:hi - first].copy_(rows[lo - block * INIT_ROWS:hi - block * INIT_ROWS])


def build(config, device, half, seed):
    """An empty outline of the model, split across the processes, then each process fills in its own share."""
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    if half:
        model.to(torch.bfloat16)
    policy = MixedPrecisionPolicy()
    if device == "cuda" and not half:
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mp_policy=policy)
    fully_shard(model, mp_policy=policy)
    model.to_empty(device=device)
    # the position table is worked out, not learned: an empty outline leaves it as noise
    model.model.rotary_emb = model.model.rotary_emb.__class__(config).to(device)
    std = config.initializer_range * min(1.0, (2048 / config.hidden_size) ** 0.5)
    with torch.no_grad():
        for name, p in model.named_parameters():
            local = p.to_local()
            if len(p.shape) < 2:
                local.fill_(1.0)  # the only one-dimensional weights are the normalising scales
                continue
            if local.numel():
                first, _ = _rows(p)
                spare = torch.empty(local.shape)
                _fill(spare, first, name, seed, std)
                local.copy_(spare)
    return model


def checkpoint_dir(path):
    return os.path.join(path, "dcp")


def save(model, opt, path):
    """Each process writes its own share."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_optimizer_state_dict

    dcp.save({"model": get_model_state_dict(model), "optim": get_optimizer_state_dict(model, opt)},
             checkpoint_id=checkpoint_dir(path))


def load(model, opt, path):
    """Read a split save back; the number of cards may differ from the one that wrote it."""
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (get_model_state_dict, get_optimizer_state_dict,
                                                         set_model_state_dict, set_optimizer_state_dict)

    for p in model.parameters():  # the optimiser's figures must exist before they can be read into
        p.grad = torch.zeros_like(p)
    opt.step()
    opt.zero_grad(set_to_none=True)
    state = {"model": get_model_state_dict(model), "optim": get_optimizer_state_dict(model, opt)}
    dcp.load(state, checkpoint_id=checkpoint_dir(path))
    set_model_state_dict(model, state["model"])
    set_optimizer_state_dict(model, opt, state["optim"])


def export(model, config, out, half):
    """The weights in the usual Hugging Face layout, a few gigabytes per file. Every process must call this."""
    import torch
    from safetensors.torch import save_file

    dtype = torch.bfloat16 if half else torch.float32
    tied = bool(config.tie_word_embeddings)
    state = model.state_dict()
    names = [n for n in state if not (tied and n == "lm_head.weight")]
    held, size, files, index, total = {}, 0, [], {}, 0

    def write():
        nonlocal held, size
        if held:
            name = "part-%05d.safetensors" % (len(files) + 1)
            save_file(held, os.path.join(out, name), metadata={"format": "pt"})
            files.append(name)
            index.update({k: name for k in held})
            held, size = {}, 0

    for name in names:
        t = state[name]
        full = t.full_tensor() if hasattr(t, "full_tensor") else t  # gathered from every process
        if rank() == 0:
            tensor = full.detach().to("cpu", dtype).contiguous()
            held[name] = tensor
            size += tensor.numel() * tensor.element_size()
            total += tensor.numel() * tensor.element_size()
            if size >= SHARD_BYTES:
                write()
        del full
    if rank() == 0:
        write()
        if len(files) == 1:
            os.replace(os.path.join(out, files[0]), os.path.join(out, "model.safetensors"))
        else:
            with open(os.path.join(out, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"metadata": {"total_size": total}, "weight_map": index}, f)
        config.torch_dtype = "bfloat16" if half else "float32"
        config.save_pretrained(out)
    barrier()


def read_weights(model, folder):
    """Fill a split model from finished weights, each process reading only its own rows."""
    import torch
    from safetensors import safe_open

    index = os.path.join(folder, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, "r", encoding="utf-8") as f:
            where = json.load(f)["weight_map"]
    else:
        with safe_open(os.path.join(folder, "model.safetensors"), framework="pt") as f:
            where = {k: "model.safetensors" for k in f.keys()}
    opened = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in where:
                raise RuntimeError("the saved weights have no %s" % name)
            if where[name] not in opened:
                opened[where[name]] = safe_open(os.path.join(folder, where[name]), framework="pt")
            piece = opened[where[name]].get_slice(name)
            local = p.to_local()
            if local.numel():
                first, after = _rows(p)
                local.copy_(piece[first:after])
