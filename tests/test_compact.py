"""The compact (4-bit) expert mode of the big-model trainer, on a tiny random model, on the processor.

Run:  <python with torch, transformers, peft, bitsandbytes>  tests/test_compact.py
It proves the wiring, not the speed: the speed needs a run on a graphics card.
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "trainers", "qwen4"))
import torch  # noqa: E402
import moe_common  # noqa: E402
import train_moe  # noqa: E402


def run(folder, compact, resident, batch):
    model, info = moe_common.build_rotating_model(folder, "cpu", torch.float32, resident=resident, compact=compact)
    _pm, loss, grads = train_moe._lora_run(model, batch)
    return info, loss, grads


def main():
    batch = {"input_ids": torch.tensor([[5, 9, 3, 77, 100, 8, 2, 14]]), "attention_mask": torch.ones(1, 8, dtype=torch.long)}
    batch["labels"] = batch["input_ids"].clone()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        base = os.path.join(d, "base")
        moe_common.make_tiny_base(base, layout="published", seed=1)
        _i, loss_full, g_full = run(base, False, 4, batch)
        seen = []
        for resident in (0, 2, 4):
            info, loss, grads = run(base, True, resident, batch)
            assert info["experts_form"] == "compact" and info["resident"] == resident, info
            assert info["held_layer_gb"] < info["per_layer_gb"] / 2 or info["per_layer_gb"] < 0.001, info
            assert set(grads) == set(g_full) and all(torch.isfinite(g).all() for g in grads.values()), "gradients reach the adapter"
            seen.append((loss, grads, info))
        print("PASS  compact experts load, train and give gradients with 0, 2 or 4 layers held on the card")
        for loss, grads, _info in seen[1:]:
            assert abs(loss - seen[0][0]) < 1e-6 and all(torch.allclose(grads[n], seen[0][1][n], atol=1e-7) for n in grads)
        print("PASS  held on the card or copied from host memory, the result is the same")
        cos = torch.nn.functional.cosine_similarity
        worst = min(float(cos(seen[0][1][n].flatten(), g_full[n].flatten(), dim=0)) for n in g_full if g_full[n].abs().max() > 1e-6)
        assert abs(seen[0][0] - loss_full) < 0.05 * abs(loss_full) and worst > 0.9, (seen[0][0], loss_full, worst)
        print(f"PASS  close to full precision (loss {seen[0][0]:.4f} against {loss_full:.4f}, gradients point the same way: {worst:.3f} at worst)")
        assert seen[0][2]["stats"]["xfers"] > 0 and seen[2][2]["stats"]["xfers"] == 0
        print("PASS  only the layers that are not held are copied")
    print("4 passed")


if __name__ == "__main__":
    main()
