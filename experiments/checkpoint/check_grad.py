"""CPU sanity check for the checkpoint prefix on small MOSS blocks and LoKr adapters."""
from pathlib import Path
from types import SimpleNamespace
import sys

app = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(app), str(app.parent)]

import torch
from library.moss_image_models import MossImageBlock
from library.attention import AttentionParams
from networks.lokr import LoKrModule
from moss_checkpoint import apply_skip


def run():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    layers = torch.nn.ModuleList([MossImageBlock(64, 128, 4) for _ in range(3)]).requires_grad_(False)
    adapters = torch.nn.ModuleList()
    for i, layer in enumerate(layers):
        for name, linear in layer.proj.named_children():
            adapter = LoKrModule(f"{i}_{name}", linear, factor=4, full_matrix=True)
            adapter.apply_to()
            torch.nn.init.normal_(adapter.lokr_w2, std=0.02)
            adapters.append(adapter)
    x = torch.randn(1, 37, 64, requires_grad=True)
    rope, mod = torch.randn(1, 37, 16), torch.randn(1, 6, 64)
    params = AttentionParams(attn_mode="torch")
    identity = SimpleNamespace(unwrap_model=lambda m: m)
    for n in (0, 1, 2, 3):
        for layer in layers:
            layer.enable_gradient_checkpointing()
        args = SimpleNamespace(checkpointing_skip_blocks=n, gradient_checkpointing=True)
        apply_skip(args, identity, SimpleNamespace(layers=layers))
        y = x
        for layer in layers:
            y = layer(y, rope, mod, params)
        grads = torch.autograd.grad(y.square().mean(), [x, *adapters.parameters()])
        actual = [y.detach(), *grads]
        assert all(t.isfinite().all() and torch.count_nonzero(t) for t in actual)
        if n == 0:
            reference = actual
        for lhs, rhs in zip(actual, reference, strict=True):
            torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)
        print(f"N={n}: output, input gradient and {len(grads)-1} adapter gradients matched exactly")


if __name__ == "__main__":
    run()
