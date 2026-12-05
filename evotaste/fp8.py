"""The trainer's frozen base model from an FP8 checkpoint, kept in 8-bit storage (model profile loader `fp8`).

The official FP8 checkpoints of the Qwen3.5 family store most Linear weights in float8 e4m3 with one bf16 scale per
128 x 128 block (`<name>.weight_scale_inv`; the weight is the e4m3 value times its block's scale). Each such layer
becomes an `FP8Linear`, which keeps the e4m3 weight and the scales on the device and expands them to the activation
dtype at every use: in the forward pass, and again in the backward pass, whose input gradient goes through the
expanded weight. The weights are frozen, so no weight gradient is formed and nothing of the expansion is stored. Every
other text tensor (embeddings, head, norms, the small DeltaNet projections) is loaded as stored. The vision tower and
the multi-token-prediction layer are not loaded. PEFT wraps an `FP8Linear` like any Linear.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

BLOCK = 128
SCALE = ".weight_scale_inv"
SKIPPED = ("mtp.", "model.visual.")  # checkpoint parts the text model does not use


def expand(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The e4m3 `weight` [out, in] times the scale of its 128 x 128 block (`scale`: [ceil(out/128), ceil(in/128)]),
    in `dtype`. Both factors are exact in bf16 and so is their product's float32 value, so in bf16 this is the
    checkpoint's weight rounded once."""
    out, inn = weight.shape
    s = scale.to(dtype).repeat_interleave(BLOCK, 0)[:out].repeat_interleave(BLOCK, 1)[:, :inn]
    return weight.to(dtype) * s


class _Expanded(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale):
        ctx.save_for_backward(weight, scale)
        return F.linear(x, expand(weight, scale, x.dtype))

    @staticmethod
    def backward(ctx, grad):
        weight, scale = ctx.saved_tensors
        return (grad @ expand(weight, scale, grad.dtype) if ctx.needs_input_grad[0] else None), None, None


class FP8Linear(torch.nn.Linear):
    """A frozen Linear without bias over a block-scaled e4m3 weight, computed in the autocast dtype if autocast is on
    (as the engine's bf16 passes), else in the input's dtype."""

    def __init__(self, in_features: int, out_features: int, device=None):
        torch.nn.Module.__init__(self)
        self.in_features, self.out_features = in_features, out_features
        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn,
                                                     device=device), requires_grad=False)
        self.register_buffer("weight_scale_inv", torch.empty(-(-out_features // BLOCK), -(-in_features // BLOCK),
                                                             dtype=torch.bfloat16, device=device))
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kind = x.device.type
        dtype = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else x.dtype
        with torch.autocast(kind, enabled=False):
            return _Expanded.apply(x.to(dtype), self.weight, self.weight_scale_inv)


def load_causal_lm(path: str | Path, device: str | torch.device):
    """The text model of the FP8 checkpoint directory `path` as transformers' causal LM, its quantised Linear layers
    as FP8Linear, every tensor on `device`. Refuses a checkpoint that is not block-128 e4m3, a checkpoint tensor that
    has no place in the model (other than the vision tower and the MTP layer), a shape or dtype mismatch, and any
    parameter or buffer of the model left unset."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    path = Path(path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    q = getattr(config, "quantization_config", None) or {}
    if (q.get("quant_method"), q.get("fmt"), list(q.get("weight_block_size") or [])) != ("fp8", "e4m3", [BLOCK, BLOCK]):
        raise ValueError(f"{path}: expected block-{BLOCK} e4m3 FP8 weights, the config says {q}")
    del config.quantization_config  # the model is built in bf16 and its quantised layers replaced below
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    # A multimodal checkpoint keeps the text model's tensors under model.language_model.
    outer = "model.language_model." if any(k.startswith("model.language_model.") for k in weight_map) else "model."

    def stored(name: str) -> str:  # the checkpoint's name of a model tensor
        return outer + name[len("model."):] if name.startswith("model.") else name

    quantised = {k[:-len(SCALE)] for k in weight_map if k.endswith(SCALE) and not k.startswith(SKIPPED)}
    with init_empty_weights():  # parameters on the meta device; buffers (rotary frequencies) computed on the CPU
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, torch.nn.Linear) and stored(full) in quantised:
                if child.bias is not None:
                    raise ValueError(f"{full}: a quantised Linear with a bias")
                setattr(module, child_name, FP8Linear(child.in_features, child.out_features, device="meta"))
                replaced += 1
    if replaced != len(quantised):
        raise RuntimeError(f"{path}: {len(quantised)} quantised weights in the checkpoint, {replaced} Linear layers "
                           "of the model found for them")
    computed = {n: b.clone() for n, b in model.named_buffers() if not b.is_meta}  # not in the checkpoint
    model.to_empty(device=device)
    for name, value in computed.items():
        model.get_buffer(name).copy_(value)
    targets = {stored(n): t for n, t in model.state_dict(keep_vars=True).items()}
    loaded = set()
    for file in sorted(set(weight_map.values())):
        with safe_open(path / file, "pt", device=str(device)) as f:
            for key in f.keys():
                if key.startswith(SKIPPED):
                    continue
                if key not in targets:
                    raise RuntimeError(f"{path}/{file}: tensor {key} has no place in the text model")
                value, target = f.get_tensor(key), targets[key]
                if value.shape != target.shape or value.dtype != target.dtype:
                    raise RuntimeError(f"{key}: stored {value.dtype}{tuple(value.shape)}, the model has "
                                       f"{target.dtype}{tuple(target.shape)}")
                with torch.no_grad():
                    target.copy_(value)
                loaded.add(key)
    missing = sorted(set(targets) - loaded)
    if missing:
        raise RuntimeError(f"{path}: {len(missing)} tensors of the model are not in the checkpoint, e.g. {missing[:5]}")
    return model
