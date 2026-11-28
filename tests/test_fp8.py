"""The FP8-storage loader of the trainer's frozen weights, on the CPU: the expansion is the checkpoint's block
arithmetic, an FP8Linear computes and back-propagates exactly as a bf16 Linear with the expanded weight, and a tiny
Qwen3.5-architecture checkpoint in the official FP8 layout loads into a model equal to its bf16 expansion, through
which gradients reach a LoRA adapter, while every incomplete or foreign checkpoint is refused."""

import copy
import json

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file

from evotaste import fp8

E4M3 = torch.float8_e4m3fn


@pytest.fixture(autouse=True)
def reference_recurrence(monkeypatch):
    """The tiny model runs on the CPU: transformers' own Gated DeltaNet recurrence in place of flash-linear-attention's
    Triton kernels, which it uses whenever the package is installed."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        monkeypatch.setattr(qwen, name, getattr(qwen, name).__wrapped__)


def quantise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-128 e4m3 weight and bf16 scales as the official checkpoints store them."""
    out, inn = w.shape
    nb_o, nb_i = -(-out // fp8.BLOCK), -(-inn // fp8.BLOCK)
    scale = torch.empty(nb_o, nb_i)
    for i in range(nb_o):
        for j in range(nb_i):
            block = w[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128].float()
            scale[i, j] = block.abs().max().clamp(min=1e-8) / 448
    scale = scale.to(torch.bfloat16)
    s = scale.float().repeat_interleave(128, 0)[:out].repeat_interleave(128, 1)[:, :inn]
    return (w.float() / s).clamp(-448, 448).to(E4M3), scale


def test_expansion_is_the_block_arithmetic():
    torch.manual_seed(0)
    w8, scale = quantise(torch.randn(200, 300))  # neither dimension a multiple of the block
    out = fp8.expand(w8, scale, torch.bfloat16)
    rows, cols = torch.arange(200)[:, None] // 128, torch.arange(300)[None, :] // 128
    reference = (w8.double() * scale.double()[rows, cols]).to(torch.bfloat16)
    assert out.dtype == torch.bfloat16 and torch.equal(out, reference)


def test_an_fp8_linear_is_a_bf16_linear_with_the_expanded_weight():
    torch.manual_seed(1)
    layer = fp8.FP8Linear(300, 200)
    w8, scale = quantise(torch.randn(200, 300))
    layer.weight.data.copy_(w8)
    layer.weight_scale_inv.copy_(scale)
    plain = torch.nn.Linear(300, 200, bias=False, dtype=torch.bfloat16)
    plain.weight.data.copy_(fp8.expand(w8, scale, torch.bfloat16))
    x = torch.randn(7, 300, dtype=torch.bfloat16)
    grad = torch.randn(7, 200, dtype=torch.bfloat16)
    ours, theirs = x.clone().requires_grad_(), x.clone().requires_grad_()
    y, z = layer(ours), plain(theirs)
    (y * grad).sum().backward()
    (z * grad).sum().backward()
    assert torch.equal(y, z) and torch.equal(ours.grad, theirs.grad)
    assert layer.weight.grad is None and not layer.weight.requires_grad
    with torch.autocast("cpu", dtype=torch.bfloat16):  # under autocast an fp32 input is computed in bf16
        assert layer(x.float()).dtype == torch.bfloat16


# A tiny model of the 27B's architecture: three Gated DeltaNet layers and one full-attention layer.
TEXT = {"hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 4, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 64, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "vocab_size": 101, "full_attention_interval": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"], "tie_word_embeddings": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                            "mrope_section": [2, 1, 1], "mrope_interleaved": True}}
UNQUANTISED = ("in_proj_a", "in_proj_b", "lm_head")  # bf16 in the official checkpoint
TARGETS = ["q_proj", "v_proj", "gate_proj", "down_proj", "in_proj_qkv", "in_proj_a", "out_proj"]


def bf16_reference(path):
    """The tiny model in bf16 with seeded weights; its quantised layers replaced by their expansion, and the checkpoint
    of it in the official layout (text tensors under model.language_model., a vision and an MTP tensor besides)
    written to `path`."""
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    config = Qwen3_5Config(text_config=TEXT, tie_word_embeddings=False,
                           vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
                                          "out_hidden_size": 128})
    torch.manual_seed(2)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    stored = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and not name.endswith(UNQUANTISED):
            w8, scale = quantise(module.weight.data)
            module.weight.data.copy_(fp8.expand(w8, scale, torch.bfloat16))
            stored[f"{name}.weight"], stored[f"{name}.weight_scale_inv"] = w8, scale
    for name, tensor in model.state_dict().items():
        stored.setdefault(name, tensor)
    stored = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v.contiguous()
              for k, v in stored.items()}
    config.quantization_config = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                  "weight_block_size": [128, 128]}
    return model, config, stored


def write_checkpoint(path, config, stored):
    path.mkdir(exist_ok=True)
    config.save_pretrained(path)
    files = {"layers-0.safetensors": {k: v for k, v in stored.items() if ".layers." in k},
             "outside.safetensors": {**{k: v for k, v in stored.items() if ".layers." not in k},
                                     "model.visual.patch_embed.proj.weight": torch.zeros(4, 4)},
             "mtp.safetensors": {"mtp.fc.weight": torch.zeros(4, 4),  # with quantised weights, as the real one
                                 "mtp.layers.0.mlp.up_proj.weight": torch.zeros(4, 4).to(E4M3),
                                 "mtp.layers.0.mlp.up_proj.weight_scale_inv": torch.ones(1, 1, dtype=torch.bfloat16)}}
    for file, tensors in files.items():
        save_file(tensors, path / file)
    weight_map = {k: file for file, tensors in files.items() for k in tensors}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("fp8")
    reference, config, stored = bf16_reference(path)
    write_checkpoint(path, config, stored)
    return path, reference, config, stored


def test_the_checkpoint_loads_as_its_bf16_expansion(checkpoint):
    path, reference, _, _ = checkpoint
    model = fp8.load_causal_lm(path, "cpu")
    assert sum(isinstance(m, fp8.FP8Linear) for m in model.modules()) == 4 * 3 + 3 * 3 + 4  # MLPs, DeltaNet, attention
    ids = torch.randint(0, 101, (2, 9))
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, reference(input_ids=ids).logits)
    assert torch.equal(model.model.rotary_emb.inv_freq, reference.model.rotary_emb.inv_freq)  # rebuilt, not loaded


def test_gradients_reach_the_adapter_through_the_fp8_layers(checkpoint):
    path, reference, _, _ = checkpoint
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS, lora_dropout=0.0, bias="none")
    ours, theirs = (get_peft_model(m, lora) for m in (fp8.load_causal_lm(path, "cpu"), copy.deepcopy(reference)))
    torch.manual_seed(3)
    for (name, p), (_, q) in zip(ours.named_parameters(), theirs.named_parameters()):
        if p.requires_grad:  # the same nonzero adapter in both
            p.data.normal_(0, 0.05)
            q.data.copy_(p.data)
    ids = torch.randint(0, 101, (2, 9))
    for m in (ours, theirs):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            m(input_ids=ids).logits.float().logsumexp(-1).sum().backward()
    grads = [(n, p.grad, q.grad) for (n, p), (_, q) in zip(ours.named_parameters(), theirs.named_parameters())
             if p.requires_grad]
    assert {n.split(".")[-3] for n, _, _ in grads} >= {"lora_A", "lora_B"} and len(grads) == 2 * (4 * 2 + 3 * 3 + 2)
    for name, a, b in grads:
        assert a is not None and a.abs().sum() > 0 and torch.equal(a, b), name


def test_incomplete_or_foreign_checkpoints_are_refused(checkpoint, tmp_path):
    _, _, config, stored = checkpoint
    config = copy.deepcopy(config)
    missing = {k: v for k, v in stored.items() if k != "model.language_model.layers.2.mlp.up_proj.weight_scale_inv"}
    write_checkpoint(tmp_path / "missing", config, missing)
    with pytest.raises(RuntimeError, match="up_proj.weight: stored torch.float8_e4m3fn"):  # FP8 without its scales
        fp8.load_causal_lm(tmp_path / "missing", "cpu")
    norm = {k: v for k, v in stored.items() if k != "model.language_model.layers.1.input_layernorm.weight"}
    write_checkpoint(tmp_path / "norm", config, norm)
    with pytest.raises(RuntimeError, match="1 tensors of the model are not in the checkpoint.*layers.1.input_layernorm"):
        fp8.load_causal_lm(tmp_path / "norm", "cpu")
    write_checkpoint(tmp_path / "extra", config, {**stored, "model.language_model.layers.0.extra.weight": torch.ones(2)})
    with pytest.raises(RuntimeError, match="has no place in the text model"):
        fp8.load_causal_lm(tmp_path / "extra", "cpu")
    config.quantization_config = {**config.quantization_config, "weight_block_size": [64, 64]}
    write_checkpoint(tmp_path / "blocks", config, stored)
    with pytest.raises(ValueError, match="block-128 e4m3"):
        fp8.load_causal_lm(tmp_path / "blocks", "cpu")
