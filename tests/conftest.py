import copy
import random

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from evotaste.config import Lora, Trainer, parse_profile
from evotaste.trainer import Policy, Sequence

# The tiny model needs no more, and the machine is shared: with torch's default of one thread per core, several test
# processes stall one another.
torch.set_num_threads(4)
VOCAB = 97
# The model profile of the tiny model, as an entry of configs/models.yaml would give it (runs embed it in their config)
TINY_PROFILE = {"lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                 "down_proj"],
                "packed_rows": True, "adapter_prefix": "model.layers.", "loader": "standard", "thinking_switch": True,
                "server_args": [],
                "server": {"kv_cache": "20G", "gpu_memory_utilization": 0.65, "max_num_seqs": 512,
                           "max_num_batched_tokens": 8192, "max_loras": 8},
                "token_budget": 8192, "allocator": None, "check": {"token_mean_abs": 0.04, "seq_abs_per_token": 0.015}}
TINY = parse_profile(TINY_PROFILE, "tiny")
ROOTS = {"EVOTASTE_RUNS": "runs", "EVOTASTE_RESULTS": "results", "EVOTASTE_LOGS": "logs", "EVOTASTE_MODELS": "models"}


@pytest.fixture(scope="session", autouse=True)
def session_roots(tmp_path_factory):
    """Every root of evotaste.paths in a temporary directory, for fixtures shared by several tests."""
    root, mp = tmp_path_factory.mktemp("roots"), pytest.MonkeyPatch()
    for variable, name in ROOTS.items():
        mp.setenv(variable, str(root / name))
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def no_grace(monkeypatch):
    """A process that takes a member does not wait before it restores it: in a test no earlier process is writing."""
    from evotaste import member

    monkeypatch.setattr(member, "GRACE_S", 0)


@pytest.fixture(autouse=True)
def roots(tmp_path):
    """Every root of evotaste.paths under the test's own temporary directory: nothing a test makes lands in the
    repository's runs, results or logs. Its own patch, so that a test's monkeypatch.undo() leaves the roots alone."""
    with pytest.MonkeyPatch.context() as mp:
        for variable, name in ROOTS.items():
            mp.setenv(variable, str(tmp_path / name))
        yield


@pytest.fixture
def drawn_roles(tmp_path):
    """record(failed=()): the roles file's draw recorded in a copy that the registry reads for the rest of the test,
    every gated family passing but those in `failed`; returns the block the draw added."""
    from evotaste import open_tasks
    from evotaste.open_tasks import draw

    original = open_tasks.ROLES_FILE
    with pytest.MonkeyPatch.context() as mp:
        def record(failed=()):
            copy = tmp_path / "family-roles.yaml"
            copy.write_text(original.read_text())
            mp.setattr(open_tasks, "ROLES_FILE", copy)
            open_tasks.roles.cache_clear()
            data = open_tasks._roles_file()
            return draw.record("test", {n: n not in failed for n in {*data["draw"]["families"], *data["selection"]}})

        yield record
    open_tasks.roles.cache_clear()


def tiny_base(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=12, max_position_embeddings=512,
                      tie_word_embeddings=True, attn_implementation="sdpa")
    return Qwen3ForCausalLM(cfg).to(dtype)


@pytest.fixture(scope="session")
def base_model():
    return tiny_base()


def make_policy(base_model, **trainer):
    trainer = {"grad_checkpointing": False, "token_budget": TINY.token_budget, "shared_prefix": True, **trainer}
    return Policy(TINY, Lora(rank=4, alpha=8), Trainer(**trainer), device="cpu", base_model=copy.deepcopy(base_model))


def random_groups(n_prompts=3, k=3, seed=0):
    """n_prompts prompts with k completions each, of varied lengths and distinct tokens."""
    rng = random.Random(seed)
    seqs = []
    for _ in range(n_prompts):
        prompt = [rng.randrange(VOCAB) for _ in range(rng.randint(5, 12))]
        for _ in range(k):
            seqs.append(Sequence(prompt, [rng.randrange(VOCAB) for _ in range(rng.randint(1, 9))], rng.uniform(-1, 1)))
    return seqs
