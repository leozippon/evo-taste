"""Run configuration schema (configs/run/*.yaml) and model profiles (configs/models.yaml). Unknown keys and invalid
values are errors, never ignored.

`worker prepare` freezes the file into runs/<name>/config.yaml, with the profile of its model written into it; every
later command reads only that copy, so a later change of configs/models.yaml cannot alter a prepared run.
"""

from __future__ import annotations

import dataclasses
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

LOADERS = ("standard", "fp8")
ROLES = ("member", "baseline")
OVERRIDABLE = ("lr", "rollouts")  # the keys of `training` a member may have of its own
MODELS_FILE = Path("configs/models.yaml")  # relative to the repository root, where every command runs
_ID = re.compile(r"^[A-Za-z0-9_-]+$")  # '@' separates a member from a step or an adapter version


@dataclass(frozen=True)
class Server:
    """vLLM settings that change only memory and speed. In a run config every key is optional and replaces the
    model profile's value; launch-time options replace both for one process."""
    kv_cache: str | None = None  # --kv-cache-memory-bytes
    # With a fixed KV budget vLLM uses this only for a startup check (free memory >= fraction x card); its default
    # 0.92 fails as soon as the trainer or anyone else holds memory.
    gpu_memory_utilization: float | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    max_loras: int | None = None  # adapters that can share one batch; raise it with more members per worker


@dataclass(frozen=True)
class Check:
    """Limits of the policy-consistency check (member.Member.consistency_check) on the per-token mean |trainer -
    sampler| log-probability and the summed |difference| per sequence over all tokens: each an absolute part, the
    noise between the two implementations with a margin, plus a part per nat of the member's |deviation| from the
    base model on the same rollouts: a wrong adapter gaps by the distance between what was served and what was
    meant, which is of the order of the deviation, so the limit can grow with it and lose nothing."""
    token_mean_abs: float
    seq_abs_per_token: float
    token_mean_abs_per_deviation: float = 0.0
    seq_abs_per_token_per_deviation: float = 0.0


@dataclass(frozen=True)
class Profile:
    """Everything that depends on the base model, one entry of configs/models.yaml selected by the run's `model`.
    A run config may replace the server settings and the token budget, nothing else of it."""
    path: str  # the directory of the weights and the tokenizer; also the server's name of the base model
    lora_targets: tuple[str, ...]  # module names the adapter wraps
    packed_rows: bool  # whether completions can share a row behind one prompt (needs a 4D attention mask)
    adapter_prefix: str  # the server's name of the decoder layers in adapter keys (PEFT's is "model.layers.")
    loader: str  # the trainer's frozen weights: standard (bf16) | fp8 (8-bit storage, expanded per layer)
    thinking_switch: bool  # the chat template honours enable_thinking=False (else it has no thinking at all)
    cards: int  # 1: sampler and trainer share a card; 2: the server on the first visible card, the trainer on the second
    server_args: tuple[str, ...]  # `vllm serve` flags beyond the engine's own
    server: Server  # every key given
    token_budget: int  # the trainer's default token budget
    allocator: str | None  # the trainer's CUDA allocator settings (PYTORCH_CUDA_ALLOC_CONF syntax), or none
    check: Check


@dataclass(frozen=True)
class Lora:
    rank: int = 32
    alpha: int = 64


@dataclass(frozen=True)
class Trainer:
    # padded tokens per micro-batch (rows x longest row), and the length of a packed row; null: the profile's
    token_budget: int | None = None
    # pack a problem's attempts behind one copy of its prompt, up to token_budget; null: if the model can
    shared_prefix: bool | None = None
    grad_checkpointing: bool = True
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    # policy-consistency check before every update: re-score at least check_tokens completion tokens and at least
    # check_rollouts rollouts of the step's batch with the trainer (all of them if the batch is smaller)
    check_rollouts: int = 8
    check_tokens: int = 3000


@dataclass(frozen=True)
class Episode:
    """What an episode is (evotaste.episode): `turns` answers of up to `max_tokens` tokens each, in a server context of
    `context` tokens, under the system sentence `system`."""
    turns: int
    max_tokens: int
    context: int
    system: str


@dataclass(frozen=True)
class Length:
    """return = reward - slope * clip((tokens - free) / (max_tokens - free), 0, 1)"""
    free: int = 2048
    slope: float = 0.25


@dataclass(frozen=True)
class Training:
    """A member's course: `steps` updates, each on `rollouts` attempts at each of the step's `problems` problems of
    the training stream. Every member takes the same steps of the same problems."""
    steps: int
    problems: int
    lr: float
    rollouts: int = 4
    max_tokens: int = 4096
    length: Length = field(default_factory=Length)


@dataclass(frozen=True)
class Probes:
    every: int  # probe, and keep the adapter, every `every` steps and after the last step
    max_tokens: int = 4096  # also the limit of evaluation answers
    # fixed settings of each family that a probe uses (default: all of them; evaluation always uses all): a seeded
    # choice made when the run is prepared, the same for the base model, every member and every probe step
    settings: int | None = None


@dataclass(frozen=True)
class MemberSpec:
    id: str
    seed: int  # LoRA initialisation and every sampling seed
    # member: of the population, ranked by the harvest; baseline: trained, probed and evaluated like a member and
    # never ranked
    role: str = "member"
    overrides: dict = field(default_factory=dict)  # its own learning rate (lr) or attempts per problem (rollouts)


@dataclass(frozen=True)
class RunConfig:
    name: str  # run directory runs/<name>/ and log directory logs/<name>/
    model: str  # the name of its profile in configs/models.yaml
    seed: int  # the training stream
    fixed_seed: int  # the fixed problems of probes and evaluation: runs with one fixed seed share them
    training: Training
    probes: Probes
    members: tuple[MemberSpec, ...]
    # The model's profile. A run config as written has none (`load` takes it from configs/models.yaml); the frozen
    # copy of a prepared run carries the one it was prepared with.
    profile: Profile
    server: Server = field(default_factory=Server)
    lora: Lora = field(default_factory=Lora)
    trainer: Trainer = field(default_factory=Trainer)

    def member(self, member_id: str) -> MemberSpec:
        for m in self.members:
            if m.id == member_id:
                return m
        raise KeyError(f"member {member_id!r} not in run {self.name}")

    def training_of(self, spec: MemberSpec) -> Training:
        """The member's course: the run's `training` with the member's overrides."""
        unknown = sorted(set(spec.overrides) - set(OVERRIDABLE))
        if unknown:
            raise ValueError(f"member {spec.id}: overrides {unknown} are not among {list(OVERRIDABLE)}")
        return _build(Training, {**dataclasses.asdict(self.training), **spec.overrides}, f"member {spec.id}: overrides")


def _convert(tp, value, where: str):
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):  # X | None
        if value is None:
            return None
        tp = next(a for a in typing.get_args(tp) if a is not type(None))
        origin = typing.get_origin(tp)
    if origin is tuple:  # tuple[X, ...]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{where}: expected a list, got {value!r}")
        return tuple(_convert(typing.get_args(tp)[0], v, f"{where}[{i}]") for i, v in enumerate(value))
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, where)
    if tp is float and isinstance(value, (int, float, str)) and not isinstance(value, bool):
        try:
            return float(value)  # YAML reads 1e-5 as a string
        except ValueError:
            raise ValueError(f"{where}: expected a number, got {value!r}") from None
    if not isinstance(value, tp) or (tp is int and isinstance(value, bool)):
        raise ValueError(f"{where}: expected {tp.__name__}, got {value!r}")
    return value


def _build(cls, data, where: str):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {data!r}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)} (allowed: {sorted(names)})")
    missing = [f.name for f in dataclasses.fields(cls) if f.name not in data and f.default is dataclasses.MISSING
               and f.default_factory is dataclasses.MISSING]
    if missing:
        raise ValueError(f"{where}: missing required keys {missing}")
    return cls(**{k: _convert(hints[k], v, f"{where}.{k}") for k, v in data.items()})


def _check_training(where: str, t: Training) -> None:
    if t.steps < 0 or t.problems < 1 or t.max_tokens < 1 or t.lr <= 0:
        raise ValueError(f"{where}: needs steps >= 0, problems >= 1, max_tokens >= 1 and lr > 0")
    if t.rollouts < 2:  # an attempt is weighed against the member's other attempts at the same problem
        raise ValueError(f"{where}: rollouts must be >= 2")
    if not 0 <= t.length.free < t.max_tokens or t.length.slope < 0:
        raise ValueError(f"{where}: length needs 0 <= free < max_tokens and slope >= 0")


def check_profile(where: str, p: Profile) -> None:
    if p.loader not in LOADERS or p.cards not in (1, 2):
        raise ValueError(f"{where}: loader must be one of {LOADERS} and cards 1 or 2")
    if not p.lora_targets or not p.adapter_prefix.endswith("."):
        raise ValueError(f"{where}: lora_targets must be given and adapter_prefix end with '.'")
    unset = [k for k, v in dataclasses.asdict(p.server).items() if v is None]
    if unset:
        raise ValueError(f"{where}: server must give every setting; missing {unset}")
    if p.token_budget < 1 or min(p.check.token_mean_abs, p.check.seq_abs_per_token) <= 0 or min(
            p.check.token_mean_abs_per_deviation, p.check.seq_abs_per_token_per_deviation) < 0:
        raise ValueError(f"{where}: token_budget must be >= 1, the check's absolute limits > 0 and its parts per "
                         "deviation >= 0")


def profile_entry(model: str, path: str | Path = MODELS_FILE) -> dict:
    """The profile of `model` as written in the models file; the engine refuses a model without one."""
    profiles = yaml.safe_load(Path(path).read_text())
    if model not in profiles:
        raise ValueError(f"no profile for model {model!r} in {path} (profiles: {sorted(profiles)}); the engine "
                         "runs only models with a profile")
    return profiles[model]


def parse_profile(entry: dict, where: str) -> Profile:
    profile = _build(Profile, entry, where)
    check_profile(where, profile)
    return profile


def load_profile(model: str, path: str | Path = MODELS_FILE) -> Profile:
    return parse_profile(profile_entry(model, path), f"{path}: {model}")


def model_dir(profile: Profile) -> str:
    """The profile's weights, which must be a directory on this machine: nothing is ever fetched from a hub."""
    if not Path(profile.path).is_absolute() or not (Path(profile.path) / "config.json").is_file():
        raise SystemExit(f"model weights not found at {profile.path!r}: a profile's path is an absolute directory "
                         "holding the model (nothing is downloaded)")
    return profile.path


def parse(data: dict) -> RunConfig:
    cfg = _build(RunConfig, data, "config")
    p = cfg.profile
    check_profile(f"config.profile ({cfg.model})", p)
    if cfg.trainer.shared_prefix and not p.packed_rows:
        raise ValueError(f"config.trainer.shared_prefix: {cfg.model} cannot pack completions behind a shared prompt")
    # the profile's server settings and token budget where the run config leaves them unset
    server = dataclasses.replace(p.server, **{k: v for k, v in dataclasses.asdict(cfg.server).items() if v is not None})
    t = cfg.trainer
    trainer = dataclasses.replace(t, token_budget=p.token_budget if t.token_budget is None else t.token_budget,
                                  shared_prefix=p.packed_rows if t.shared_prefix is None else t.shared_prefix)
    if trainer.token_budget < 1:
        raise ValueError("config.trainer.token_budget must be >= 1")
    cfg = dataclasses.replace(cfg, server=server, trainer=trainer)
    if not _ID.match(cfg.name):
        raise ValueError("config.name: use letters, digits, '_' and '-' only")
    ids = [m.id for m in cfg.members]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("config.members: member ids must be present and unique")
    seeds = [m.seed for m in cfg.members]
    repeated = sorted({s for s in seeds if seeds.count(s) > 1})
    if repeated:  # a shared seed means a shared LoRA initialisation and common random numbers in every draw
        raise ValueError(f"config.members: seeds must be distinct; repeated: {repeated}")
    _check_training("config.training", cfg.training)
    for m in cfg.members:
        if not _ID.match(m.id) or m.id in ("base", "population"):
            raise ValueError(f"member {m.id}: use letters, digits, '_' and '-' only, and not the names base and "
                             "population")
        if m.role not in ROLES:
            raise ValueError(f"member {m.id}: role must be one of {ROLES}")
        _check_training(f"member {m.id}", cfg.training_of(m))  # also validates the overrides
    if cfg.probes.every < 1 or cfg.probes.max_tokens < 1 or (cfg.probes.settings is not None
                                                             and cfg.probes.settings < 1):
        raise ValueError("config.probes: every, max_tokens and settings must be >= 1")
    return cfg


def load(path: str | Path) -> RunConfig:
    """A run config; one without a profile (as written, not yet prepared) gets its model's from configs/models.yaml."""
    data = yaml.safe_load(Path(path).read_text())
    if "profile" not in data and "model" in data:
        data["profile"] = profile_entry(data["model"])
    return parse(data)
