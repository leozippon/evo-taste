"""Run configuration schema (configs/run/*.yaml) and model profiles (configs/models.yaml). Unknown keys and invalid
values are errors, never ignored.

`worker prepare <name>` freezes configs/run/<name>.yaml into the run's config.yaml (evotaste.paths), with the profile
of its model written into it; every later command reads only that copy, so a later change of configs/models.yaml cannot
alter a prepared run.

A run is of one of two kinds. A training run has members, their course (`training`), probes and the training stream's
seed. A census run has a `census` block and none of those: it is a set of fixed problems on which `evaluate run
--adapters base` plays the served model's episodes, and its model's profile needs only the server's settings.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from evotaste import paths

LOADERS = ("standard", "fp8")
ROLES = ("member", "baseline")
CREDITS = ("earned", "permuted")
WEIGHTS = ("signed", "positive")
TRAINING_KEYS = ("seed", "training", "probes", "members")  # a training run gives them all, a census run none
TRAINER_KEYS = ("lora_targets", "packed_rows", "adapter_prefix", "loader", "token_budget", "check")  # of a profile
OVERRIDABLE = ("lr",)  # the keys of `training` a member may have of its own
MODELS_FILE = Path("configs/models.yaml")  # relative to the repository root, where every command runs
RUN_CONFIGS = Path("configs/run")  # the source config of the run <name> is <name>.yaml here
_ID = paths.NAME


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
    A run config may replace the server settings and the token budget, nothing else of it. The weights are the
    model store's directory of the model's name (paths.model). A model that is only served (in a census run, as the
    judge) needs the server's settings alone; the trainer's (TRAINER_KEYS) are given all together or not at all, and a
    training run needs them."""
    thinking_switch: bool  # the chat template honours enable_thinking=False (else it has no thinking at all)
    server_args: tuple[str, ...]  # `vllm serve` flags beyond the engine's own
    server: Server  # every key given
    lora_targets: tuple[str, ...] | None = None  # module names the adapter wraps
    packed_rows: bool | None = None  # whether completions can share a row behind one prompt (needs a 4D attention mask)
    adapter_prefix: str | None = None  # the server's name of the decoder layers in adapter keys (PEFT's is
    # "model.layers.")
    loader: str | None = None  # the trainer's frozen weights: standard (bf16) | fp8 (8-bit storage, expanded per layer)
    token_budget: int | None = None  # the trainer's default token budget
    allocator: str | None = None  # the trainer's CUDA allocator settings (PYTORCH_CUDA_ALLOC_CONF syntax), or none
    check: Check | None = None

    @property
    def trains(self) -> bool:
        return self.loader is not None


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


@dataclass(frozen=True)
class Episode:
    """What an episode is (evotaste.episode): `turns` answers of up to `max_tokens` tokens each, in a server context of
    `context` tokens, under the system sentence `system`. A run config gives every key but `texts`, the words of the
    episode (episode.TEXTS), which `worker prepare` freezes beside them and every episode of the run is played with."""
    turns: int
    max_tokens: int
    context: int
    system: str
    texts: dict | None = None


@dataclass(frozen=True)
class Training:
    """A member's course: `steps` updates, each on `episodes` episodes of each of the step's `problems` problems of
    the training stream. Every member takes the same steps of the same problems. The adapters after the updates
    `keep` names are kept for evaluation (in bf16, as the server serves them). The learning rate rises linearly to
    `lr` over the first `warmup` updates (rate); with 1, the default, it is `lr` from the first."""
    steps: int
    problems: int
    episodes: int
    lr: float
    keep: tuple[int, ...]
    warmup: int = 1

    def rate(self, step: int) -> float:
        """The learning rate of the update at `step` (counted from 0)."""
        return self.lr * min(1.0, (step + 1) / self.warmup)


@dataclass(frozen=True)
class Probes:
    every: int  # probe every `every` steps and after the last step
    episodes: int  # episodes of each probed problem
    # fixed settings of each family that a probe uses (default: all of them; evaluation always uses all): a seeded
    # choice made when the run is prepared, the same for the base model, every member and every probe step
    settings: int | None = None


@dataclass(frozen=True)
class Census:
    """The fixed problems of a census run: every fixed setting of `families` (default: every training and selection
    family), or `settings` of each, the seeded choice a probe of the same fixed seed makes (problems.choose)."""
    families: tuple[str, ...] | None = None
    settings: int | None = None


@dataclass(frozen=True)
class MemberSpec:
    id: str
    seed: int  # LoRA initialisation and every sampling seed
    # member: of the population, ranked by the harvest; baseline: trained, probed and evaluated like a member and
    # never ranked
    role: str = "member"
    overrides: dict = field(default_factory=dict)  # its own learning rate (lr)
    credit: str = "earned"  # earned | permuted: each group's credits permuted among its episodes (a control)
    weights: str = "signed"  # signed | positive: weights below 0 made 0, so only turns above their group's mean train


@dataclass(frozen=True)
class RunConfig:
    name: str  # the run's name and its config's file name: its directories under the runs, logs and results roots
    model: str  # the name of its profile in configs/models.yaml and of its directory in the model store
    fixed_seed: int  # the fixed problems of probes and evaluation: runs with one fixed seed share them
    episode: Episode
    # The model's profile. A run config as written has none (`load` takes it from configs/models.yaml); the frozen
    # copy of a prepared run carries the one it was prepared with.
    profile: Profile
    # a training run's (TRAINING_KEYS, all given), or a census run's `census`
    seed: int | None = None  # the training stream
    training: Training | None = None
    probes: Probes | None = None
    members: tuple[MemberSpec, ...] = ()
    census: Census | None = None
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
    if t.steps < 0 or t.problems < 1 or t.lr <= 0 or t.warmup < 1:
        raise ValueError(f"{where}: needs steps >= 0, problems >= 1, lr > 0 and warmup >= 1")
    if t.episodes < 2:  # a turn is weighed against the member's other episodes of the same problem at the same turn
        raise ValueError(f"{where}: episodes must be >= 2")
    if list(t.keep) != sorted(set(t.keep)) or not all(1 <= s <= t.steps for s in t.keep):
        raise ValueError(f"{where}: keep lists steps from 1 to steps, increasing (no adapter is kept at step 0: it is "
                         "the base model)")


def check_profile(where: str, p: Profile) -> None:
    unset = [k for k, v in dataclasses.asdict(p.server).items() if v is None]
    if unset:
        raise ValueError(f"{where}: server must give every setting; missing {unset}")
    given = [k for k in TRAINER_KEYS if getattr(p, k) is not None]
    if not given:
        return
    if len(given) < len(TRAINER_KEYS):
        raise ValueError(f"{where}: the trainer's settings {list(TRAINER_KEYS)} are given all together or not at all; "
                         f"missing {[k for k in TRAINER_KEYS if k not in given]}")
    if p.loader not in LOADERS:
        raise ValueError(f"{where}: loader must be one of {LOADERS}")
    if not p.lora_targets or not p.adapter_prefix.endswith("."):
        raise ValueError(f"{where}: lora_targets must be given and adapter_prefix end with '.'")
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


def parse(data: dict) -> RunConfig:
    cfg = _build(RunConfig, data, "config")
    p = cfg.profile
    check_profile(f"config.profile ({cfg.model})", p)
    if not _ID.match(cfg.name):
        raise ValueError("config.name: use letters, digits, '_' and '-' only")
    e = cfg.episode
    if e.turns < 1 or e.max_tokens < 1 or e.context <= e.max_tokens or not e.system.strip():
        raise ValueError("config.episode: needs turns >= 1, max_tokens >= 1, a context above max_tokens and a system "
                         "sentence")
    # the profile's server settings where the run config leaves them unset
    cfg = dataclasses.replace(cfg, server=dataclasses.replace(
        p.server, **{k: v for k, v in dataclasses.asdict(cfg.server).items() if v is not None}))
    if cfg.census is not None:
        given = [k for k in (*TRAINING_KEYS, "lora", "trainer") if k in data]
        if given:
            raise ValueError(f"config: a census run has no members and nothing of training; it gives {given}")
        c = cfg.census
        if (c.settings is not None and c.settings < 1) or (c.families is not None and (
                not c.families or len(set(c.families)) != len(c.families))):
            raise ValueError("config.census: settings must be >= 1, and families, if given, a list of distinct names")
        return cfg
    missing = [k for k in TRAINING_KEYS if k not in data]
    if missing:
        raise ValueError(f"config: a training run gives {list(TRAINING_KEYS)} (a census run a census block); missing "
                         f"{missing}")
    if not p.trains:
        raise ValueError(f"config.profile ({cfg.model}): a training run needs the trainer's settings "
                         f"{list(TRAINER_KEYS)} in its model's profile")
    if cfg.trainer.shared_prefix and not p.packed_rows:
        raise ValueError(f"config.trainer.shared_prefix: {cfg.model} cannot pack completions behind a shared prompt")
    # the profile's token budget where the run config leaves it unset
    t = cfg.trainer
    trainer = dataclasses.replace(t, token_budget=p.token_budget if t.token_budget is None else t.token_budget,
                                  shared_prefix=p.packed_rows if t.shared_prefix is None else t.shared_prefix)
    if trainer.token_budget < 1:
        raise ValueError("config.trainer.token_budget must be >= 1")
    cfg = dataclasses.replace(cfg, trainer=trainer)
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
        for key, allowed in (("role", ROLES), ("credit", CREDITS), ("weights", WEIGHTS)):
            if getattr(m, key) not in allowed:
                raise ValueError(f"member {m.id}: {key} must be one of {allowed}")
        _check_training(f"member {m.id}", cfg.training_of(m))  # also validates the overrides
    probes = cfg.probes
    if min(probes.every, probes.episodes, 1 if probes.settings is None else probes.settings) < 1:
        raise ValueError("config.probes: every, episodes and settings must be >= 1")
    return cfg


def load(path: str | Path) -> RunConfig:
    """A run config; one without a profile (as written, not yet prepared) gets its model's from configs/models.yaml."""
    data = yaml.safe_load(Path(path).read_text())
    if "profile" not in data and "model" in data:
        data["profile"] = profile_entry(data["model"])
    return parse(data)
