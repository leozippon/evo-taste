"""The run config schema and the model profiles: defaults, per-member overrides, and every refusal."""

import copy

import pytest
import yaml

from evotaste import config, paths
from tests.conftest import TINY_PROFILE

EPISODE = {"turns": 4, "max_tokens": 6144, "context": 32768, "system": "Reason step by step."}
BASE = {"name": "t", "model": "tiny", "seed": 0, "fixed_seed": 1, "profile": TINY_PROFILE, "episode": EPISODE,
        "training": {"steps": 150, "problems": 12, "episodes": 2, "lr": 5e-5, "keep": [25, 150]},
        "probes": {"every": 25, "episodes": 2},
        "members": [{"id": "m00", "seed": 1}, {"id": "m01", "seed": 2, "overrides": {"lr": 2.5e-5}},
                    {"id": "fixed", "seed": 3, "role": "baseline"}]}


def parse(**change):
    data = copy.deepcopy(BASE)
    for key, value in change.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key].update(value)
        else:
            data[key] = value
    return config.parse(data)


def test_defaults_and_the_profile_s_settings():
    cfg = parse()
    assert cfg.episode == config.Episode(4, 6144, 32768, "Reason step by step.") and cfg.episode.texts is None
    assert cfg.probes.settings is None and (cfg.lora.rank, cfg.lora.alpha) == (32, 64)
    # server settings and the token budget are the profile's where the run config leaves them unset
    assert cfg.server == config.Server(**TINY_PROFILE["server"]) and cfg.trainer.token_budget == 8192
    assert cfg.trainer.shared_prefix is True
    own = parse(server={"kv_cache": "8G"}, trainer={"token_budget": 4096, "shared_prefix": False})
    assert own.server.kv_cache == "8G" and own.server.max_num_seqs == 512
    assert (own.trainer.token_budget, own.trainer.shared_prefix) == (4096, False)


def test_a_member_has_a_role_and_may_have_its_own_learning_rate_credit_and_weights():
    cfg = parse()
    plain, slow, baseline = (cfg.training_of(m) for m in cfg.members)
    assert plain == baseline == cfg.training and slow == config.Training(150, 12, 2, 2.5e-5, (25, 150))
    assert [m.role for m in cfg.members] == ["member", "member", "baseline"]
    assert {(m.credit, m.weights) for m in cfg.members} == {("earned", "signed")}
    control = parse(members=[{"id": "c", "seed": 4, "credit": "permuted", "weights": "positive"}]).member("c")
    assert (control.credit, control.weights) == ("permuted", "positive")
    assert cfg.member("m01").seed == 2
    with pytest.raises(KeyError):
        cfg.member("nobody")


def test_the_learning_rate_rises_over_the_warmup_and_without_one_is_lr_from_the_first_step():
    from evotaste.member import course

    cfg = parse()
    assert cfg.training.warmup == 1 and [cfg.training.rate(t) for t in (0, 1, 149)] == [5e-5] * 3
    warm = parse(training={"warmup": 10})
    assert [warm.training.rate(t) for t in (0, 4, 9, 10, 149)] == pytest.approx([5e-6, 2.5e-5, 5e-5, 5e-5, 5e-5])
    # a member's course without a warmup is the one its state recorded before there was one
    assert course(cfg, cfg.member("m01")) == {"training": {"steps": 150, "problems": 12, "episodes": 2, "lr": 2.5e-5,
                                                           "keep": [25, 150]}, "lora": {"rank": 32, "alpha": 64}}
    assert course(warm, warm.member("m01"))["training"]["warmup"] == 10


@pytest.mark.parametrize("change, match", [
    ({"culling": {"enabled": False}}, "unknown keys"),
    ({"training": {"prompts": 24}}, "unknown keys"),
    ({"training": {"steps": "many"}}, "expected int"),
    ({"training": {"episodes": 1}}, "episodes must be >= 2"),
    ({"training": {"rollouts": 4}}, "unknown keys"),
    ({"training": {"max_tokens": 4096}}, "unknown keys"),
    ({"training": {"lr": 0}}, "lr > 0"),
    ({"training": {"warmup": 0}}, "warmup >= 1"),
    ({"members": [{"id": "a", "seed": 1, "overrides": {"warmup": 10}}]}, "are not among"),
    ({"training": {"keep": [0, 150]}}, "keep lists steps from 1 to steps, increasing"),
    ({"training": {"keep": [150, 25]}}, "keep lists steps"),
    ({"training": {"keep": [151]}}, "keep lists steps"),
    ({"probes": {"every": 0}}, "probes"),
    ({"probes": {"episodes": 0}}, "probes"),
    ({"episode": {**EPISODE, "turns": 0}}, "config.episode"),
    ({"episode": {**EPISODE, "context": 6144}}, "a context above max_tokens"),
    ({"episode": {**EPISODE, "system": " "}}, "a system sentence"),
    ({"episode": {**EPISODE, "length": {"free": 2048}}}, "unknown keys"),
    ({"name": "a/b"}, "config.name"),
    ({"members": []}, "present and unique"),
    ({"members": [{"id": "a", "seed": 1}, {"id": "a", "seed": 2}]}, "present and unique"),
    ({"members": [{"id": "a", "seed": 1}, {"id": "b", "seed": 1}]}, "seeds must be distinct"),
    ({"members": [{"id": "a@1", "seed": 1}]}, "letters, digits"),
    ({"members": [{"id": "base", "seed": 1}]}, "not the names base and population"),
    ({"members": [{"id": "a", "seed": 1, "overrides": {"problems": 96}}]}, "overrides .'problems'. are not among"),
    ({"members": [{"id": "a", "seed": 1, "overrides": {"steps": 10}}]}, "are not among"),
    ({"members": [{"id": "a", "seed": 1, "overrides": {"episodes": 4}}]}, "are not among"),
    ({"members": [{"id": "a", "seed": 1, "role": "control"}]}, "role must be one of"),
    ({"members": [{"id": "a", "seed": 1, "credit": "shuffled"}]}, "credit must be one of"),
    ({"members": [{"id": "a", "seed": 1, "weights": "clipped"}]}, "weights must be one of"),
    ({"probes": {"every": 25, "episodes": 2, "settings": 0}}, "every, episodes and settings must be >= 1"),
    ({"probes": {"every": 25, "episodes": 2, "max_tokens": 4096}}, "unknown keys"),
    ({"members": [{"id": "a", "seed": 1, "parent": {"member": "b", "step": 1}}]}, "unknown keys"),
    ({"trainer": {"token_budget": 0}}, "token_budget"),
])
def test_refusals(change, match):
    with pytest.raises(ValueError, match=match):
        parse(**change)


def test_a_config_needs_every_required_key():
    for key in ("name", "model", "fixed_seed", "episode"):
        data = {k: v for k, v in BASE.items() if k != key}
        with pytest.raises(ValueError, match="missing required keys"):
            config.parse(data)
    for key in config.TRAINING_KEYS:
        data = {k: v for k, v in BASE.items() if k != key}
        with pytest.raises(ValueError, match=f"a training run gives .* missing .'{key}'."):
            config.parse(data)
    for section, keys in (("episode", ("turns", "max_tokens", "context", "system")),
                          ("training", ("episodes", "lr", "keep")), ("probes", ("every", "episodes"))):
        for key in keys:  # none of them has a default
            with pytest.raises(ValueError, match=f"missing required keys .*{key}"):
                config.parse({**BASE, section: {k: v for k, v in BASE[section].items() if k != key}})


def test_model_profiles():
    profiles = yaml.safe_load(config.MODELS_FILE.read_text())
    assert sorted(profiles) == ["Qwen3-4B-Instruct-2507", "Qwen3.8-27B-FP8"]
    small, large = (config.load_profile(name) for name in sorted(profiles))
    assert (small.loader, small.packed_rows, small.thinking_switch) == ("standard", True, False)
    assert (large.loader, large.packed_rows, large.thinking_switch) == ("fp8", False, True)
    assert "in_proj_qkv" in large.lora_targets and large.adapter_prefix == "model.language_model.layers."
    for profile in (small, large):  # a part per nat of deviation, far below a swapped adapter's whole deviation
        assert 0 < profile.check.seq_abs_per_token_per_deviation <= 0.1 >= profile.check.token_mean_abs_per_deviation > 0
    with pytest.raises(ValueError, match="no profile for model"):
        config.load_profile("a-model-without-a-profile")
    # a model that cannot pack rows refuses a run config that asks for it
    with pytest.raises(ValueError, match="cannot pack"):
        parse(profile={**TINY_PROFILE, "packed_rows": False}, trainer={"shared_prefix": True})
    assert parse(profile={**TINY_PROFILE, "packed_rows": False}).trainer.shared_prefix is False
    for bad, match in (({"loader": "int8"}, "loader"), ({"cards": 1}, "unknown keys"), ({"adapter_prefix": "model.layers"},
                                                                                 "adapter_prefix"),
                       ({"server": {**TINY_PROFILE["server"], "kv_cache": None}}, "server must give every setting"),
                       ({"check": {"token_mean_abs": 0, "seq_abs_per_token": 0.1}}, "absolute limits")):
        with pytest.raises(ValueError, match=match):
            config.parse_profile({**TINY_PROFILE, **bad}, "p")


SERVED = {k: TINY_PROFILE[k] for k in ("thinking_switch", "server_args", "server")}  # a profile without a trainer
CENSUS = {"name": "g", "model": "tiny", "fixed_seed": 1, "profile": SERVED, "episode": EPISODE,
          "census": {"families": ["makespan", "circle-packing"], "settings": 4}}


def test_a_census_run_has_no_members_and_its_model_needs_no_trainer():
    cfg = config.parse(copy.deepcopy(CENSUS))
    assert cfg.census == config.Census(("makespan", "circle-packing"), 4) and cfg.members == ()
    assert cfg.training is None and not cfg.profile.trains and cfg.server == config.Server(**SERVED["server"])
    assert config.parse({**CENSUS, "census": {}}).census == config.Census()  # every family, every fixed setting
    for key, value in [*((k, BASE[k]) for k in config.TRAINING_KEYS), ("lora", {"rank": 8}), ("trainer", {})]:
        with pytest.raises(ValueError, match=f"a census run has no members .* gives .'{key}'."):
            config.parse({**CENSUS, key: value})
    for census in ({"settings": 0}, {"families": []}, {"families": ["makespan", "makespan"]}):
        with pytest.raises(ValueError, match="config.census"):
            config.parse({**CENSUS, "census": census})
    with pytest.raises(ValueError, match="a training run needs the trainer's settings"):
        config.parse({**BASE, "profile": SERVED})
    with pytest.raises(ValueError, match=r"given all together or not at all; missing \['check'\]"):
        config.parse_profile({k: v for k, v in TINY_PROFILE.items() if k != "check"}, "p")


def test_weights_are_a_directory_of_the_model_store_and_nothing_is_fetched(tmp_path, monkeypatch):
    store = tmp_path / "models"
    (store / "empty").mkdir(parents=True)
    for name in ("Qwen/Qwen3-4B-Instruct-2507", "missing", "empty"):  # a hub id, no directory, no model in it
        with pytest.raises(SystemExit, match="holds no config.json"):
            paths.model(name)
    (store / "m").mkdir()
    (store / "m" / "config.json").write_text("{}")
    assert paths.model("m") == store / "m"
    assert paths.run("r") == tmp_path / "runs" / "r"
    for name in ("runs/r", "/abs/r", "..", ""):  # a run is named, never located: it cannot land outside the runs root
        with pytest.raises(SystemExit, match="is not a run's name"):
            paths.run(name)
    for variable in ("EVOTASTE_MODELS", "EVOTASTE_RUNS", "EVOTASTE_RESULTS", "EVOTASTE_LOGS"):
        monkeypatch.delenv(variable)  # a root that is needed and not set is an error, never a default
    for root in (lambda: paths.model("m"), paths.runs, paths.results, paths.logs):
        with pytest.raises(SystemExit, match="is not set"):
            root()


def test_the_committed_run_configs_parse():
    for path in sorted((config.MODELS_FILE.parent / "run").glob("*.yaml")):
        cfg = config.load(path)
        assert cfg.name == path.stem and cfg.model in yaml.safe_load(config.MODELS_FILE.read_text())
