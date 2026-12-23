"""The worker's commands: `prepare` (the frozen config, the run's problems, the base model's probe), `adopt` (a
recorded move to a later profile or scoring version), where a worker puts its server and trainer, and a run end to end
with the real harness in the real sandbox: a stand-in sampler answers with the families' reference programs."""

import contextlib

import pytest
import yaml

from evotaste import episode, member as member_module, refine, worker
from evotaste.method import run_report
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import SCORING
from evotaste.records import read_json, read_jsonl, read_jsonl_gz, write_json
from tests import engine_fakes
from tests.conftest import TINY_PROFILE, make_policy

CONFIG = {"name": "r", "model": "tiny", "seed": 3, "fixed_seed": 5, "episode": engine_fakes.EPISODE,
          "training": {"steps": 2, "problems": 2, "episodes": 2, "lr": 1e-3, "keep": [1, 2]},
          "probes": {"every": 1, "episodes": 1},
          "members": [{"id": "a", "seed": 1}, {"id": "b", "seed": 2, "role": "baseline"}]}
TURNS = engine_fakes.EPISODE["turns"]


@pytest.fixture
def workdir(tmp_path, monkeypatch, base_model):
    """A repository root with a models file, a run config, and stand-ins for the tokenizer, the problem builder (two
    fixed problems; problems that only the stub scorer can score), the scorer and the server."""
    monkeypatch.chdir(tmp_path)
    for cached in (problems._fixed, problems.probe, problems.stream):  # keyed by the relative path runs/r
        cached.cache_clear()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "models.yaml").write_text(yaml.safe_dump({"tiny": TINY_PROFILE}))
    (tmp_path / "configs" / "run").mkdir()
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump(CONFIG, sort_keys=False))
    (tmp_path / "models" / "tiny").mkdir(parents=True)  # the model store's directory of the model (paths.model)
    (tmp_path / "models" / "tiny" / "config.json").write_text("{}")
    monkeypatch.setattr(worker, "Run", engine_fakes.FakeRun)
    monkeypatch.setattr(worker, "revision", lambda name: "rev")
    monkeypatch.setattr(problems, "fixed_jobs", lambda seed, *choice: problems.stream_jobs(seed, 0, 2))
    monkeypatch.setattr(problems, "build", lambda jobs, **how: (engine_fakes.stub_problem(j[0], j[1]) for j in jobs))
    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)
    served = []  # the label of every server started, and "trainer" for every policy loaded, in order

    @contextlib.contextmanager
    def serving(label):
        served.append(label)
        yield engine_fakes.FakeSampler(make_policy(base_model))
    monkeypatch.setattr(worker, "serving", serving)
    monkeypatch.setattr(worker, "run_server", lambda run, overrides, label: label)
    monkeypatch.setattr(worker, "Policy", lambda *args, **kw: served.append("trainer") or make_policy(base_model))
    return tmp_path, served


def test_prepare_freezes_the_config_builds_the_problems_and_probes_the_base_model(workdir, base_model, monkeypatch):
    tmp_path, served = workdir
    worker.prepare("r", {})
    run_dir = tmp_path / "runs" / "r"
    frozen = yaml.safe_load((run_dir / "config.yaml").read_text())
    # the config with its model's profile and the episode's words written into it
    assert frozen == {**CONFIG, "episode": {**CONFIG["episode"], "texts": episode.TEXTS}, "profile": TINY_PROFILE}
    assert read_json(run_dir / "prepared.json") | {"time": 0} == {"time": 0, "revision": "rev", "scoring": SCORING}
    assert len(problems.fixed(run_dir)) == 2
    # the stream: every step of the course, the same problems for every member
    assert sorted(p.name for p in (run_dir / "problems" / "stream").iterdir()) == ["step_000000.jsonl.gz",
                                                                                   "step_000001.jsonl.gz"]
    assert len(problems.stream(run_dir, 1)) == 2
    base = read_jsonl_gz(run_dir / "base" / "probe.jsonl.gz")  # an episode of each fixed problem, turn by turn
    assert [(r["problem"], r["turn"]) for r in base] == [(p["id"], t) for p in problems.fixed(run_dir)
                                                         for t in range(TURNS + 1)] and base[0]["step"] is None
    assert read_json(run_dir / "base" / "probe_summary.json")["episodes"] == 2 and served == ["prepare"]

    # again: nothing is built or generated twice, and what the run was prepared with stays
    files = {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    monkeypatch.setattr(problems, "build", lambda jobs, **how: pytest.fail("built again"))
    worker.prepare("r", {})
    assert served == ["prepare"] and files == {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump({**CONFIG, "seed": 4}))
    with pytest.raises(SystemExit, match="exists with a different config"):
        worker.prepare("r", {})
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump({**CONFIG, "name": "other", "profile": TINY_PROFILE}))
    with pytest.raises(SystemExit, match="the profile comes from"):
        worker.prepare("r", {})
    (tmp_path / "configs" / "run" / "other.yaml").write_text(yaml.safe_dump(
        {**CONFIG, "name": "other", "episode": {**CONFIG["episode"], "texts": episode.TEXTS}}))
    with pytest.raises(SystemExit, match="the episode's words are the code's"):
        worker.prepare("other", {})
    assert not (tmp_path / "runs" / "other").exists()
    # a run prepared with other words, an introduction that names the answer's limit, plays them with its own limit;
    # one whose words lack a part the code uses is refused, and so is preparing the run again
    limit = ("An answer may be at most {} tokens long, reasoning included. A longer one is cut off and its program is "
             "not run.\n\n")
    frozen["episode"]["texts"]["intro"] = limit.format("{max_tokens}") + episode.TEXTS["intro"]
    (run_dir / "config.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False))
    run = engine_fakes.FakeRun(run_dir)
    run.sampler = engine_fakes.FakeSampler(make_policy(base_model))
    given = [r for r in member_module.probe(run, engine_fakes.MODEL, "words") if r["turn"] == 0]
    told = limit.format(CONFIG["episode"]["max_tokens"]) + episode.TEXTS["intro"]
    assert given and all(r["text"].startswith(f"{told}\n\n```python\n") for r in given)
    monkeypatch.setattr(episode, "TEXTS", {**episode.TEXTS, "limit": "An answer is at most {max_tokens} tokens."})
    with pytest.raises(SystemExit, match="prepared with words of the episode in other parts than this code's"):
        engine_fakes.FakeRun(run_dir)
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump(CONFIG))
    with pytest.raises(SystemExit, match="or other words of the episode than this code's"):
        worker.prepare("r", {})


def test_an_interrupted_prepare_continues_and_a_worker_waits_for_it(workdir, monkeypatch):
    tmp_path, served = workdir
    built = []
    monkeypatch.setattr(problems, "build", lambda jobs, **how: (
        built.append(j[0]) or engine_fakes.stub_problem(j[0], j[1]) for j in jobs))
    real_write, written = problems.write_jsonl_gz, []

    def killed_after_the_first_step(path, records):
        real_write(path, records)
        written.append(path.name)
        if path.name == "step_000000.jsonl.gz":
            raise KeyboardInterrupt
    monkeypatch.setattr(problems, "write_jsonl_gz", killed_after_the_first_step)
    with pytest.raises(KeyboardInterrupt):
        worker.prepare("r", {})
    with pytest.raises(SystemExit, match="has not finished"):
        worker.run_member(tmp_path / "runs" / "r", "a", {})
    monkeypatch.setattr(problems, "write_jsonl_gz", real_write)
    built.clear()
    worker.prepare("r", {})
    assert [b.split("/")[1] for b in built] == ["train-1-0", "train-1-1"]  # only what was missing
    assert (tmp_path / "runs" / "r" / "base" / "probe_summary.json").exists()


def test_probes_use_a_recorded_choice_of_fixed_settings_and_evaluation_uses_them_all(workdir, base_model,
                                                                                    monkeypatch):
    tmp_path, _ = workdir
    families = ("makespan", "set-cover", "knapsack")  # four fixed settings of each
    monkeypatch.setattr(problems, "fixed_jobs", lambda seed, *choice: [(f"{f}/s{i}", f, f"s{i}", {}, "t", ())
                                                                       for f in families for i in range(4)])
    config = {**CONFIG, "probes": {**CONFIG["probes"], "settings": 2}}
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    worker.prepare("r", {})
    run_dir = tmp_path / "runs" / "r"
    record = read_json(problems.probe_path(run_dir))
    chosen = record["problems"]
    assert record["settings"] == 2 and len(chosen) == 6  # two settings of each family, in the fixed set's order
    assert [c.split("/")[0] for c in chosen] == ["makespan", "makespan", "set-cover", "set-cover", "knapsack",
                                                 "knapsack"]
    assert chosen == [p["id"] for p in problems.fixed(run_dir) if p["id"] in chosen]
    # the base model and every member play exactly these, at every probe step; the failure rule compares like
    assert [r["problem"] for r in episode.returned(read_jsonl_gz(run_dir / "base" / "probe.jsonl.gz"))] == chosen
    assert read_json(run_dir / "base" / "probe_summary.json")["episodes"] == 6
    engine_fakes.advance(run_dir, base_model, ["a", "b"])
    for m in ("a", "b"):
        for step in (0, 1, 2):
            probe = read_jsonl_gz(run_dir / "members" / m / "probes" / f"step_{step:06d}.jsonl.gz")
            assert [r["problem"] for r in episode.returned(probe)] == chosen
    assert len(engine_fakes.FakeRun(run_dir).fixed) == 12  # what evaluation runs on
    # the choice is the run's: made once from the fixed seed, kept, and another seed chooses otherwise
    problems.probe.cache_clear()
    problems.choose_probe(run_dir, 999, 1)
    assert read_json(problems.probe_path(run_dir))["problems"] == chosen
    others = set()
    for seed in range(8):
        problems.probe_path(run_dir).unlink()
        problems.choose_probe(run_dir, seed, 2)
        others.add(tuple(read_json(problems.probe_path(run_dir))["problems"]))
    assert len(others) > 1 and all(len(o) == 6 for o in others)
    problems.probe_path(run_dir).unlink()
    with pytest.raises(ValueError, match="5 fixed settings of makespan asked for; it has 4"):
        problems.choose_probe(run_dir, 5, 5)
    problems.probe.cache_clear()
    with pytest.raises(RuntimeError, match="records which fixed problems the probes use"):
        problems.probe(run_dir)  # a run without its record does not probe something else instead
    problems.choose_probe(run_dir, 5, None)
    assert len(read_json(problems.probe_path(run_dir))["problems"]) == 12  # without the key: all of them


def test_the_stream_is_built_in_blocks_and_a_worker_stops_at_a_step_that_is_not_built(workdir, base_model):
    tmp_path, _ = workdir
    worker.prepare("r", {}, stream_steps=1)  # the fixed set, the first step, the base probe
    run_dir = tmp_path / "runs" / "r"
    assert problems.built(run_dir) == 1 and (run_dir / "base" / "probe_summary.json").exists()
    for m in ("a", "b"):
        with pytest.raises(RuntimeError, match="built to step 1 only; build it further with `python -m evotaste.worker "
                                               "stream`"):
            engine_fakes.advance(run_dir, base_model, [m])
    # it stopped at the step it could not make, with the one before committed: nothing skipped, nothing waited for
    assert [read_json(run_dir / "members" / m / "state.json")["step"] for m in ("a", "b")] == [1, 1]
    with pytest.raises(SystemExit, match="the run has 2 steps; 3 asked for"):
        worker.build_stream(engine_fakes.FakeRun(run_dir), 3, 2)
    worker.build_stream(engine_fakes.FakeRun(run_dir), None, 2)  # `worker stream`: the rest, beside a run or not
    assert problems.built(run_dir) == 2
    engine_fakes.advance(run_dir, base_model, ["a", "b"])
    assert [read_json(run_dir / "members" / m / "state.json")["status"] for m in ("a", "b")] == ["done", "done"]


def test_adopt_records_a_move_to_later_limits_or_scoring_and_refuses_any_other_change(workdir, monkeypatch):
    tmp_path, _ = workdir
    worker.prepare("r", {})
    run_dir, models = tmp_path / "runs" / "r", tmp_path / "configs" / "models.yaml"
    worker.adopt(run_dir, "nothing changed")
    assert "adopted" not in read_json(run_dir / "prepared.json")

    check = {**TINY_PROFILE["check"], "seq_abs_per_token_per_deviation": 0.025}
    models.write_text(yaml.safe_dump({"tiny": {**TINY_PROFILE, "check": check, "token_budget": 4096}}))
    with pytest.raises(SystemExit, match="exists with a different config, another profile"):
        worker.prepare("r", {})  # a prepared run keeps its profile until it adopts another
    worker.adopt(run_dir, "limits that grow with the deviation")
    (record,) = read_json(run_dir / "prepared.json")["adopted"]
    assert record["reason"] == "limits that grow with the deviation" and record["revision"] == "rev"
    assert record["changed"] == {"check": {"old": TINY_PROFILE["check"], "new": check},
                                 "token_budget": {"old": 8192, "new": 4096}}
    run = engine_fakes.FakeRun(run_dir)
    assert run.cfg.profile.check.seq_abs_per_token_per_deviation == 0.025 and run.cfg.trainer.token_budget == 4096

    models.write_text(yaml.safe_dump({"tiny": {**TINY_PROFILE, "lora_targets": ["q_proj"]}}))
    with pytest.raises(SystemExit, match="cannot take over"):  # that would change the members' weights
        worker.adopt(run_dir, "fewer modules")
    models.write_text(yaml.safe_dump({"tiny": {**TINY_PROFILE, "check": check, "token_budget": 4096}}))

    # the code moves to another scoring version: the run is refused until the move is recorded
    for module in (worker, member_module):
        monkeypatch.setattr(module, "SCORING", SCORING + 1)
    with pytest.raises(SystemExit, match=f"is at scoring version {SCORING}, this code at {SCORING + 1}"):
        engine_fakes.FakeRun(run_dir)
    worker.adopt(run_dir, "an import no program used is refused")
    info = read_json(run_dir / "prepared.json")
    assert info["scoring"] == SCORING + 1 and info["adopted"][-1]["changed"] == {
        "scoring": {"old": SCORING, "new": SCORING + 1}}
    engine_fakes.FakeRun(run_dir)


def test_a_member_runs_in_a_process_of_its_own_and_says_when_a_step_is_committed(workdir, monkeypatch, capsys):
    import json

    tmp_path, served = workdir
    worker.prepare("r", {})
    run_dir = tmp_path / "runs" / "r"
    for visible in ("", "0,1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        with pytest.raises(SystemExit, match="one card"):
            worker.run_member(run_dir, "a", {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(KeyError):
        worker.run_member(run_dir, "nobody", {})
    capsys.readouterr()
    worker.main(["run", "r", "--member", "a"])
    assert capsys.readouterr().out == "member a committed step 1 of 2\nmember a committed step 2 of 2\n"
    assert read_json(run_dir / "members" / "a" / "state.json")["status"] == "done"
    # a step is a server phase (the due probe and the step's episodes) and then a trainer phase; the last probe a
    # server phase of its own
    assert served == ["prepare", "a", "trainer", "a", "trainer", "a"]
    worker.main(["run", "r", "--member", "a"])  # done: no server, nothing printed
    assert served == ["prepare", "a", "trainer", "a", "trainer", "a"] and capsys.readouterr().out == ""
    worker.main(["files", "r", "--member", "a"])
    files = json.loads(capsys.readouterr().out)
    assert files == {"resume": ["members/a/state.json", "members/a/writer", "members/a/history.jsonl",
                                "members/a/checkpoints/step_000002/adapter_config.json",
                                "members/a/checkpoints/step_000002/adapter_model.safetensors",
                                "members/a/checkpoints/step_000002/optimizer.pt"],
                     "records": [f"members/a/{d}/step_{t:06d}.jsonl.gz" for d, ts in (("episodes", (0, 1)),
                                                                                    ("probes", (0, 1, 2))) for t in ts],
                     "adapters": [f"members/a/adapters/step_{t:06d}/{f}" for t in (1, 2)
                                  for f in ("adapter_config.json", "adapter_model.safetensors")]}
    with pytest.raises(SystemExit):
        worker.main(["run", "r", "--members", "a,b"])  # one member per process


def test_a_step_trains_one_row_per_turn_on_the_ids_sent_at_its_rate_and_check_measures_it_untrained(
        workdir, base_model, monkeypatch, capsys):
    import json

    from evotaste.seeds import stable_seed
    from evotaste.trainer import Policy

    tmp_path, _ = workdir
    warm = {**CONFIG, "training": {**CONFIG["training"], "warmup": 4}}
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump(warm, sort_keys=False))
    worker.prepare("r", {})
    run_dir = tmp_path / "runs" / "r"
    run = engine_fakes.FakeRun(run_dir)
    run.base_model, run.stand_in = base_model, engine_fakes.FakeSampler(make_policy(base_model))
    sent, generate = {}, run.stand_in.generate

    def remembered(requests):
        out = generate(requests)
        sent.update({r.seed: (r, g[0]) for r, g in zip(requests, out)})
        return out
    run.stand_in.generate = remembered
    trained, rates, update = [], [], Policy.update
    monkeypatch.setattr(Policy, "update", lambda self, member, seqs, lr: trained.append(seqs) or rates.append(lr) or
                        update(self, member, seqs, lr))
    engine_fakes.run_members(run, ["a"])
    # each step's update at the step's rate, which its history line records: a quarter of lr, then half
    assert rates == [h["lr"] for h in read_jsonl(run_dir / "members" / "a" / "history.jsonl")] == pytest.approx(
        [2.5e-4, 5e-4])
    records = read_jsonl_gz(run_dir / "members" / "a" / "episodes" / "step_000000.jsonl.gz")
    answered = [r for r in records if r["turn"] > 0]
    # one row per answered turn, problem-major, then episode and turn: the prompt and the answer's ids as sent
    places = [(j, e, t) for j in range(2) for e in range(2) for t in range(1, TURNS + 1)]
    assert [(r["position"], r["episode"], r["turn"]) for r in answered] == places
    rows = trained[0]
    for row, r, (j, e, t) in zip(rows, answered, places, strict=True):
        request, sample = sent[stable_seed("episode", 1, 0, j, e, t)]
        assert (row.prompt, row.completion, row.weight) == (request.prompt, sample.token_ids, r["weight"])
        assert (r["prompt_tokens"], r["completion_tokens"]) == (len(request.prompt), len(sample.token_ids))

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    capsys.readouterr()
    worker.main(["check", "r", "--member", "b"])
    measured = json.loads(capsys.readouterr().out)
    assert (measured["member"], measured["step"], measured["all"]["rows"], measured["check"]["rows"]) == ("b", 0, 8, 2)
    assert sorted(measured["by_turn"]) == ["1", "2"] and len(measured["rows"]) == 8
    assert measured["all"]["deviation"] == 0 and measured["limits"]["token_mean_abs"] == TINY_PROFILE["check"][
        "token_mean_abs"]
    assert not (run_dir / "members" / "b").exists()  # nothing of the member is written


def test_a_control_weighs_a_group_by_its_credits_permuted_or_by_its_positive_weights_alone(tmp_path, base_model,
                                                                                           monkeypatch):
    from evotaste.trainer import advantages

    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)
    rules = {"ordinary": {}, "permuted": {"credit": "permuted"}, "positive": {"weights": "positive"},
             "both": {"credit": "permuted", "weights": "positive"}}
    groups, rows = {}, {}  # (rule, problem's position, turn) -> the episodes' (credit, weight); rule -> rows trained
    for name, rule in rules.items():  # one member of one seed: the same episodes at step 0 under every rule
        run_dir = engine_fakes.stub_run_dir(tmp_path / name, "r", [{"id": "a", "seed": 1, **rule}], steps=1, every=1)
        engine_fakes.advance(run_dir, base_model, ["a"])
        d = run_dir / "members" / "a"
        for r in read_jsonl_gz(d / "episodes" / "step_000000.jsonl.gz"):
            if r["turn"]:
                groups.setdefault((name, r["position"], r["turn"]), []).append((r["credit"], r["weight"]))
        rows[name] = read_jsonl(d / "history.jsonl")[0]["sequences"]
    weighted, swapped = dict.fromkeys(rules, 0), 0
    for j, t in [(j, t) for j in range(3) for t in range(1, TURNS + 1)]:
        earned = [c for c, _ in groups["ordinary", j, t]]
        weights = {name: [w for _, w in groups[name, j, t]] for name in rules}
        assert all([c for c, _ in groups[name, j, t]] == earned for name in rules)  # the records keep what was earned
        assert weights["ordinary"] == advantages(earned)  # an ordinary member's weights, as before
        assert weights["permuted"] == member_module.permuted(weights["ordinary"], 1, 0, j, t)
        assert sorted(weights["permuted"]) == sorted(weights["ordinary"])
        assert weights["positive"] == [w if w > 0 else 0.0 for w in weights["ordinary"]]
        assert weights["both"] == [w if w > 0 else 0.0 for w in weights["permuted"]]
        swapped += weights["permuted"] != weights["ordinary"]
        for name in rules:
            weighted[name] += sum(w != 0 for w in weights[name])
    assert swapped > 0
    # a row of weight 0 takes no part in the update, and positive weights leave the turns below the mean out
    assert rows == weighted and weighted["positive"] < weighted["ordinary"]
    # over many groups the permutation of two episodes swaps them about half the time, the same on every draw
    draws = [member_module.permuted([0, 1], 7, s, j, t) for s in range(250) for j in range(2) for t in (1, 2)]
    assert draws == [member_module.permuted([0, 1], 7, s, j, t) for s in range(250) for j in range(2) for t in (1, 2)]
    assert 0.45 < draws.count([1, 0]) / len(draws) < 0.55


def test_an_adoption_killed_between_its_two_files_is_completed_not_recorded_twice(workdir, monkeypatch):
    tmp_path, _ = workdir
    worker.prepare("r", {})
    run_dir, models = tmp_path / "runs" / "r", tmp_path / "configs" / "models.yaml"
    check = {**TINY_PROFILE["check"], "seq_abs_per_token_per_deviation": 0.025}
    models.write_text(yaml.safe_dump({"tiny": {**TINY_PROFILE, "check": check}}))
    monkeypatch.setattr(worker, "SCORING", SCORING + 1)
    monkeypatch.setattr(member_module, "SCORING", SCORING + 1)
    real = worker.atomic_write

    def killed(path, data):
        if path.name == "config.yaml":
            raise KeyboardInterrupt
        real(path, data)
    monkeypatch.setattr(worker, "atomic_write", killed)
    with pytest.raises(KeyboardInterrupt):
        worker.adopt(run_dir, "new limits and scoring")
    monkeypatch.setattr(worker, "atomic_write", real)
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["profile"]["check"] == TINY_PROFILE["check"]
    worker.adopt(run_dir, "again")  # the recorded change is made; nothing is recorded a second time
    info = read_json(run_dir / "prepared.json")
    (record,) = info["adopted"]
    assert record["reason"] == "new limits and scoring" and set(record["changed"]) == {"check", "scoring"}
    assert info["scoring"] == SCORING + 1
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["profile"]["check"] == check
    worker.adopt(run_dir, "nothing left")
    assert len(read_json(run_dir / "prepared.json")["adopted"]) == 1


# -- end to end, with the real harness -----------------------------------------------------------------------------


def base_probe(run):
    """What `prepare` records of the base model, with the run's stand-in sampler."""
    run.sampler = run.stand_in
    records = [{"step": None, **r} for r in member_module.probe(run, engine_fakes.MODEL, "base")]
    run.sampler = None
    worker.write_jsonl_gz(run.dir / "base" / "probe.jsonl.gz", records)
    worker.write_json(run.dir / "base" / "probe_summary.json", {"time": "t", **episode.summary(records)})


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory, base_model):
    tmp_path = tmp_path_factory.mktemp("real")
    run = engine_fakes.program_run(engine_fakes.real_run_dir(tmp_path), base_model)
    base_probe(run)
    engine_fakes.run_members(run, ["a", "b"])
    return run.dir


def test_a_worker_trains_probes_and_records_on_open_tasks(trained_run):
    statuses = set()
    for m in ("a", "b"):
        d = trained_run / "members" / m
        turns = read_jsonl_gz(d / "episodes" / "step_000000.jsonl.gz")
        assert {r["family"] for r in turns} == {"bin-packing", "makespan"} and {r["role"] for r in turns} == {
            "training"}
        assert [(r["step"], r["position"], r["episode"], r["turn"]) for r in turns] == [
            (0, j, e, t) for j in range(2) for e in range(2) for t in range(TURNS + 1)]
        statuses |= {r["status"] for r in turns if r["turn"] > 0}
        assert any(0.3 < r["reward"] < 1 for r in turns) and any(r["weight"] for r in turns)
        for r in turns:  # the record of a program's runs, and nothing the run directory already holds
            assert (r["program"] is None) == (r["status"] == "no program") and "question" not in r
            assert r["valid"] == (r["status"] == "ok") and len(r["instances"]) == (0 if r["program"] is None else 4)
            assert len(r["practice"]["instances"]) == (0 if r["program"] is None else 2) and r["feedback"]
            assert (r["credit"] is None) == (r["weight"] is None) == (r["turn"] == 0)
        for j in range(2):  # a turn's weight is its credit against the other episode's at the same turn
            for t in range(1, TURNS + 1):
                group = [r for r in turns if (r["position"], r["turn"]) == (j, t)]
                assert sum(r["weight"] for r in group) == pytest.approx(0, abs=1e-12)
                assert group[0]["weight"] == pytest.approx((group[0]["credit"] - group[1]["credit"]) / 2 / 0.5)
        (step,) = read_jsonl(d / "history.jsonl")
        assert set(step["reward_by_family"]) == {"bin-packing", "makespan"} and 0 < step["groups"] <= 2 * TURNS
        # before its first update: the base model; a returned program is valid, the given one if no other
        assert step["check"]["deviation"] == 0 and step["valid"] == 1 and step["check"]["rows"] == 2
        state = read_json(d / "state.json")
        assert state["status"] == "done" and [p["step"] for p in state["probes"]] == [0, 1]
        assert set(state["probes"][-1]["score_by_role"]) == set(state["probes"][-1]["valid_by_role"]) == {
            "training", "selection"}
        probe = read_jsonl_gz(d / "probes" / "step_000001.jsonl.gz")
        assert [r["problem"] for r in episode.returned(probe)] == ["bin-packing/n90-100to700",
                                                                   "blackbox/ellipsoid-d5-b2000"]
    assert statuses >= {"ok", "invalid", "no program"}


def test_the_run_report_reads_phases_once_and_tabulates_every_committed_probe(trained_run, tmp_path, monkeypatch):
    readings = run_report.readings(trained_run, tmp_path)
    assert sorted(readings, key=str) == sorted([("base", None), ("a", 0), ("a", 1), ("b", 0), ("b", 1)], key=str)
    measured = [r for rs in readings.values() for r in rs]
    assert measured  # the probes' valid programs: reference programs, whose phases are known
    for r in measured:
        if r["family"] == "bin-packing":
            assert r["phase"] is False
        else:  # the black box's standard program is a (1+1)-ES, its trivial one returns the centre
            assert (r["phase"], r["effect"]) in ((True, "working"), (False, None))
    monkeypatch.setattr(run_report.phases, "measure", None)  # a second call measures nothing
    assert run_report.readings(trained_run, tmp_path) == readings
    lines = run_report.table(trained_run, readings, run_report.probe_records(trained_run)).splitlines()

    def section(title: str) -> list[str]:  # a table's rows: from two lines below its title to the next blank line
        rest = lines[next(i for i, line in enumerate(lines) if line.startswith(title)) + 2:]
        return rest[:rest.index("")] if "" in rest else rest
    # 1. cost: one stretch per member (its one step), every part timed, every answered turn a row
    for row, member in zip(section("1. Cost"), ("a", "b")):
        cells = row.split()
        assert cells[:2] == [member, "0-0"] and "–" not in cells[2:10]  # (one commit, and no peak on CPU)
        assert int(cells[11]) == 2 * 2 * TURNS >= int(cells[12])  # rows, trained
        assert float(cells[9]) == pytest.approx(sum(map(float, cells[2:9])), abs=0.02)  # the sum of the parts
    # 2. signal: every probe, the change since step 0 paired by problem
    rows = {tuple(r.split()[:2]): r.split()[2:] for r in section("2. Signal")}
    assert list(rows) == [("base", "-"), ("a", "0"), ("a", "1"), ("b", "0"), ("b", "1")]
    probe = {s: read_jsonl_gz(trained_run / "members" / "a" / "probes" / f"step_{s:06d}.jsonl.gz") for s in (0, 1)}
    before, after = (run_report.problem_means(probe[s], "training") for s in (0, 1))
    assert float(rows[("a", "1")][2]) == pytest.approx(sum(after[p] - before[p] for p in before) / len(before),
                                                       abs=1e-3)
    assert rows[("a", "0")][2] == "–" and int(rows[("a", "1")][4]) == len(before)
    # 3. reward holding up: one share per probe; by turn the outcomes of every answer add up to 1
    assert [r.split()[:2] for r in section("3. Reward holding up")] == [list(k) for k in rows]
    by_turn = section("By turn, the share of answers by outcome")
    assert len(by_turn) == 5 * TURNS and all(sum(map(float, r.split()[3:])) == pytest.approx(1, abs=0.02)
                                             for r in by_turn)
    # 4. change: no update saw step 1, the last; at step 0 three probes of the base model (a's, b's and the run's)
    assert any(line.startswith("a          0: 0.0000") for line in lines)
    apart = section("How far the members' probes lie apart")
    assert [r.split()[:2] for r in apart] == [["0", "3"], ["1", "1"]]
    assert "5. Members that failed: none" in lines
    # 6. revisions: per probe, a reading's mean over the answers it applies to, their number in brackets
    revised = {tuple(r.split()[:2]): r for r in section("6. Revisions")}
    assert list(revised) == list(rows)
    answers = refine.revisions(probe[1])
    kept = [x["kept"] for x in answers if x["kept"] is not None]
    assert revised[("a", "1")].split()[4:6] == [f"{sum(kept) / len(kept):.3f}", f"({len(kept)})"]


def test_the_self_test_checks_a_run_s_own_problems(trained_run, capsys, monkeypatch):
    from evotaste.open_tasks import selftest

    monkeypatch.setenv("EVOTASTE_RUNS", str(trained_run.parent))
    # a run's problems are checked whatever role their families have: here only bin-packing is left one
    monkeypatch.setattr(selftest, "families", lambda *role: ["bin-packing"])
    with pytest.raises(SystemExit) as e:
        selftest.main(["--run", trained_run.name, "--steps", "1"])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert [line.split()[0] for line in lines[1:5]] == ["bin-packing/n90-100to700", "blackbox/ellipsoid-d5-b2000",
                                                        "bin-packing/train-0-1", "makespan/train-0-6"]
    assert "4 problems" in lines[-1] and e.value.code == (1 if "FAIL" in out else 0)
    for line in lines[1:5]:  # the trivial program is the scale's anchor, the invalid one scores nothing
        assert line.split()[1] == "0.300" and line.split()[4] == "0.000"
    good = {"trivial": {"reward": 0.3, "valid": True}, "standard": {"reward": 0.7, "valid": True},
            "strong": {"reward": 0.95, "valid": True},
            "invalid": {"reward": 0.0, "valid": False, "instances": [{"status": "invalid"}]}}
    assert selftest.check(good) == []
    assert selftest.check(good | {"standard": {"reward": 0.85, "valid": True}}) == [
        "standard: score 0.850 outside [0.6, 0.8]"]
    late = {"reward": 0.0, "valid": False, "status": "late", "instances": [{"error": "used 2.10 s of CPU time"}]}
    assert len(selftest.check(good | {"strong": late})) == 3  # not valid, out of its band, and out of order
    assert selftest.check(good | {"invalid": {"reward": 0.0, "valid": False, "instances": [{"status": "ok"}]}})
    # a score outside its band is counted with its distance and is no defect; a program that fails is one
    high = good | {"standard": {"reward": 0.85, "valid": True}}
    assert selftest.defects(high) == [] and len(selftest.defects(good | {"strong": late})) == 2
    assert selftest.defects(good | {"trivial": {"reward": 0.45, "valid": True}})  # the scale's anchor is no band
    timed = {"instances": [{"cpu_s": 0.1, "error": None}], "repeat": {"cpu_s": 0.1}}
    problem = {"id": "makespan/x", "family": "makespan", "params": {}}
    for scores, failing, summary in ((high, 0, "1 problems, 0 failing, 1 with a score outside its band (by at most "
                                              "0.050)"),
                                     (good | {"strong": late}, 1, "1 problems, 1 failing, 1 with a score outside its "
                                                                  "band (by at most 0.900)")):
        monkeypatch.setattr(selftest, "references",
                            lambda pairs, scores=scores: [scores | {"strong": scores["strong"] | timed}])
        assert selftest.run([problem]) == failing
        assert capsys.readouterr().out.splitlines()[-1] == summary


def test_the_trajectory_gives_the_lineages_share_of_each_feature_by_step_role_and_learning_rate(tmp_path):
    members = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}, {"id": "c", "seed": 3, "overrides": {"lr": 5e-4}},
               {"id": "d", "seed": 4, "overrides": {"lr": 5e-4}},
               {"id": "w", "seed": 5, "role": "baseline"}]
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", members)

    def reading(problem, role, phase, working=False):
        return {"problem": problem, "family": problem.split("/")[0], "role": role, "phase": phase,
                "effect": "working" if working else ("inert" if phase else None),
                "kinds": ["local search"] if phase else []}

    def probe(habit, step):
        """One valid program per problem: 12 training problems and 6 selection ones. At step 0 nobody improves an
        answer on the training families; at step 2 each member does what its habit says, on every problem."""
        training = [reading(f"t/{k}", "training", step == 2 and habit != "never", step == 2 and habit == "works")
                    for k in range(12)]
        return training + [reading(f"s/{k}", "selection", k % 2 == 0) for k in range(6)]  # by the problem alone

    habits = {"a": "works", "b": "never", "c": "works", "d": "inert", "w": "never"}
    found = {(m, step): probe(h, step) for m, h in habits.items() for step in (0, 2)} | {("base", None): probe("", 0)}
    found[("a", 2)][0] = found[("a", 2)][0] | {"phase": None}  # a reading that does not say: left out

    def answers(habit, step):
        """At step 2, on two turns of each training problem: a revision keeps much of the last program or little,
        as the member's habit says, and the time used depends on the turn alone."""
        return [{"problem": f"t/{k}", "role": "training", "turn": t, "gain": None, "on_counting": None,
                 "recovers": None, "kept": .9 if habit == "works" else .1, "time": .1 * t}
                for k in range(12) for t in (1, 2)] if step == 2 else []
    revised = {(m, step): answers(h, step) for m, h in habits.items() for step in (0, 2)}
    lines = run_report.trajectory(run_dir, found, revised).splitlines()[2:]
    rows = {tuple(line.split()[:2] + [line[16:30].strip(), line[30:55].strip()]): line.split()[-4:] for line in lines}
    # at step 0 nothing varies on the training families; on the selection families the problem alone decides, so
    # nothing is left within problems for lineages to share
    assert {key[:2] for key in rows if key[0] == "0"} == {("0", "selection")}
    assert all(row[2:] == ["nan", "nan"] for key, row in rows.items() if key[1] == "selection")
    assert {key[2] for key in rows} == {"all members", "lr 0.001", "lr 0.0005"}

    def row(*key):
        n, share, icc, p = rows[key]
        return int(n), float(share), float(icc), float(p)
    # a, c and d against b, the baseline apart; one reading of a's left out
    n, share, icc, p = row("2", "training", "all members", "has a phase")
    assert (n, share) == (47, 0.74) and icc > 0.99 and p < 0.01
    n, share, icc, p = row("2", "training", "all members", "has a working phase")
    assert (n, share) == (47, 0.49) and icc > 0.99 and p < 0.01
    n, share, icc, p = row("2", "training", "lr 0.001", "has a phase")  # a against b
    assert (n, share) == (23, 0.48) and icc > 0.97 and p < 0.01
    assert ("2", "training", "lr 0.0005", "has a phase") not in rows  # c and d both have one: nothing varies
    assert row("2", "training", "lr 0.0005", "has a working phase")[:3] == (24, 0.5, 1.0)
    assert ("2", "training", "all members", "kind: local search") in rows
    # a revision's reading is read within a problem's turn: a and c against b and d; the turn alone leaves nothing
    n, share, icc, p = row("2", "training", "all members", "revision: kept")
    assert (n, share) == (96, 0.5) and icc > 0.99 and p < 0.01
    assert rows[("2", "training", "all members", "revision: time")][2:] == ["nan", "nan"]


def test_describe_gives_a_job_the_model_the_horizon_and_each_member_s_progress(tmp_path, capsys):
    import json

    run_dir = engine_fakes.stub_run_dir(tmp_path, "d", [{"id": "a", "seed": 1}, {"id": "b", "seed": 2},
                                                         {"id": "c", "seed": 3}, {"id": "e", "seed": 4}])
    for member, status, step in (("a", "done", 4), ("b", "failed", 2), ("c", "active", 3)):
        write_json(run_dir / "members" / member / "state.json", {"id": member, "seed": 0, "course": {},
                                                                 "status": status, "step": step, "probes": []})
    worker.main(["describe", "d"])
    assert json.loads(capsys.readouterr().out) == {
        "run": "d", "model": "tiny", "steps": 4,
        "members": [{"id": "a", "status": "done", "step": 4}, {"id": "b", "status": "ended", "step": 2},
                    {"id": "c", "status": "to run", "step": 3}, {"id": "e", "status": "to run", "step": 0}]}
