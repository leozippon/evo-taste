"""The worker's commands: `prepare` (the frozen config, the run's problems, the base model's probe), `adopt` (a
recorded move to a later profile or scoring version), where a worker puts its server and trainer, and a run end to end
with the real harness in the real sandbox: a stand-in sampler answers with the families' reference programs."""

import contextlib

import pytest
import yaml

from evotaste import member as member_module, worker
from evotaste.method import run_report
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import SCORING
from evotaste.records import read_json, read_jsonl, read_jsonl_gz, write_json
from tests import engine_fakes
from tests.conftest import TINY_PROFILE, make_policy

CONFIG = {"name": "r", "model": "tiny", "seed": 3, "fixed_seed": 5,
          "training": {"steps": 2, "problems": 2, "rollouts": 4, "max_tokens": 12, "lr": 1e-3, "length": {"free": 6}},
          "probes": {"every": 1, "max_tokens": 12},
          "members": [{"id": "a", "seed": 1}, {"id": "b", "seed": 2, "role": "baseline", "overrides": {"rollouts": 8}}]}


@pytest.fixture
def workdir(tmp_path, monkeypatch, base_model):
    """A repository root with a models file, a run config, and stand-ins for the tokenizer, the problem builder (two
    fixed problems; problems that only the stub scorer can score), the scorer and the server."""
    monkeypatch.chdir(tmp_path)
    for cached in (problems.fixed, problems.probe, problems.stream):  # keyed by the relative path runs/r
        cached.cache_clear()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "models.yaml").write_text(yaml.safe_dump({"tiny": TINY_PROFILE}))
    (tmp_path / "configs" / "run").mkdir()
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump(CONFIG, sort_keys=False))
    monkeypatch.setattr(worker, "Run", engine_fakes.FakeRun)
    monkeypatch.setattr(worker, "revision", lambda name: "rev")
    monkeypatch.setattr(problems, "fixed_jobs", lambda seed: problems.stream_jobs(seed, 0, 2))
    monkeypatch.setattr(problems, "build", lambda jobs, **how: (engine_fakes.stub_problem(j[0], j[1]) for j in jobs))
    monkeypatch.setattr(member_module, "score_attempts", engine_fakes.stub_scores)
    served = []

    @contextlib.contextmanager
    def serving(server, name, meanwhile=lambda: None):
        served.append(name)
        yield engine_fakes.FakeSampler(make_policy(base_model), tmp_path / "shm")
    monkeypatch.setattr(worker, "serving", serving)
    monkeypatch.setattr(worker, "run_server", lambda run, overrides, label, gpu=None: None)
    return tmp_path, served


def test_prepare_freezes_the_config_builds_the_problems_and_probes_the_base_model(workdir, monkeypatch):
    tmp_path, served = workdir
    worker.prepare("r", {})
    run_dir = tmp_path / "runs" / "r"
    frozen = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert frozen == {**CONFIG, "profile": TINY_PROFILE}  # the config with its model's profile written into it
    assert read_json(run_dir / "prepared.json") | {"time": 0} == {"time": 0, "revision": "rev", "scoring": SCORING}
    assert len(problems.fixed(run_dir)) == 2
    # the stream: every step of the course, the same problems for every member
    assert sorted(p.name for p in (run_dir / "problems" / "stream").iterdir()) == ["step_000000.jsonl.gz",
                                                                                   "step_000001.jsonl.gz"]
    assert len(problems.stream(run_dir, 1)) == 2
    base = read_jsonl_gz(run_dir / "base" / "probe.jsonl.gz")
    assert [r["problem"] for r in base] == [p["id"] for p in problems.fixed(run_dir)] and base[0]["step"] is None
    assert read_json(run_dir / "base" / "probe_summary.json")["n"] == 2 and served == ["r"]

    # again: nothing is built or generated twice, and what the run was prepared with stays
    files = {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    monkeypatch.setattr(problems, "build", lambda jobs, **how: pytest.fail("built again"))
    worker.prepare("r", {})
    assert served == ["r"] and files == {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump({**CONFIG, "seed": 4}))
    with pytest.raises(SystemExit, match="exists with a different config"):
        worker.prepare("r", {})
    (tmp_path / "configs" / "run" / "r.yaml").write_text(yaml.safe_dump({**CONFIG, "name": "other", "profile": TINY_PROFILE}))
    with pytest.raises(SystemExit, match="the profile comes from"):
        worker.prepare("r", {})
    assert not (tmp_path / "runs" / "other").exists()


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
        worker.run_worker(tmp_path / "runs" / "r", ["a"], 1, {}, False)
    monkeypatch.setattr(problems, "write_jsonl_gz", real_write)
    built.clear()
    worker.prepare("r", {})
    assert [b.split("/")[1] for b in built] == ["train-1-0", "train-1-1"]  # only what was missing
    assert (tmp_path / "runs" / "r" / "base" / "probe_summary.json").exists()


def test_probes_use_a_recorded_choice_of_fixed_settings_and_evaluation_uses_them_all(workdir, base_model,
                                                                                    monkeypatch):
    tmp_path, _ = workdir
    families = ("makespan", "set-cover", "knapsack")  # four fixed settings of each
    monkeypatch.setattr(problems, "fixed_jobs", lambda seed: [(f"{f}/s{i}", f, f"s{i}", {}, "t", ()) for f in families
                                                              for i in range(4)])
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
    # the base model and every member answer exactly these, at every probe step; the failure rule compares like
    assert [r["problem"] for r in read_jsonl_gz(run_dir / "base" / "probe.jsonl.gz")] == chosen
    assert read_json(run_dir / "base" / "probe_summary.json")["n"] == 6
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    for m in ("a", "b"):
        for step in (0, 1, 2):
            probe = read_jsonl_gz(run_dir / "members" / m / "probes" / f"step_{step:06d}.jsonl.gz")
            assert [r["problem"] for r in probe] == chosen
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
    with pytest.raises(ValueError, match="probes.settings is 5, but makespan has 4 fixed problems"):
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
    with pytest.raises(RuntimeError, match="built to step 1 only; build it further with `python -m evotaste.worker "
                                           "stream`"):
        engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    # it stopped at the step it could not make, with the one before committed: nothing skipped, nothing waited for
    assert [read_json(run_dir / "members" / m / "state.json")["step"] for m in ("a", "b")] == [1, 1]
    with pytest.raises(SystemExit, match="the run has 2 steps; 3 asked for"):
        worker.build_stream(engine_fakes.FakeRun(run_dir), 3, 2)
    worker.build_stream(engine_fakes.FakeRun(run_dir), None, 2)  # `worker stream`: the rest, beside a run or not
    assert problems.built(run_dir) == 2
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"])
    assert [read_json(run_dir / "members" / m / "state.json")["status"] for m in ("a", "b")] == ["done", "done"]


def test_adopt_records_a_move_to_later_limits_or_scoring_and_refuses_any_other_change(workdir, monkeypatch):
    tmp_path, _ = workdir
    worker.prepare("r", {})
    run_dir, models = tmp_path / "runs" / "r", tmp_path / "configs" / "models.yaml"
    worker.adopt(run_dir, "nothing changed")
    assert "adopted" not in read_json(run_dir / "prepared.json")

    check = {**TINY_PROFILE["check"], "seq_abs_per_token_per_deviation": 0.025}
    models.write_text(yaml.safe_dump({"tiny": {**TINY_PROFILE, "check": check, "token_budget": 4096}}))
    with pytest.raises(SystemExit, match="exists with a different config, or another profile"):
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


def test_a_worker_checkpoints_every_step_unless_told_otherwise(workdir, monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "run_worker", lambda *args: calls.append(args))
    monkeypatch.setattr(worker, "setup_logging", lambda *args: None)
    worker.main(["run", "r", "--members", "a,b"])
    worker.main(["run", "r", "--members", "a,b", "--checkpoint-every", "5"])
    assert [c[1:3] for c in calls] == [(["a", "b"], 1), (["a", "b"], 5)]
    with pytest.raises(SystemExit, match="at least 1"):
        worker.main(["run", "r", "--members", "a", "--checkpoint-every", "0"])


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


def test_a_worker_places_server_and_trainer_as_its_profile_says(monkeypatch):
    one = worker.config.parse_profile(TINY_PROFILE, "p")
    two = worker.config.parse_profile({**TINY_PROFILE, "cards": 2}, "p")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert worker.placement(one, "m") == ("3", "cuda")
    with pytest.raises(SystemExit, match="two cards"):
        worker.placement(two, "m")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,7")
    assert worker.placement(two, "m") == ("2", "cuda:1")  # the server on the first, the trainer on the second
    with pytest.raises(SystemExit, match="one card"):
        worker.placement(one, "m")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with pytest.raises(SystemExit):
        worker.placement(one, "m")


def test_two_workers_cannot_advance_one_member(tmp_path):
    run = engine_fakes.FakeRun(engine_fakes.stub_run_dir(tmp_path, "r", [{"id": "a", "seed": 1},
                                                                         {"id": "b", "seed": 2}]))
    held = worker.lock_members(run, ["a"])
    with pytest.raises(SystemExit, match="member a is being advanced by another worker"):
        worker.lock_members(run, ["b", "a"])
    for f in held:
        f.close()
    with pytest.raises(KeyError):
        worker.lock_members(run, ["nobody"])


# -- end to end, with the real harness -----------------------------------------------------------------------------


def base_probe(run):
    """What `prepare` records of the base model, with the run's stand-in sampler."""
    samples = run.sampler.generate(member_module.probe_requests(engine_fakes.MODEL, run, "base"))
    records = [{"step": None, **r} for r in member_module.attempt_records(
        [(p, g[0]) for p, g in zip(run.fixed, samples)])]
    worker.write_jsonl_gz(run.dir / "base" / "probe.jsonl.gz", records)
    worker.write_json(run.dir / "base" / "probe_summary.json", {"time": "t", **member_module.summarize(records)})


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory, base_model):
    tmp_path = tmp_path_factory.mktemp("real")
    run = engine_fakes.program_run(engine_fakes.real_run_dir(tmp_path), base_model, tmp_path / "shm")
    base_probe(run)
    worker.advance(run, ["a", "b"])
    return run.dir


def test_a_worker_trains_probes_and_records_on_open_tasks(trained_run):
    for m in ("a", "b"):
        d = trained_run / "members" / m
        rollouts = read_jsonl_gz(d / "rollouts" / "step_000000.jsonl.gz")
        assert {r["family"] for r in rollouts} == {"bin-packing", "makespan"} and {r["role"] for r in rollouts} == {
            "training"}
        assert {r["status"] for r in rollouts} >= {"ok", "invalid", "no program"}
        assert [(r["position"], r["attempt"]) for r in rollouts] == [(j, k) for j in range(2) for k in range(4)]
        assert any(0.3 < r["reward"] < 1 for r in rollouts) and any(r["weight"] != 0 for r in rollouts)
        for r in rollouts:  # the record of a program's runs, and nothing the run directory already holds
            assert (r["program"] is None) == (r["status"] == "no program") and "question" not in r
            assert r["valid"] == (r["status"] == "ok") and len(r["instances"]) == (0 if r["program"] is None else 4)
        (step,) = read_jsonl(d / "history.jsonl")
        assert set(step["reward_by_family"]) == {"bin-packing", "makespan"} and step["groups"] == 2
        assert step["check"]["deviation"] == 0 and 0 < step["valid"] < 1  # before its first update: the base model
        state = read_json(d / "state.json")
        assert state["status"] == "done" and [p["step"] for p in state["probes"]] == [0, 1]
        assert set(state["probes"][-1]["score_by_role"]) == set(state["probes"][-1]["valid_by_role"]) == {
            "training", "selection"}
        probe = read_jsonl_gz(d / "probes" / "step_000001.jsonl.gz")
        assert [r["problem"] for r in probe] == ["bin-packing/n90-100to700", "blackbox/ellipsoid-d5-b2000"]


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
    text = run_report.table(trained_run, readings)
    lines = text.splitlines()
    assert [line.split()[:2] for line in lines[1:6]] == [["base", "-"], ["a", "0"], ["a", "1"], ["b", "0"], ["b", "1"]]
    assert lines[2].split()[10] == "0.0000" and lines[3].split()[10] == "–"  # step 1 is the last: no update saw it
    statuses = lines[lines.index("Probe attempts by status:") + 2:][:10]
    assert [line.split()[:3] for line in statuses[:2]] == [["base", "-", "training"], ["base", "-", "selection"]]
    for line in statuses:  # every probe attempt has exactly one status: the counts add up to n
        n, *counts, flagged = map(int, line.split()[3:])
        assert n == 1 and sum(counts) == n and flagged == 0  # and no reference program shows introspection
    assert "Members that failed: none" in lines


def test_a_two_card_worker_resumed_scores_in_its_sampler_thread_and_probes_after(tmp_path, base_model):
    """The overlapped pipeline with the real harness, as a resumed two-card worker meets it: its first scoring runs
    in the sampler thread, and the probe after the drain scores in the main thread."""
    run_dir = engine_fakes.real_run_dir(tmp_path, cards=2)
    first = engine_fakes.program_run(run_dir, base_model, tmp_path / "shm1")
    base_probe(first)
    calls, generate = [], first.sampler.generate

    def killed_at_the_first_rollouts(requests):
        calls.append(1)
        if len(calls) == 3:  # after the base probe and the members' step-0 probes
            raise RuntimeError("killed")
        return generate(requests)
    first.sampler.generate = killed_at_the_first_rollouts
    with pytest.raises(RuntimeError, match="killed"):
        worker.advance(first, ["a", "b"], overlap=True)
    resumed = engine_fakes.program_run(run_dir, base_model, tmp_path / "shm2")
    worker.advance(resumed, ["a", "b"], overlap=True)
    for m in ("a", "b"):
        d = run_dir / "members" / m
        rollouts = read_jsonl_gz(d / "rollouts" / "step_000000.jsonl.gz")
        assert any(0.3 < r["reward"] < 1 for r in rollouts) and any(r["weight"] != 0 for r in rollouts)
        assert [p["step"] for p in read_json(d / "state.json")["probes"]] == [0, 1]


def test_the_self_test_checks_a_run_s_own_problems(trained_run, capsys, monkeypatch):
    from evotaste.open_tasks import selftest

    monkeypatch.setenv("EVOTASTE_RUNS", str(trained_run.parent))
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


def test_the_trajectory_gives_the_lineages_share_of_each_feature_by_step_role_and_learning_rate(tmp_path):
    members = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}, {"id": "c", "seed": 3, "overrides": {"lr": 5e-4}},
               {"id": "d", "seed": 4, "overrides": {"lr": 5e-4}},
               {"id": "w", "seed": 5, "role": "baseline", "overrides": {"rollouts": 8}}]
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
    lines = run_report.trajectory(run_dir, found).splitlines()[2:]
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


def test_describe_gives_a_job_the_model_the_horizon_and_each_member_s_progress(tmp_path, capsys):
    import json

    run_dir = engine_fakes.stub_run_dir(tmp_path, "d", [{"id": "a", "seed": 1}, {"id": "b", "seed": 2},
                                                         {"id": "c", "seed": 3}, {"id": "e", "seed": 4}])
    for member, status, step in (("a", "done", 4), ("b", "failed", 2), ("c", "active", 3)):
        write_json(run_dir / "members" / member / "state.json", {"id": member, "seed": 0, "status": status,
                                                                 "step": step, "probes": [], "failure": None})
    worker.main(["describe", "d"])
    assert json.loads(capsys.readouterr().out) == {
        "run": "d", "model": "tiny", "steps": 4,
        "members": [{"id": "a", "status": "done", "step": 4}, {"id": "b", "status": "ended", "step": 2},
                    {"id": "c", "status": "to run", "step": 3}, {"id": "e", "status": "to run", "step": 0}]}
