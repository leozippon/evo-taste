"""Open tasks in the engine (evotaste/open_tasks/engine.py): the role split and its refusals, the generated stream
(deterministic, training families in equal shares, never a probe setting), the graded reward with every case that
scores 0, run in the real sandbox, the config's refusals, the reports by role, and a worker that trains, probes and
records on open tasks end to end with a stand-in sampler whose answers are the families' reference programs."""

import collections
import dataclasses
import hashlib
import json
import random
import threading

import pytest

from evotaste import config, member as member_module, worker
from evotaste.analysis import open_run
from evotaste.evaluate import summarize
from evotaste.open_tasks import HeldBack, engine, family, open_families
from evotaste.open_tasks.core import program_text
from evotaste.records import read_jsonl, read_jsonl_gz, write_jsonl_gz
from evotaste.sampler import Sample
from evotaste.tasks import Task
from tests import engine_fakes
from tests.conftest import TINY_PROFILE, make_policy

LIM = {"instances": 4, "time_limit_s": 2, "memory_mb": 1024}


def census_problem(name: str, setting: str, uid: str | None = None) -> dict:
    """A problem at one of the census's settings, with instances of its own (planted or known references only)."""
    return engine.build_problem((uid or f"{name}/{setting}", name, family(name).settings[setting], ("test", setting),
                                 LIM))


def answer(name: str, kind: str) -> str:
    return f"Here it is.\n```python\n{program_text(family(name), kind)}```"


# -- roles ----------------------------------------------------------------------------------------------------------


def test_roles_are_the_seeded_draw_and_held_back_families_have_none(tmp_path, monkeypatch):
    r = engine.roles()
    assert sorted(r) == sorted(open_families())
    assert sorted(f for f, x in r.items() if x == "selection") == engine.draw_roles(open_families(), 20261129, 3)
    assert len(engine.training_families()) == 5
    for held in ("colouring", "cvrp", "strip-packing", "tsp"):
        assert held not in r
        with pytest.raises(HeldBack):
            engine.task({"id": f"{held}/x", "family": held, "question": "q"})
    with pytest.raises(ValueError, match="not a training family"):
        engine.draw_setting("knapsack", random.Random(0))  # a selection family
    with pytest.raises(ValueError, match="not a training family"):
        engine.draw_setting("tsp", random.Random(0))
    tampered = tmp_path / "roles.yaml"  # a record that is not the draw is refused
    tampered.write_text(engine.ROLES_FILE.read_text().replace("training: [bin-packing,", "training: [blackbox,"))
    monkeypatch.setattr(engine, "ROLES_FILE", tampered)
    engine.roles.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="not the seeded draw"):
            engine.roles()
    finally:
        monkeypatch.undo()
        engine.roles.cache_clear()


# -- the stream -----------------------------------------------------------------------------------------------------


def test_the_stream_is_deterministic_in_equal_family_shares_and_never_draws_a_probe_setting(monkeypatch):
    jobs = [engine.stream_jobs(7, step, 32, LIM) for step in range(5)]
    assert jobs == [engine.stream_jobs(7, step, 32, LIM) for step in range(5)]  # a pure function of seed and step
    assert engine.stream_jobs(8, 0, 32, LIM) != jobs[0]
    shares = collections.Counter(j[1] for step in jobs for j in step)
    assert shares == {name: 32 for name in engine.training_families()}  # equal over every five steps
    for step in jobs:
        per_step = collections.Counter(j[1] for j in step).values()
        assert max(per_step) - min(per_step) <= 1
    for name in engine.training_families():  # many draws, none of them a census setting
        rng = random.Random(name)
        assert all(engine.draw_setting(name, rng) not in family(name).settings.values() for _ in range(2000))
    census = next(iter(family("makespan").settings.values()))
    draws = iter([census, census, {**census, "machines": census["machines"] + 1}])
    monkeypatch.setitem(engine.DRAWS, "makespan", lambda rng: dict(next(draws)))
    assert engine.draw_setting("makespan", random.Random(0)) == {**census, "machines": census["machines"] + 1}


def test_a_stream_step_is_built_once_and_refused_when_it_is_not_this_code_s(tmp_path):
    engine.build_stream(tmp_path, 7, range(1), 2, LIM, workers=1)  # bin-packing and makespan: planted references
    stream = engine.Stream(tmp_path, 7, 2, LIM)
    tasks = stream.train_batch(0, 2)
    assert [(t.family, t.domain, t.kind) for t in tasks] == [("bin-packing", "training", "open-task"),
                                                             ("makespan", "training", "open-task")]
    assert all(len(t.gold["instances"]) == 4 and t.gold["time_limit_s"] == 2 for t in tasks)
    with pytest.raises(ValueError):
        stream.train_batch(0, 3)
    with pytest.raises(RuntimeError, match="missing"):
        stream.train_batch(1, 2)
    with pytest.raises(RuntimeError, match="not the stream"):
        engine.Stream(tmp_path, 8, 2, LIM).train_batch(0, 2)


# -- the reward -----------------------------------------------------------------------------------------------------

CRASH = "```python\ndef pack(sizes, capacity, seed):\n    raise ValueError('no')\n```"
LATE = "```python\ndef pack(sizes, capacity, seed):\n    while True:\n        pass\n```"
INVALID = "```python\ndef pack(sizes, capacity, seed):\n    return [0] * len(sizes)\n```"  # every item in one bin
NONDETERMINISTIC = ("```python\nimport os\n\ndef pack(sizes, capacity, seed):\n    order = list(range(len(sizes)))\n"
                    "    k = os.urandom(1)[0] % len(sizes)\n    return order[k:] + order[:k]\n```")


def test_the_reward_is_the_mean_instance_score_and_every_failure_scores_zero():
    t = engine.task(census_problem("bin-packing", "n90-100to700"))
    jobs = [(t, answer("bin-packing", "standard"), "stop"), (t, answer("bin-packing", "trivial"), "stop"),
            (t, answer("bin-packing", "standard"), "length"), (t, "I would pack greedily.", "stop"),
            (t, CRASH, "stop"), (t, LATE, "stop"), (t, INVALID, "stop"), (t, NONDETERMINISTIC, "stop")]
    scores = member_module.score_many(jobs)
    statuses = [s.assessment["status"] for s in scores]
    assert statuses == ["ok", "ok", "cut off", "no program", "crash", "late", "invalid", "nondeterministic"]
    standard, trivial = scores[0], scores[1]
    assert standard.reward == pytest.approx(sum(x["score"] for x in standard.assessment["instances"]) / 4)
    assert 0.6 <= standard.reward <= 0.8 and trivial.reward == pytest.approx(0.3)
    assert standard.correct_any and standard.complied and not standard.truncated and standard.error is None
    assert standard.extracted == program_text(family("bin-packing"), "standard")
    for s in scores[2:]:
        assert s.reward == 0.0 and not s.correct_any and s.error is not None
    assert [s.complied for s in scores[2:]] == [False, False, True, True, True, True]
    assert scores[2].truncated and scores[2].assessment["instances"] == []  # a cut-off answer is not run
    nondet = scores[7].assessment
    assert nondet["reproducible"] is False and all(x["status"] == "ok" for x in nondet["instances"])


def test_records_carry_the_assessment_of_open_tasks_only():
    t = engine.task(census_problem("bin-packing", "n90-100to700"))
    sample = Sample(answer("bin-packing", "trivial"), [1, 2], "stop", [-0.1, -0.2])
    open_record = member_module.response_records([(t, sample)])[0]
    assert open_record["assessment"]["status"] == "ok"
    assert open_record["extracted"] == program_text(family("bin-packing"), "trivial")
    plain = engine_fakes.score_many([(None, "2 3", "stop")])[0]
    other = member_module._record(engine_fakes.task("x", 0), sample, plain, False)
    assert "assessment" not in other


# -- config and reports ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, refused", [
    ({"strata": {"path": "s.tsv", "sha256": "0" * 64}}, "no strata"),
    ({"seeding": {"method": "opcd"}}, "seeding"),
    ({"amplification": {"steps": 2, "prompts": 4, "taste": {"strength": 0.25}}}, "taste"),
    ({"amplification": {"steps": 2, "prompts": 4, "revisit": {"share": 0.25, "source": "own"}}}, "revisit"),
    ({"amplification": {"steps": 2, "prompts": 4, "self_imitation": 0.1}}, "self_imitation"),
    ({"members": [{"id": "a", "seed": 1, "overrides": {"amplification": {"prompts": 8}}}]}, "the run's 4 problems"),
])
def test_an_open_task_run_refuses_what_assumes_binary_rewards_or_strata(change, refused):
    data = {"name": "o", "model": engine_fakes.MODEL, "seed": 0, "contexts": "configs/contexts-placebo.yaml",
            "open_tasks": {"problems": "p.jsonl.gz", "sha256": "0" * 64}, "seeding": {"method": "none"},
            "amplification": {"steps": 2, "prompts": 4}, "members": [{"id": "a", "seed": 1}]}
    config.parse({**data, "profile": TINY_PROFILE}, [])  # the plain open-task run is accepted
    with pytest.raises(ValueError, match=refused):
        config.parse({**data, **change, "profile": TINY_PROFILE}, [])


def test_reports_give_the_mean_score_and_the_share_of_valid_programs_by_role():
    def rec(fam, role, reward, valid, sample=0):
        return {"uid": f"{fam}/s", "family": fam, "domain": role, "kind": "open-task", "wrapper": "code",
                "reward": reward, "correct_any": valid, "complied": True, "truncated": False, "completion_tokens": 9,
                "adapter": "base", "adapter_sha256": None, "sample": sample}
    records = [rec("makespan", "training", 0.7, True), rec("set-cover", "training", 0.0, False),
               rec("knapsack", "selection", 0.5, True)]
    summary = member_module.summarize_probe(records)
    assert summary["by_domain"] == {"selection": 0.5, "training": 0.35}
    assert summary["valid_by_domain"] == {"selection": 1.0, "training": 0.5}
    tasks = [Task(r["uid"], r["family"], r["domain"], "open-task", "q", None) for r in records]
    out = summarize(records, tasks, 1)["base"]
    assert out["score"] == pytest.approx(0.4) and out["valid_by_domain"] == {"selection": 1.0, "training": 0.5}


# -- end to end -----------------------------------------------------------------------------------------------------


class OpenRun(engine_fakes.FakeRun):
    """The stand-in run with the real open-task stream and probe set."""

    def __init__(self, run_dir):
        super().__init__(run_dir)
        lim = engine.limits(engine.problems_manifest(self.cfg.open_tasks.problems))
        self.streams = engine.Stream(self.dir, self.cfg.seed, self.cfg.amplification.prompts, lim)
        self.probe_tasks = engine.probe_tasks(self.cfg.open_tasks.problems, self.cfg.open_tasks.sha256)


class ProgramSampler(engine_fakes.FakeSampler):
    """Token ids and log-probabilities as the stand-in sampler draws them; the text is a reference program of the
    prompt's family, by the sample's seed (standard, trivial, invalid, or no program)."""

    def __init__(self, policy, root, family_of):
        super().__init__(policy, root)
        self.family_of, self.calls, self.fail_at, self.threads = family_of, 0, None, set()

    def generate(self, requests):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("killed")
        if threading.current_thread() is not threading.main_thread():
            self.threads.add(threading.current_thread())
        out = super().generate(requests)
        for r, group in zip(requests, out):
            name = self.family_of[tuple(r.prompt)]
            for k, s in enumerate(group):
                kind = ["standard", "trivial", "invalid", None][(r.seed + k) % 4]
                text = answer(name, kind) if kind else "No program."
                group[k] = dataclasses.replace(s, text=text, finish_reason="stop")
        return out


def open_run_dir(tmp_path, cards: int = 1):
    """A two-member open-task run of one step, probed at steps 0 and 1, with a probe set of two problems (a training
    family's and a selection family's) and its stream built; the tiny model's profile on `cards` cards."""
    problems = [census_problem("bin-packing", "n90-100to700"), census_problem("blackbox", next(
        iter(family("blackbox").settings)))]
    store = tmp_path / "problems"
    write_jsonl_gz(store / "chunk-00000.jsonl.gz", [{k: v for k, v in p.items() if k not in ("time_limit_s",
                                                                                               "memory_mb")}
                                                    for p in problems])
    (store / "manifest.json").write_text(json.dumps({"config": LIM}))
    sha = hashlib.sha256((store / "chunk-00000.jsonl.gz").read_bytes()).hexdigest()
    run_dir = engine_fakes.write_run(tmp_path, {
        "name": "open", "profile": {**TINY_PROFILE, "cards": cards}, "seeding": {"method": "none"},
        "culling": {"enabled": False},
        "open_tasks": {"problems": str(store / "chunk-00000.jsonl.gz"), "sha256": sha},
        "amplification": {"steps": 1, "prompts": 2, "rollouts": 4, "max_tokens": 12, "lr": 1e-3,
                          "length": {"free": 6, "slope": 0.25}},
        "probes": {"every": 1, "max_tokens": 12}, "trainer": {"check_tokens": 20, "check_rollouts": 4},
        "members": [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}]})
    engine.build_stream(run_dir, 0, range(1), 2, LIM, workers=1)
    return run_dir


def program_run(run_dir, base_model, shm) -> OpenRun:
    run = OpenRun(run_dir)
    run.policy = make_policy(base_model)
    family_of = {tuple(run.prompt(t.question)): t.family for t in run.probe_tasks + run.streams.train_batch(0, 2)}
    run.sampler = ProgramSampler(make_policy(base_model), shm, family_of)
    return run


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory, base_model):
    tmp_path = tmp_path_factory.mktemp("open")
    run = program_run(open_run_dir(tmp_path), base_model, tmp_path / "shm")
    worker.base_probe(run, run.sampler)
    worker.advance(run, ["a", "b"])
    return run.dir


def test_a_worker_trains_probes_and_records_on_open_tasks(trained_run):
    run_dir = trained_run
    for m in ("a", "b"):
        d = run_dir / "members" / m
        rollouts = read_jsonl_gz(d / "rollouts" / "step_000000.jsonl.gz")
        assert {r["family"] for r in rollouts} == {"bin-packing", "makespan"}
        assert {r["assessment"]["status"] for r in rollouts} >= {"ok", "invalid", "no program"}
        assert any(0.3 < r["reward"] < 1 for r in rollouts) and any(r["weight"] != 0 for r in rollouts)
        (amp,) = [h for h in read_jsonl(d / "history.jsonl") if h["phase"] == "amp"]
        assert set(amp["reward_by_family"]) == {"bin-packing", "makespan"} and amp["groups"] == 2
        probes = read_jsonl(d / "probes.jsonl")
        assert [p["step"] for p in probes] == [0, 1]
        assert set(probes[-1]["by_domain"]) == set(probes[-1]["valid_by_domain"]) == {"training", "selection"}


def test_the_run_report_reads_phases_once_and_tabulates_every_committed_probe(trained_run, tmp_path, monkeypatch):
    readings = open_run.phase_records(trained_run, tmp_path, workers=2)
    assert sorted(readings, key=str) == sorted([("base", None), ("a", 0), ("a", 1), ("b", 0), ("b", 1)], key=str)
    measured = [r for rs in readings.values() for r in rs]
    assert measured  # the probes' valid programs: reference programs, whose phases are known
    for r in measured:
        if r["family"] == "bin-packing":
            assert r["phase"] is False
        else:  # the black box's standard program is a (1+1)-ES, its trivial one returns the centre
            assert (r["phase"], r["effect"]) in ((True, "working"), (False, None))
    monkeypatch.setattr("evotaste.open_tasks.phases.Instrument", None)  # a second call measures nothing
    assert open_run.phase_records(trained_run, tmp_path, workers=2) == readings
    text = open_run.table(trained_run, readings)
    lines = text.splitlines()
    assert [line.split()[:2] for line in lines[1:6]] == [["base", "-"], ["a", "0"], ["a", "1"], ["b", "0"], ["b", "1"]]
    assert lines[2].split()[10] == "0.0000" and lines[3].split()[10] == "–"  # step 1 is the last: no update measured it
    statuses = lines[lines.index("Probe attempts by status:") + 2:][:10]
    assert [line.split()[:3] for line in statuses[:2]] == [["base", "-", "training"], ["base", "-", "selection"]]
    for line in statuses:  # every probe attempt has exactly one status: the counts add up to n
        n, *counts = map(int, line.split()[3:])
        assert n == 1 and sum(counts) == n


def test_a_two_card_worker_resumed_scores_open_tasks_in_its_sampler_thread_and_probes_after(tmp_path, base_model):
    """The overlapped pipeline on open tasks, as a resumed two-card worker meets it: its first scoring starts the
    harness's sandbox pool from the sampler thread, and the probe after the drain scores in the main thread."""
    run_dir = open_run_dir(tmp_path, cards=2)
    first = program_run(run_dir, base_model, tmp_path / "shm1")
    worker.base_probe(first, first.sampler)
    first.sampler.fail_at = first.sampler.calls + 2  # after the members' step-0 probes, at the first rollouts
    with pytest.raises(RuntimeError, match="killed"):
        worker.advance(first, ["a", "b"], overlap=True)
    for runner in engine._RUNNERS.values():  # a new process: no sandbox pool yet
        runner.close()
    engine._RUNNERS.clear()
    resumed = program_run(run_dir, base_model, tmp_path / "shm2")
    worker.advance(resumed, ["a", "b"], overlap=True)
    assert len(resumed.sampler.threads) == 1
    for m in ("a", "b"):
        d = run_dir / "members" / m
        rollouts = read_jsonl_gz(d / "rollouts" / "step_000000.jsonl.gz")
        assert any(0.3 < r["reward"] < 1 for r in rollouts) and any(r["weight"] != 0 for r in rollouts)
        (amp,) = [h for h in read_jsonl(d / "history.jsonl") if h["phase"] == "amp"]
        assert "deviation" in amp["check"]
        assert [p["step"] for p in read_jsonl(d / "probes.jsonl")] == [0, 1]
