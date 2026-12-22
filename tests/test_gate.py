"""The usability gate (evotaste.gate): its measures on hand-made episodes, and a census run end to end with stand-ins
for the tokenizer, the problem builder, the scorer and the server: prepared on CPU, played by the evaluation stage with
the base model alone in two shards, reported twice to the same bytes, and refused on a family that became blind."""

import contextlib
import math

import pytest
import yaml

from evotaste import episode, evaluate, gate, open_tasks, worker
from evotaste.open_tasks import problems
from tests import engine_fakes
from tests.conftest import TINY_PROFILE, make_policy


def played(family: str, problem: str, e: int, rewards: list[float], counts: int) -> list[dict]:
    """The turn records of one episode: turn 0 the given program, then the turns' hidden rewards, the last record
    naming the turn whose program counts. Every `valid` flag is False: the gate's validity is a reward above 0."""
    return [{"family": family, "problem": problem, "episode": e, "turn": t, "reward": x, "valid": False,
             "counts": counts if t == len(rewards) - 1 else 0} for t, x in enumerate(rewards)]


def test_the_measures_follow_their_definitions():
    records = [
        # f: one episode returns the given program, one a later program that scores no better (0.31): both at the
        # given program, one of them at turn 0; one episode at 0.98, at the top
        *played("f", "p", 0, [0.3, 0.5, 0.5, 0, 0], 0), *played("f", "p", 1, [0.3, 0.52, 0.31, 0.6, 0], 2),
        *played("f", "q", 0, [0.3, 0.9, 0.9, 0.9249, 0], 1), *played("f", "q", 1, [0.3, 0.98, 0.98, 0.96, 0], 1),
        # g: spread wide, no episode at the given program or the top
        *played("g", "p", 0, [0.3, 0.5, 0, 0, 0], 1), *played("g", "p", 1, [0.3, 0.7, 0, 0, 0], 1),
        *played("g", "q", 0, [0.3, 0.4, 0, 0, 0], 1), *played("g", "q", 1, [0.3, 0.8, 0, 0, 0], 1),
        # h: no valid program at all
        *(r for e in range(2) for r in played("h", "p", e, [0.3, 0, 0, 0, 0], 0))]
    m = gate.measures(records)
    assert list(m) == ["f", "g", "h"]
    f = m["f"]
    assert (f["at_given"], f["turn_0"], f["top"], f["no_valid_result"]) == (0.5, 0.25, 0.25, 5 / 16)
    # one pooled deviation over the scores less their problem's mean (0.305 and 0.94), divisor N - 1 = 3: not the mean
    # of the two problems' deviations (0.032), nor N - 2 in the divisor (0.040)
    assert f["spread"] == pytest.approx(math.sqrt((2 * 0.005 ** 2 + 2 * 0.04 ** 2) / 3)) == pytest.approx(0.0329, 1e-3)
    # p's valid programs: 0.5, 0.5, 0.52, 0.31, 0.6, most common 0.5, three within 0.02. q's: 0.9, 0.9, 0.9249, 0.98,
    # 0.98, 0.96: 0.9 and 0.98 tie and the lowest is taken, and 0.9249 (rounded 0.92) is not within 0.02 of 0.9: two.
    # The given program is no program of the family's.
    assert f["flat"] == 5 / 11
    assert f["pass"] is False  # its spread is below 0.05
    g = m["g"]
    assert (g["at_given"], g["top"], g["flat"], g["pass"]) == (0, 0, 0.5, True) and g["spread"] > gate.SPREAD_MIN
    assert m["h"] == {"at_given": 1, "turn_0": 1, "top": 0, "spread": 0, "flat": None, "no_valid_result": 1, "pass": False}


SERVED = {k: TINY_PROFILE[k] for k in ("thinking_switch", "server_args", "server")}  # a model that is only served
LATE = open_tasks.draw_pool()[0]  # a family without a role until the draw
CENSUS = {"name": "g", "model": engine_fakes.MODEL, "fixed_seed": 5, "episode": engine_fakes.EPISODE,
          "census": {"families": ["makespan", "knapsack", LATE], "settings": gate.PROBLEMS}}


@pytest.fixture
def census(tmp_path, monkeypatch, base_model):
    """A repository root with a served-only profile and the census run g; problems only the stub scorer can score, and
    a stand-in server whose samplers the fixture lists."""
    monkeypatch.chdir(tmp_path)
    problems._fixed.cache_clear()  # keyed by the relative path runs/g
    (tmp_path / "configs" / "run").mkdir(parents=True)
    (tmp_path / "configs" / "models.yaml").write_text(yaml.safe_dump({engine_fakes.MODEL: SERVED}))
    (tmp_path / "configs" / "run" / "g.yaml").write_text(yaml.safe_dump(CENSUS, sort_keys=False))
    (tmp_path / "models" / engine_fakes.MODEL).mkdir(parents=True)
    (tmp_path / "models" / engine_fakes.MODEL / "config.json").write_text("{}")
    monkeypatch.setattr(problems, "build", lambda jobs, **how: (engine_fakes.stub_problem(j[0], j[1]) for j in jobs))
    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)
    for module in (worker, evaluate):
        monkeypatch.setattr(module, "Run", engine_fakes.FakeRun)
        monkeypatch.setattr(module, "revision", lambda name: "rev")
    monkeypatch.setattr(worker, "serving", lambda server: pytest.fail("a census is prepared without a server"))
    monkeypatch.setattr(evaluate, "run_server", lambda run, overrides, label: None)
    samplers = []

    @contextlib.contextmanager
    def serving(server):
        samplers.append(engine_fakes.FakeSampler(make_policy(base_model)))
        yield samplers[-1]
    monkeypatch.setattr(evaluate, "serving", serving)
    return tmp_path / "runs" / "g", samplers


def test_a_census_run_plays_the_gate_and_its_report_is_deterministic(census, drawn_roles):
    run_dir, samplers = census
    worker.prepare("g", {})
    fixed = [p["id"] for p in problems.fixed(run_dir)]
    for name in CENSUS["census"]["families"]:  # the settings a probe of this fixed seed takes, LATE's included
        ids = [f"{name}/{s}" for s in open_tasks.family(name).settings]
        assert [i for i in fixed if i.startswith(f"{name}/")] == sorted(problems.choose(5, name, ids, gate.PROBLEMS),
                                                                         key=ids.index)
    assert not (run_dir / "problems" / "stream").exists() and not (run_dir / "base").exists()
    assert worker.describe("g") == {"run": "g", "model": engine_fakes.MODEL, "steps": 0, "members": []}
    assert worker.run_server(engine_fakes.FakeRun(run_dir), {}, "x").rank is None  # served without adapter support
    with pytest.raises(SystemExit, match="census run: it has no training stream"):
        worker.build_stream(engine_fakes.FakeRun(run_dir), None, 1)

    for shard in ("0/2", "1/2"):
        evaluate.run_evaluation(run_dir, ["base"], gate.EPISODES, shard, None, 4, {})
    summary, records = evaluate.read(run_dir, "x8")
    assert summary["adapters"]["base"]["episodes"] == 12 * gate.EPISODES
    assert {r["role"] for r in records if r["family"] == LATE} == {None}  # no role, and in no role's summary
    path = gate.report(run_dir, "x8")
    first = path.read_bytes()
    assert gate.report(run_dir, "x8").read_bytes() == first and path == gate.GATES / "g.yaml"
    out = yaml.safe_load(first)
    assert (out["run"], out["model"], out["episodes"], out["problems"]) == ("g", engine_fakes.MODEL, 8, 4)
    assert out["episode"] == {k: engine_fakes.EPISODE[k] for k in ("turns", "max_tokens", "context", "system")}
    assert out["families"] == {name: {k: v if isinstance(v, bool) or v is None else round(v, 4) for k, v in m.items()}
                               for name, m in gate.measures(records).items()}
    evaluate.run_evaluation(run_dir, ["base"], 2, "0/1", None, 4, {})
    with pytest.raises(SystemExit, match="the gate judges the base model's 8 episodes"):
        gate.report(run_dir, "x2")

    # the draw makes LATE blind: the census holds its problems, and nothing more is played on them
    drawn_roles(failed=[n for n in open_tasks.draw_pool() if n != LATE])
    served = len(samplers)
    with pytest.raises(open_tasks.Blind, match=f"holds problems of the blind families {LATE}"):
        evaluate.run_evaluation(run_dir, ["base"], gate.EPISODES, "0/1", "again", 4, {})
    assert len(samplers) == served
    (run_dir.parents[1] / "configs" / "run" / "h.yaml").write_text(yaml.safe_dump({**CENSUS, "name": "h"}))
    with pytest.raises(open_tasks.Blind, match=f"{LATE} is a blind family"):
        worker.prepare("h", {})
