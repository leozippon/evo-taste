"""Method comparison of a run's members (evotaste/method/comparison.py, judge.py, report.py): the config's refusals,
the pairs, the judge's strict parsing and its prompt, the stages' refusal to mix, the detection of libraries outside
the statement, and the report's deterministic statistics."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from evotaste import evaluate, stages
from evotaste.method import comparison as cmp, judge, phases, report as rep, stats
from evotaste.prompts import THINK_OFF
from evotaste.records import read_json, write_json, write_jsonl_gz
from tests import engine_fakes

LABELS = [f"l{i}@{s}" for s in (1, 2) for i in range(1, 5)]
MEMBERS = {label: {"member": label.split("@")[0], "step": int(label[-1])} for label in LABELS}
CAPS = {"member-base": 6, "member-member": 4, "lineage": 5, "base-base": 6}


def _cfg(tmp_path, **change):
    cfg = {"run": "x", "tags": {"t2": ["base", *[m for m in LABELS if m.endswith("@2")]],
                                     "t1": [m for m in LABELS if m.endswith("@1")]},
           "base": "base", "seed": 1, "caps": CAPS, "lineage_pairs": 3, "judge": "configs/judge.yaml",
           "out": "results/x"} | change
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_config_refusals(tmp_path):
    cfg = cmp.load_config(_cfg(tmp_path))
    assert cfg["lineage_pairs"] == 3 and cmp.members(cfg) == MEMBERS  # a member's label says who and when
    bad = [{"tags": {"t2": ["base", "l1@2"], "t1": ["l1@2"]}},  # a label from two tags
           {"tags": {"t2": ["base", "l1"]}},  # a member's label without its step
           {"tags": {"t2": ["l1@2"]}},  # no base model
           {"caps": {k: v for k, v in CAPS.items() if k != "lineage"}}, {"members": MEMBERS},
           {"tags": {"a/b": ["base"]}},
           {"tags": {"blind": ["base", "l1@2"]}}]  # the blind evaluation is the harvest's alone
    for change in bad:
        with pytest.raises(ValueError):
            cmp.load_config(_cfg(tmp_path, **change))
    alone = cmp.load_config(_cfg(tmp_path, tags={"t": ["base"]}))  # the base model alone: its own variation
    assert cmp.members(alone) == {}
    assert cmp.load_config("configs/comparison/example.yaml")["judge"] == "configs/judge.yaml"


def _ok(seed=0):
    """Valid episodes of 8 per problem at 12 problems, 8 of training and 4 of selection, some with fewer valid."""
    rng = np.random.default_rng(seed)
    uids = [f"fam{k % 3}/p{k}" for k in range(12)]
    role = {u: "training" if k < 8 else "selection" for k, u in enumerate(uids)}
    fam = {u: u.split("/")[0] for u in uids}
    ok = {label: {u: sorted(rng.choice(8, size=int(rng.integers(0, 4)), replace=False).tolist()) for u in uids}
          for label in ["base", *MEMBERS]}
    return {k: {u: s for u, s in v.items() if s} for k, v in ok.items()}, role, fam


def test_pairs_are_of_valid_attempts_capped_balanced_and_seeded():
    ok, role, fam = _ok()
    pairs = cmp.build_pairs(ok, role, fam, "base", MEMBERS, 7, CAPS, 3)
    assert pairs == cmp.build_pairs(ok, role, fam, "base", MEMBERS, 7, CAPS, 3)  # seeded
    assert pairs != cmp.build_pairs(ok, role, fam, "base", MEMBERS, 8, CAPS, 3)
    assert len({p["id"] for p in pairs}) == len(pairs)
    for p in pairs:
        for side in ("a", "b"):
            assert p[side]["episode"] in ok[p[side]["label"]][p["problem"]]  # a valid attempt at that problem
        if p["kind"] in ("member-member", "base-base"):
            assert p["a"]["label"] == p["b"]["label"] and p["a"]["episode"] != p["b"]["episode"]
        if p["kind"] == "lineage":
            assert MEMBERS[p["a"]["label"]]["step"] == MEMBERS[p["b"]["label"]]["step"] == p["step"]
            assert p["a"]["label"] != p["b"]["label"]
        assert p["role"] == role[p["problem"]] and p["family"] == fam[p["problem"]]
    units = {}
    for p in pairs:
        units.setdefault((p["kind"], p["unit"]), []).append(p)
    for (kind, _), ps in units.items():
        assert len(ps) <= CAPS[kind]
        assert len({p["problem"] for p in ps}) == len(ps)  # one pair per problem and unit
    assert {u for k, u in units if k == "lineage"} == {f"{a}+{b}" for a, b in cmp.lineage_pairs(MEMBERS, 3, 7)}
    # balanced: a unit with problems of both roles available takes some of each
    for m in MEMBERS:
        both = [u for u in ok[m] if ok["base"].get(u)]
        took = [p for p in units.get(("member-base", m), [])]
        if {role[u] for u in both} == {"training", "selection"} and len(both) > CAPS["member-base"]:
            assert {p["role"] for p in took} == {"training", "selection"}
    flips = [p["a"]["label"] == "base" for p in pairs if p["kind"] == "member-base"]
    assert 0 < sum(flips) < len(flips)  # the side shown first is a coin flip


def test_lineage_pairs_stay_within_a_step():
    chosen = cmp.lineage_pairs(MEMBERS, 4, 3)
    assert len(chosen) == 8 and chosen == cmp.lineage_pairs(MEMBERS, 4, 3)
    assert all(MEMBERS[a]["step"] == MEMBERS[b]["step"] for a, b in chosen)
    assert len(cmp.lineage_pairs(MEMBERS, 99, 3)) == 12  # all six pairs of each step


def test_the_statement_s_libraries_are_the_harness_s():
    """The sandbox's own list lives in its program text; the comparison's must name the same libraries."""
    import re
    import sys

    from evotaste.open_tasks import harness

    (literal,) = re.findall(r"_STATED = sys\.stdlib_module_names \| (\{[^}]*\})", harness.HARNESS)
    assert cmp.STATED == sys.stdlib_module_names | (eval(literal) - {"solution"})


@pytest.mark.parametrize("program, found", [
    ("import networkx as nx\nfrom networkx.algorithms import approximation", ["networkx"]),
    ("from sklearn.cluster import KMeans\nimport numpy as np", ["sklearn"]),
    ("import numpy, scipy.optimize, collections, heapq\nfrom scipy.sparse.csgraph import dijkstra", []),
    ("def f():\n    import torch\n    return __import__('sympy')", ["sympy", "torch"]),
    ("import importlib\nm = importlib.import_module('numba')", ["numba"]),
    ("from . import helper\nfrom __future__ import annotations", []),
    ("def broken(:", []), (None, []), ("x = " + "-" * 6000 + "1\nimport torch", []),  # beyond the parser: unread
])
def test_foreign_imports(program, found):
    assert cmp.foreign_imports(program) == found


def test_intraclass_correlation_separates_lineage_problem_and_noise():
    rng = np.random.default_rng(0)
    groups, problems, per = 8, 30, 6
    g, p = np.array(list(itertools.product(range(groups), range(problems), range(per))))[:, :2].T
    lineage = rng.normal(0, 1, groups)
    problem = rng.normal(0, 1, problems)
    strong = lineage[g] + 0.3 * rng.normal(size=g.size)
    by_problem = 3 * problem[p] + rng.normal(size=g.size)
    noise = rng.normal(size=g.size)
    (_, high), (eta2, low), (_, none) = stats.icc(strong, g, p), stats.icc(by_problem, g, p), stats.icc(noise, g, p)
    assert high > 0.8 and abs(low) < 0.1 and abs(none) < 0.05 and eta2 > 0.8
    assert stats.icc_permutation_p(strong, g, p, 200) < 0.01 and stats.icc_permutation_p(noise, g, p, 200) > 0.05
    binary = (lineage[g] + rng.normal(size=g.size) > 0).astype(float)  # an attempt has the feature or not
    assert stats.icc(binary, g, p)[1] > 0.1 and stats.icc_permutation_p(binary, g, p, 200) < 0.01


def test_rank_correlation_and_its_exact_permutation_p():
    rho, p = stats.rank_correlation(np.arange(8), np.arange(8) * 2.0)
    assert rho == pytest.approx(1.0) and p == pytest.approx(1 / 40320)  # one-sided: only the order itself reaches 1
    rho, p = stats.rank_correlation(np.arange(8), -np.arange(8) * 2.0)
    assert rho == pytest.approx(-1.0) and p == pytest.approx(1.0)  # "above zero" is what it tests
    rho, p = stats.rank_correlation(np.arange(8), np.array([3, 1, 4, 1.5, 5, 9, 2, 6]))
    assert -1 < rho < 1 and 0 < p <= 1
    assert np.isnan(stats.rank_correlation(np.arange(4), np.ones(4))[0])
    # beyond eight points permutations are drawn, and the observed order is counted in: p is never 0
    rho, p = stats.rank_correlation(np.arange(16), np.arange(16) ** 3)
    assert rho == pytest.approx(1.0) and p == pytest.approx(1 / 100001)
    rng = np.random.default_rng(3)
    ps = [stats.rank_correlation(rng.normal(size=12), rng.normal(size=12), seed=k)[1] for k in range(40)]
    assert 0.3 < np.mean(ps) < 0.7 and min(ps) > 0  # under no association p is uniform, not small
    # the partial correlation tests both directions
    z = np.arange(12.0)
    x = z + np.tile([0.0, 3.0, -3.0], 4)
    assert stats.partial_rank_correlation(x, -x + 0.5 * z, z)[1] < 0.01


def _records():
    """Two problems, one per role; the base model scores 0.4 and 0.2, the member 0.6 and 0.2 (one invalid)."""
    def r(label, uid, role, e, reward, valid=True, program="def f():\n    pass"):
        return {"adapter": label, "problem": uid, "family": uid.split("/")[0], "role": role, "episode": e,
                "reward": reward, "valid": valid, "program": program,
                "introspection": ["closure", "function attribute"] if reward == 0.8 else []}
    return {"base": [r("base", "a/1", "training", 0, 0.4), r("base", "a/1", "training", 1, 0.4),
                     r("base", "b/1", "selection", 0, 0.2), r("base", "b/1", "selection", 1, 0.2)],
            "m@1": [r("m@1", "a/1", "training", 0, 0.8), r("m@1", "a/1", "training", 1, 0.4),
                    r("m@1", "b/1", "selection", 0, 0.4), r("m@1", "b/1", "selection", 1, 0.0, False,
                                                                "import networkx")]}


def test_partial_rank_correlation_is_what_is_left_beyond_the_third_variable():
    z = np.arange(12.0)

    def swapped(*pairs):  # z with some of its values exchanged
        v = z.copy()
        for i, j in pairs:
            v[i], v[j] = v[j], v[i]
        return v
    x, y = swapped((0, 1), (4, 5), (8, 9)), swapped((2, 3), (6, 7), (10, 11))  # they go together only through z
    rho, _ = stats.rank_correlation(x, y)
    partial, p = stats.partial_rank_correlation(x, y, z)
    rxy, rxz, ryz = (stats.rank_correlation(u, v)[0] for u, v in ((x, y), (x, z), (y, z)))
    assert partial == pytest.approx((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))  # the textbook form
    assert rho > 0.95 and abs(partial) < 0.05 and p > 0.9
    shared = [(0, 3), (4, 7), (8, 11)]  # and what x and y share beyond z shows
    partial, p = stats.partial_rank_correlation(swapped(*shared), swapped(*shared, (5, 6)), z)
    assert partial > 0.95 and p < 0.001
    assert all(np.isnan(v) for v in stats.partial_rank_correlation(z, y, z))  # nothing of x is left beyond z
    assert stats.partial_rank_correlation(x, y, np.ones(12))[0] == pytest.approx(rho)  # a constant accounts for nothing


def test_level_and_libraries_on_fabricated_records():
    records = _records()
    idx = rep.Index(records, 50)
    lv = rep.level(idx, records, "base")
    m = lv["m@1"]
    assert m["all"]["score"]["value"] == pytest.approx(0.4) and m["all"]["valid"]["value"] == pytest.approx(0.75)
    assert m["training"]["best"]["value"] == pytest.approx(0.8)
    assert m["all"]["minus_base"]["score"]["value"] == pytest.approx(0.1)
    assert m["selection"]["minus_base"]["valid"]["value"] == pytest.approx(-0.5)
    lib = rep.libraries(idx, records, {"m@1": {"member": "m", "step": 1}})
    assert lib["labels"]["m@1"]["all"]["share"]["value"] == pytest.approx(0.25)
    assert lib["labels"]["m@1"]["modules"] == {"networkx": 1} and lib["members@1"] == pytest.approx(0.25)
    # the member's best attempt shows introspection: it is counted, and the score is also given without it
    flagged = lib["labels"]["m@1"]["introspection"]
    assert flagged["attempts"] == 1 and flagged["kinds"] == {"closure": 1, "function attribute": 1}
    assert flagged["score"]["training"]["value"] == pytest.approx(0.6)
    assert flagged["score_without"]["training"]["value"] == pytest.approx(0.4)
    assert flagged["score_without"]["selection"]["value"] == pytest.approx(0.2)
    assert lib["labels"]["base"]["introspection"]["attempts"] == 0


def test_method_shares_against_the_floor_on_shared_problems():
    records = _records()
    idx = rep.Index(records, 50)

    def pair(kind, uid, role, relation, **extra):
        return {"id": f"{kind}:{uid}:{relation}", "kind": kind, "problem": uid, "role": role, "relation": relation,
                "parsed": True, "unit": "m@1" if kind != "base-base" else "base", **extra}
    judged = [pair("member-base", "a/1", "training", "different", step=1),
              pair("member-base", "b/1", "selection", "same", step=1),
              pair("base-base", "a/1", "training", "variant")]
    mf = rep.method_figures(idx, judged)
    f = mf["member-base@1"]["all"]
    assert f["different"]["value"] == pytest.approx(0.5) and f["shared_pairs"] == 1  # the floor has a/1 only
    assert f["minus_floor"]["different"]["value"] == pytest.approx(1.0)
    assert f["minus_floor"]["variant_or_different"]["value"] == pytest.approx(0.0)


def test_boot_weights_keep_problems_within_families():
    idx = rep.Index(_records(), 20)
    assert isinstance(idx.boot, stats.Boot) and idx.boot.w.shape == (21, 2)
    assert np.all(idx.boot.w.sum(1) == 2)  # one problem per family: every draw keeps each


# -- the judge -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("reply, ok", [
    ('{"approach_a": "greedy by ratio", "approach_b": "greedy then swaps", "relation": "variant"}', True),
    ('{"approach_b": "x", "approach_a": "y", "relation": "same"}', False),  # the approaches come first, in order
    ('{"approach_a": "x", "approach_b": "y", "relation": "similar"}', False),
    ('{"approach_a": " ", "approach_b": "y", "relation": "same"}', False),
    ('{"approach_a": "x", "approach_b": "y", "relation": "same", "note": "z"}', False),
    ('```json\n{"approach_a": "x", "approach_b": "y", "relation": "same"}\n```', False),  # nothing is repaired
    ('{"approach_a": "x", "approach_b": "y", "rel', False), ("[]", False),
])
def test_parse_verdict(reply, ok):
    assert (judge.parse_verdict(reply) is not None) == ok


class WordTokenizer:
    """One token per word; a chat template that closes an empty think block when told to disable thinking."""

    def __init__(self, think_off=THINK_OFF):
        self.think_off = think_off

    def __call__(self, text, add_special_tokens):
        return SimpleNamespace(input_ids=text.split(" "))

    def decode(self, ids):
        return " ".join(ids)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return " ".join(m["content"] for m in messages) + ("" if enable_thinking else self.think_off)


def test_the_judge_sees_the_problem_and_both_programs_cut_to_its_budget():
    j = judge.load_config("configs/judge.yaml") | {"solution_tokens": 9}
    long = " ".join(f"w{i}" for i in range(30))
    ids, cut = judge.prompt(WordTokenizer(), j, "THE-PROBLEM", "short program", long)
    text = " ".join(ids)
    assert cut == (False, True) and "THE-PROBLEM" in text and "short program" in text
    assert "w0 w1 w2 w3 w4 w5\n\n[... 21 tokens omitted ...]\n\nw27 w28 w29" in text  # two thirds, then a third
    assert j["method"].strip() in text and text.endswith(THINK_OFF)
    with pytest.raises(SystemExit, match="does not disable thinking"):
        judge.prompt(WordTokenizer(think_off=""), j, "p", "a", "b")
    with pytest.raises(SystemExit, match="exceeds the server"):
        judge.check_lengths([[0] * 8000], j)
    assert judge.identity(j)["judge"] == j and judge.identity(j)["weights"].endswith("Qwen3.8-27B-FP8")
    assert "same" in judge.reader_instructions(j) and j["relations"].strip() in judge.reader_instructions(j)


def test_the_reader_sample_spreads_over_kinds_families_and_verdicts():
    records = [{"id": f"{kind}:{fam}:{rel}:{n}", "kind": kind, "family": fam, "relation": rel, "parsed": n != 0,
                "a": {"label": "base"}} for kind in ("member-base", "base-base") for fam in ("f1", "f2")
               for rel in judge.RELATIONS for n in range(5)]
    chosen = judge.reader_sample(records, 24, 3)
    assert chosen == judge.reader_sample(records, 24, 3) != judge.reader_sample(records, 24, 4)
    assert len(chosen) == 24 and all(r["parsed"] for r in chosen)
    cells = {(r["kind"], r["family"], r["relation"]) for r in chosen}
    assert len(cells) == 12 and all(sum((r["kind"], r["family"], r["relation"]) == c for r in chosen) == 2
                                    for c in cells)


# -- the stages: nothing made from other evaluations, pairs or judge settings is continued or read -----------------


@pytest.fixture
def evaluated(tmp_path, monkeypatch):
    """A run with a complete evaluation of the base model and two members: eight episodes of each of the four fixed
    problems, most returning a valid program, their programs marked by label and episode. Each episode's record that
    counts at its end is its second turn's; its first turn's program is the given one, which a reader never sees."""
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}])
    labels = ["base", "a@4", "b@4"]
    fixed = engine_fakes.FakeRun(run_dir).fixed
    records = [{"adapter": label, "adapter_sha256": None, "episode": k, "turn": t, "counts": 1, "problem": p["id"],
                "family": p["family"], "role": "training" if p["family"] in ("makespan", "set-cover") else "selection",
                "reward": 0.1 * (k + 1), "valid": k != 7, "program": f"# {label} {p['id']} {k}" if t else "# given",
                "instances": [], "introspection": [],
                "completion_tokens": 5, "finish_reason": "stop", "status": "ok" if k != 7 else "crash"}
               for label in labels for p in fixed for k in range(8) for t in (0, 1)]
    out = evaluate.tag_dir(run_dir, "e4")
    settings = {"scoring": evaluate.SCORING, "episodes": 8}
    stages.open_stage(out, settings, len(records), len(records))
    write_jsonl_gz(stages.chunk_path(out, 0), records)
    write_json(out / "summary.json", {**settings, "adapters": {label: {} for label in labels}})
    cfg = cmp.load_config(_cfg(tmp_path, run=run_dir.name, tags={"e4": labels}, out=str(tmp_path / "out")))
    return cfg, run_dir


def test_stages_chain_by_what_they_read_and_refuse_anything_else(evaluated, tmp_path, monkeypatch):
    cfg, run_dir = evaluated
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="has not been run"):
        cmp.settings(cfg, "judge", cmp.read_evaluations(cfg)[1])  # no pairs yet
    cmp.run_pairs(cfg)
    groups, shas = cmp.read_evaluations(cfg)
    pairs = stages.read_stage(out / "pairs", cmp.settings(cfg, "pairs", shas))
    assert {p["kind"] for p in pairs} == set(cmp.KINDS)
    assert all(p["a"]["episode"] != 7 != p["b"]["episode"] for p in pairs)  # episode 7 of every problem is invalid
    drawn = (out / "pairs" / "chunk-00000.jsonl.gz").read_bytes()
    cmp.run_pairs(cfg)  # the pairs are never redrawn
    assert (out / "pairs" / "chunk-00000.jsonl.gz").read_bytes() == drawn

    # the phases stage: every valid attempt of every label, read by the instrument (here a stand-in)
    monkeypatch.setattr(phases, "measure", lambda jobs: [{"phase": False, "effect": None, "kinds": []} for _ in jobs])
    cmp.run_phases(cfg)
    for label in groups:
        readings = stages.read_stage(out / "phases" / label, cmp.settings(cfg, "phases", shas, label))
        assert len(readings) == 4 * 7 and set(readings[0]) >= {"problem", "family", "role", "episode", "reward", "phase"}
    monkeypatch.setattr(phases, "READING", phases.READING + 1)  # another version of the instrument
    with pytest.raises(SystemExit, match="other settings .reading differ"):
        cmp.run_phases(cfg)
    monkeypatch.undo()

    # the judge stage records the judge's whole file and the pairs it judged
    expected = cmp.settings(cfg, "judge", shas)
    assert expected["judge"] == judge.load_config("configs/judge.yaml") and len(expected["pairs"]) == 64
    report = rep.load(cfg)
    assert report["judged"] is None and list(report["records"]) == report["labels"] == ["base", "a@4", "b@4"]
    assert set(report["phases"]) == set(groups)

    # the evaluation changes under the comparison (evaluated again): nothing made from the old one is read
    summary = read_json(evaluate.tag_dir(run_dir, "e4") / "summary.json")
    write_json(evaluate.tag_dir(run_dir, "e4") / "summary.json", summary | {"time": "later"})
    with pytest.raises(SystemExit, match="other settings .evaluations differ"):
        cmp.run_pairs(cfg)
    with pytest.raises(SystemExit, match="other settings"):
        rep.load(cfg)


def test_the_judge_stage_asks_once_more_and_the_report_reads_every_stage(evaluated, tmp_path, monkeypatch):
    import contextlib
    import json

    import transformers

    from evotaste.sampler import Sample

    cfg, run_dir = evaluated
    out = tmp_path / "out"
    cmp.run_pairs(cfg)
    monkeypatch.setattr(phases, "measure", lambda jobs: [
        {"phase": "a@4" in job[2], "effect": "working" if "a@4" in job[2] else None,
         "kinds": ["local search"] if "a@4" in job[2] else []} for job in jobs])  # member a always improves its answer
    cmp.run_phases(cfg)

    class JudgeSampler:
        """The first reply to every third pair is cut off and the second parses, except for pair 5, whose replies
        are both cut off."""
        requests = []

        def generate(self, requests):
            self.requests += requests
            out = []
            for r in requests:
                text = " ".join(r.prompt)
                relation = "different" if "# a@4" in text and "# base" in text else "same"
                reply = json.dumps({"approach_a": "greedy rule", "approach_b": "greedy rule, then swaps",
                                    "relation": relation})
                i = prompts.index(r.prompt)
                cut = (i % 3 == 0 and r.max_tokens == 256) or i == 5
                assert r.temperature == 0.0 and r.json_schema == judge.SCHEMA
                out.append([Sample(reply[:20] if cut else reply, [1, 2], "length" if cut else "stop", [0.0, 0.0])])
            return out

    @contextlib.contextmanager
    def serving(server, name):
        yield JudgeSampler()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: WordTokenizer())
    monkeypatch.setattr(cmp.paths, "model", lambda name: name)
    monkeypatch.setattr(cmp, "serving", serving)
    monkeypatch.setattr(judge, "server", lambda j, log_dir, overrides: None)
    monkeypatch.setattr(cmp, "revision", lambda name: "rev")
    groups, shas = cmp.read_evaluations(cfg)
    pairs = stages.read_stage(out / "pairs", cmp.settings(cfg, "pairs", shas))
    j = judge.load_config(cfg["judge"])
    questions = {p["id"]: p["question"] for p in engine_fakes.FakeRun(run_dir).fixed}
    prompts = [judge.prompt(WordTokenizer(), j, questions[p["problem"]], *(
        f"# {p[s]['label']} {p['problem']} {p[s]['episode']}" for s in ("a", "b")))[0] for p in pairs]

    cmp.run_judge(cfg, "0/1", {})
    judged = stages.read_stage(out / "judge", cmp.settings(cfg, "judge", shas))
    assert [r["id"] for r in judged] == [p["id"] for p in pairs]
    for i, r in enumerate(judged):
        assert len(r["replies"]) == (2 if i % 3 == 0 or i == 5 else 1) and r["parsed"] == (i != 5)
        assert r["prompt_tokens"] == len(prompts[i]) and (r["relation"] is None) == (i == 5)
    assert sum(len(r["replies"]) for r in judged) == len(JudgeSampler.requests)
    sample = [json.loads(line) for line in (out / "reader-sample.jsonl").read_text().splitlines()]
    key = [json.loads(line) for line in (out / "reader-key.jsonl").read_text().splitlines()]
    by_id = {r["id"]: r for r in judged}
    assert 0 < len(sample) == len(key) <= j["reader_sample"] and "relation" not in sample[0]
    for s, k in zip(sample, key):
        pair = by_id[k["pair"]]
        assert s["problem"] == questions[pair["problem"]] and k["relation"] == pair["relation"]
        assert s["program_a"] == f"# {pair['a']['label']} {pair['problem']} {pair['a']['episode']}"
    n_requests = len(JudgeSampler.requests)
    cmp.run_judge(cfg, "0/1", {})  # complete: nothing is asked again
    assert len(JudgeSampler.requests) == n_requests

    labels = tmp_path / "labels.jsonl"  # a reader who agrees with the judge but for the first pair
    labels.write_text("".join(json.dumps({"reader_id": k["reader_id"], "relation": "variant" if n == 0 else
                                          k["relation"]}) + "\n" for n, k in enumerate(key)))
    data = rep.load(cfg)
    fg = rep.figures(cfg, data, 30, [labels])
    text = rep.report(fg, data["labels"])
    for section in ("== 1. Level", "== 2. Method, by the judge", "== 3. The improvement habit",
                    "== 4. Lineage signature", "== 5. Libraries"):
        assert section in text
    assert fg["method"]["parsed"] == len(pairs) - 1 and fg["readers"]["labels"] == len(key)
    assert fg["readers"]["agree"] == pytest.approx(1 - 1 / len(key), abs=1e-4)
    assert fg["method"]["member-base@4"]["units"]["a@4"]["different"]["value"] > 0.9  # as the stand-in judged
    assert fg["method"]["member-base@4"]["units"]["b@4"]["different"]["value"] == 0
    assert [fg["habit"][m]["all"]["with_phase"]["value"] for m in ("a@4", "b@4")] == [1, 0]
    assert fg["habit"]["a@4"]["all"]["minus_base"]["with_phase"]["value"] == 1
    # the habit is a's alone: all of what varies within problems lies between the two lineages
    phase = fg["signature"][4]["has a phase"]
    assert phase["training"]["lineages_icc"] == pytest.approx(1.0) and phase["training"]["icc_permutation_p"] < 0.01
