"""Method comparison of an open-task run's members (evotaste/open_tasks/method_eval.py and its report): the config's
refusals, the pairs, the detection of libraries outside the statement, and the report's deterministic statistics."""

import itertools

import numpy as np
import pytest
import yaml

from evotaste.analysis import open_method_eval as rep
from evotaste.analysis.method import Boot
from evotaste.open_tasks import method_eval as me

MEMBERS = {f"l{i}@{s}": {"lineage": f"l{i}", "step": s} for s in (1, 2) for i in range(1, 5)}
CAPS = {"member-base": 6, "member-member": 4, "lineage": 5, "base-base": 6}


def _cfg(tmp_path, **change):
    cfg = {"run": "runs/x", "tags": {"t2": ["base", *[m for m in MEMBERS if m.endswith("@2")]],
                                     "t1": [m for m in MEMBERS if m.endswith("@1")]},
           "base": "base", "members": MEMBERS, "seed": 1, "caps": CAPS, "lineage_pairs": 3,
           "census": "configs/open-tasks.yaml", "workers": 2, "out": "results/x"} | change
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_config_refusals(tmp_path):
    assert me.load_config(_cfg(tmp_path))["lineage_pairs"] == 3
    bad = [{"tags": {"t2": ["base", "l1@2"], "t1": ["l1@2"]}},  # a label from two tags
           {"members": MEMBERS | {"l9@2": {"lineage": "l9"}}},  # a member without a step
           {"members": MEMBERS | {"l1@2b": {"lineage": "l1", "step": 2}}},  # two members of one lineage and step
           {"caps": {k: v for k, v in CAPS.items() if k != "lineage"}}, {"extra": 1}]
    for change in bad:
        with pytest.raises(ValueError):
            me.load_config(_cfg(tmp_path, **change))


def _ok(seed=0):
    """Valid samples of 8 per problem at 12 problems, 8 of training and 4 of selection, some with fewer valid."""
    rng = np.random.default_rng(seed)
    uids = [f"fam{k % 3}/p{k}" for k in range(12)]
    role = {u: "training" if k < 8 else "selection" for k, u in enumerate(uids)}
    fam = {u: u.split("/")[0] for u in uids}
    ok = {label: {u: sorted(rng.choice(8, size=int(rng.integers(0, 4)), replace=False).tolist()) for u in uids}
          for label in ["base", *MEMBERS]}
    return {k: {u: s for u, s in v.items() if s} for k, v in ok.items()}, role, fam


def test_pairs_are_of_valid_attempts_capped_balanced_and_seeded():
    ok, role, fam = _ok()
    pairs = me.build_pairs(ok, role, fam, "base", MEMBERS, 7, CAPS, 3)
    assert pairs == me.build_pairs(ok, role, fam, "base", MEMBERS, 7, CAPS, 3)  # seeded
    assert pairs != me.build_pairs(ok, role, fam, "base", MEMBERS, 8, CAPS, 3)
    assert len({p["id"] for p in pairs}) == len(pairs)
    for p in pairs:
        for side in ("a", "b"):
            assert p[side]["sample"] in ok[p[side]["model"]][p["uid"]]  # a valid attempt at that problem
        if p["kind"] in ("member-member", "base-base"):
            assert p["a"]["model"] == p["b"]["model"] and p["a"]["sample"] != p["b"]["sample"]
        if p["kind"] == "lineage":
            assert MEMBERS[p["a"]["model"]]["step"] == MEMBERS[p["b"]["model"]]["step"] == p["step"]
            assert p["a"]["model"] != p["b"]["model"]
        assert p["role"] == role[p["uid"]] and p["domain"] == fam[p["uid"]]
    units = {}
    for p in pairs:
        units.setdefault((p["kind"], p["unit"]), []).append(p)
    for (kind, _), ps in units.items():
        assert len(ps) <= CAPS[kind]
        assert len({p["uid"] for p in ps}) == len(ps)  # one pair per problem and unit
    assert {u for k, u in units if k == "lineage"} == {f"{a}+{b}" for a, b in me.lineage_pairs(MEMBERS, 3, 7)}
    # balanced: a unit with problems of both roles available takes some of each
    for m in MEMBERS:
        both = [u for u in ok[m] if ok["base"].get(u)]
        took = [p for p in units.get(("member-base", m), [])]
        if {role[u] for u in both} == {"training", "selection"} and len(both) > CAPS["member-base"]:
            assert {p["role"] for p in took} == {"training", "selection"}
    flips = [p["a"]["model"] == "base" for p in pairs if p["kind"] == "member-base"]
    assert 0 < sum(flips) < len(flips)  # the side shown first is a coin flip


def test_lineage_pairs_stay_within_a_step():
    chosen = me.lineage_pairs(MEMBERS, 4, 3)
    assert len(chosen) == 8 and chosen == me.lineage_pairs(MEMBERS, 4, 3)
    assert all(MEMBERS[a]["step"] == MEMBERS[b]["step"] for a, b in chosen)
    assert len(me.lineage_pairs(MEMBERS, 99, 3)) == 12  # all six pairs of each step


@pytest.mark.parametrize("program, found", [
    ("import networkx as nx\nfrom networkx.algorithms import approximation", ["networkx"]),
    ("from sklearn.cluster import KMeans\nimport numpy as np", ["sklearn"]),
    ("import numpy, scipy.optimize, collections, heapq\nfrom scipy.sparse.csgraph import dijkstra", []),
    ("def f():\n    import torch\n    return __import__('sympy')", ["sympy", "torch"]),
    ("import importlib\nm = importlib.import_module('numba')", ["numba"]),
    ("from . import helper\nfrom __future__ import annotations", []),
    ("def broken(:", []), (None, []),
])
def test_foreign_imports(program, found):
    assert me.foreign_imports(program) == found


def test_intraclass_correlation_separates_lineage_problem_and_noise():
    rng = np.random.default_rng(0)
    groups, problems, per = 8, 30, 6
    g, p = np.array(list(itertools.product(range(groups), range(problems), range(per))))[:, :2].T
    lineage = rng.normal(0, 1, groups)
    problem = rng.normal(0, 1, problems)
    strong = lineage[g] + 0.3 * rng.normal(size=g.size)
    by_problem = 3 * problem[p] + rng.normal(size=g.size)
    noise = rng.normal(size=g.size)
    (_, high), (eta2, low), (_, none) = rep.icc(strong, g, p), rep.icc(by_problem, g, p), rep.icc(noise, g, p)
    assert high > 0.8 and abs(low) < 0.1 and abs(none) < 0.05 and eta2 > 0.8
    assert rep.icc_permutation_p(strong, g, p, 200) < 0.01 and rep.icc_permutation_p(noise, g, p, 200) > 0.05
    binary = (lineage[g] + rng.normal(size=g.size) > 0).astype(float)  # an attempt has the feature or not
    assert rep.icc(binary, g, p)[1] > 0.1 and rep.icc_permutation_p(binary, g, p, 200) < 0.01


def test_rank_correlation_and_its_exact_permutation_p():
    rho, p = rep.rank_correlation(np.arange(8), np.arange(8) * 2.0)
    assert rho == pytest.approx(1.0) and p == pytest.approx(2 / 40320)  # only the order and its reverse reach |rho| 1
    rho, p = rep.rank_correlation(np.arange(8), np.array([3, 1, 4, 1.5, 5, 9, 2, 6]))
    assert -1 < rho < 1 and 0 < p <= 1
    assert np.isnan(rep.rank_correlation(np.arange(4), np.ones(4))[0])


def _records():
    """Two problems, one per role; the base model scores 0.4 and 0.2, the member 0.6 and 0.2 (one invalid)."""
    def r(label, uid, role, sample, reward, valid=True, program="def f():\n    pass"):
        return {"adapter": label, "uid": uid, "family": uid.split("/")[0], "domain": role, "sample": sample,
                "reward": reward, "correct_any": valid, "extracted": program}
    return {"base": [r("base", "a/1", "training", 0, 0.4), r("base", "a/1", "training", 1, 0.4),
                     r("base", "b/1", "selection", 0, 0.2), r("base", "b/1", "selection", 1, 0.2)],
            "m@1": [r("m@1", "a/1", "training", 0, 0.8), r("m@1", "a/1", "training", 1, 0.4),
                    r("m@1", "b/1", "selection", 0, 0.4), r("m@1", "b/1", "selection", 1, 0.0, False,
                                                                "import networkx")]}


def test_level_and_libraries_on_fabricated_records():
    records = _records()
    idx = rep.Index(records, 50)
    lv = rep.level(idx, records, "base")
    m = lv["m@1"]
    assert m["all"]["score"]["value"] == pytest.approx(0.4) and m["all"]["valid"]["value"] == pytest.approx(0.75)
    assert m["training"]["best"]["value"] == pytest.approx(0.8)
    assert m["all"]["minus_base"]["score"]["value"] == pytest.approx(0.1)
    assert m["selection"]["minus_base"]["valid"]["value"] == pytest.approx(-0.5)
    lib = rep.libraries(idx, records, {"m@1": {"lineage": "m", "step": 1}})
    assert lib["labels"]["m@1"]["all"]["share"]["value"] == pytest.approx(0.25)
    assert lib["labels"]["m@1"]["modules"] == {"networkx": 1} and lib["members@1"] == pytest.approx(0.25)


def test_method_shares_against_the_floor_on_shared_problems():
    records = _records()
    idx = rep.Index(records, 50)

    def pair(kind, uid, role, relation, **extra):
        return {"id": f"{kind}:{uid}:{relation}", "kind": kind, "uid": uid, "role": role, "relation": relation,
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
    assert isinstance(idx.boot, Boot) and idx.boot.w.shape == (21, 2)
    assert np.all(idx.boot.w.sum(1) == 2)  # one problem per family: every draw keeps each
