"""The method comparison of trained members: the mapping, pair construction, and the selection-only reader."""

import collections
import json
import random

import pytest
import yaml

from evotaste import method_eval
from evotaste.records import write_jsonl_gz

MEMBERS = {f"g{i}-{arm}@24": {"lineage": f"g{i}", "arm": arm} for i in (1, 2, 3) for arm in ("pln", "own")}


def test_relations_come_from_the_mapping_only():
    rel = method_eval.relations(MEMBERS)
    assert rel["sibling"] == [("g1-own@24", "g1-pln@24"), ("g2-own@24", "g2-pln@24"), ("g3-own@24", "g3-pln@24")]
    assert len(rel["cousin"]) == 6 and all(MEMBERS[a]["arm"] == MEMBERS[b]["arm"] for a, b in rel["cousin"])
    renamed = {"x": {"lineage": "L", "arm": "own"}, "y": {"lineage": "L", "arm": "pln"}}  # names carry no meaning
    assert method_eval.relations(renamed) == {"sibling": [("x", "y")], "cousin": []}


def _correct(seed=0):
    """Correct samples per label on 90 items (30 per domain); the base model has two samples."""
    rng = random.Random(seed)
    domain = {f"{d}/{i}": d for d in ("math", "code", "logic") for i in range(30)}
    ok = {}
    for label in [*MEMBERS, "base"]:
        ok[label] = collections.defaultdict(list)
        for u in domain:
            for s in range(2 if label == "base" else 1):
                if rng.random() < 0.7:
                    ok[label][u].append(s)
    return ok, domain


def test_pairs_follow_the_kinds_caps_and_domains():
    ok, domain = _correct()
    pairs = method_eval.build_pairs(ok, domain, "base", MEMBERS, 5, cap=24, cousin_cap=9)
    assert pairs == method_eval.build_pairs(ok, domain, "base", MEMBERS, 5, cap=24, cousin_cap=9)
    assert len({p["id"] for p in pairs}) == len(pairs)
    units = collections.Counter((p["kind"], p["unit"]) for p in pairs)
    assert {k for k, _ in units} == set(method_eval.KINDS)
    assert all(n <= (9 if k == "cousin" else 24) for (k, _), n in units.items())
    for p in pairs:
        sides = [p["a"], p["b"]]
        assert all(s["sample"] in ok[s["model"]][p["uid"]] for s in sides)  # correct answers only
        models = {s["model"] for s in sides}
        if p["kind"] == "member-base":
            assert "base" in models and len(models) == 2
        elif p["kind"] == "base-base":
            assert models == {"base"} and p["a"]["sample"] != p["b"]["sample"]
        else:
            a, b = (MEMBERS[s["model"]] for s in sides)
            same = "lineage" if p["kind"] == "sibling" else "arm"
            other = "arm" if p["kind"] == "sibling" else "lineage"
            assert a[same] == b[same] and a[other] != b[other]
    mb = [p for p in pairs if p["kind"] == "member-base" and p["unit"] == "g1-own@24"]
    assert collections.Counter(p["domain"] for p in mb) == {"math": 8, "code": 8, "logic": 8}  # balanced
    first = collections.Counter(p["a"]["model"] == "base" for p in pairs if p["kind"] == "member-base")
    assert min(first.values()) > 0.3 * sum(first.values())  # sides shuffled


def test_balanced_spreads_the_cap_over_what_each_domain_has():
    domain = {f"m{i}": "math" for i in range(50)} | {f"c{i}": "code" for i in range(5)} | {f"l{i}": "logic"
                                                                                       for i in range(20)}
    got = method_eval.balanced(list(domain), domain, 30, random.Random(0))
    assert collections.Counter(domain[u] for u in got) == {"code": 5, "logic": 12, "math": 13}
    assert len(method_eval.balanced(list(domain), domain, 500, random.Random(0))) == 75


def test_config_checks(tmp_path):
    good = {"run": "runs/x", "tags": {"t1": list(MEMBERS), "t2": ["base"]}, "base": "base", "members": MEMBERS,
            "seed": 1, "cap": 300, "cousin_cap": 100, "judge": "configs/method.yaml", "chunk_pairs": 256,
            "reader_sample": 120, "out": str(tmp_path / "out")}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(good))
    assert method_eval.load_config(path)["base"] == "base"
    for bad in ({"tags": {"t1": [*MEMBERS, "base"], "t2": ["base"]}},  # a label from two tags
                {"tags": {"t1": list(MEMBERS)}},  # no base model
                {"members": MEMBERS | {"g4-own@24": {"lineage": "g4"}}},  # no arm
                {"tags": {"../blind2": list(MEMBERS), "t2": ["base"]}}):  # a path, not a tag
        path.write_text(yaml.safe_dump(good | bad))
        with pytest.raises(ValueError):
            method_eval.load_config(path)


def test_only_complete_selection_evaluations_are_read(tmp_path):
    out = tmp_path / "eval" / "selection" / "t1"
    out.mkdir(parents=True)
    (out / "params.json").write_text(json.dumps({"suite": "selection"}))
    rec = {"adapter": "base", "suite": "selection", "uid": "u", "kind": "open", "sample": 0}
    write_jsonl_gz(out / "records-a-0of1.jsonl.gz", [rec])
    with pytest.raises(SystemExit, match="incomplete"):
        method_eval.read_selection(tmp_path, {"t1": ["base"]})
    (out / "summary.json").write_text("{}")
    assert len(method_eval.read_selection(tmp_path, {"t1": ["base"]})["base"]) == 1
    write_jsonl_gz(out / "records-b-0of1.jsonl.gz", [rec | {"suite": "blind2"}])
    with pytest.raises(ValueError, match="blind2"):
        method_eval.read_selection(tmp_path, {"t1": ["base"]})
    (out / "params.json").write_text(json.dumps({"suite": "blind2"}))
    with pytest.raises(SystemExit, match="not a selection evaluation"):
        method_eval.read_selection(tmp_path, {"t1": ["base"]})
