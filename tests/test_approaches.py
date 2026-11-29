"""The approach census's deterministic parts: the item draw, the proposal list, pairs, and the stand-alone screen."""

import collections
import json

import pytest

from evotaste import approaches


def _items(n_per_domain=50):
    return [{"uid": f"{d}/{i}", "domain": d, "source": "s", "passes": i % 9, "samples": 8}
            for d in ("math", "code", "logic") for i in range(n_per_domain)]


def test_draw_is_by_domain_seeded_and_blind_to_outcomes():
    items = _items()
    targets = {"math": 10, "code": 6, "logic": 4}
    drawn = approaches.draw(items, targets, 1)
    assert collections.Counter(r["domain"] for r in drawn) == targets
    assert [r["uid"] for r in drawn] == [r["uid"] for r in items if r in drawn]  # the run's order
    assert drawn == approaches.draw(items, targets, 1)
    assert {r["uid"] for r in approaches.draw(items, targets, 2)} != {r["uid"] for r in drawn}
    reshuffled = [r | {"passes": 8 - r["passes"]} for r in items]  # other outcomes, the same items
    assert [r["uid"] for r in approaches.draw(reshuffled, targets, 1)] == [r["uid"] for r in drawn]
    with pytest.raises(ValueError, match="logic"):
        approaches.draw(items, targets | {"logic": 51}, 1)


@pytest.mark.parametrize("reply, expected", [
    ('["Set up an equation.", "Test the options."]', ["Set up an equation.", "Test the options."]),
    ('[" Counting "]', ["Counting"]),
    ('["a", "b", "c"]', ["a", "b", "c"]),
    ('["a", "b", "c", "d"]', None),
    ("[]", None),
    ('["a", ""]', None),
    ('["a", 3]', None),
    ('{"methods": ["a"]}', None),
    ('```json\n["a"]\n```', None),
    ('["a"', None),
])
def test_proposal_lists_parse_strictly(reply, expected):
    assert approaches.parse_proposals(reply) == expected


def test_pairs_cover_correct_guided_solutions_and_the_plain_attempt():
    items = [("u1", "math"), ("u2", "code"), ("u3", "logic"), ("u4", "math")]
    guided = {"u1": {0: 1.0, 1: 1.0, 2: 1.0}, "u2": {0: 1.0, 1: 0.0}, "u3": {0: 0.0}, "u4": {0: 1.0, 1: 1.0}}
    plain = {"u1": 3, "u2": 0, "u3": 5, "u4": None}
    pairs = approaches.approach_pairs("m", items, guided, plain, 9)
    kinds = collections.Counter((p["uid"], p["kind"]) for p in pairs)
    assert kinds == {("u1", "guided"): 3, ("u1", "plain"): 3, ("u2", "plain"): 1, ("u4", "guided"): 1}
    assert len({p["id"] for p in pairs}) == len(pairs)
    for p in pairs:
        sides = {(s["stage"], s["sample"]) for s in (p["a"], p["b"])}
        if p["kind"] == "plain":
            assert ("attempts", plain[p["uid"]]) in sides
        assert all(guided[p["uid"]][k] == 1.0 for stage, k in sides if stage == "guided")
    assert pairs == approaches.approach_pairs("m", items, guided, plain, 9)


@pytest.mark.parametrize("text, flagged", [
    ("Using the given approach, we set up the equation.", True),
    ("As instructed, we count the cases.", True),
    ("Following the suggested method, we sort the list.", True),
    ("Unlike the previous solution, this one uses vectors.", True),
    ("Here is an alternative approach based on symmetry.", True),
    ("We solve it by a genuinely different method.", True),
    ("We are asked to use dynamic programming here.", True),
    ("The solution is x = 3, so the answer is 3.", False),
    ("The solution to the equation is x = 3.", False),
    ("We use dynamic programming: dp[i] holds the best value.", False),
    ("Following the steps above, the answer is 12.", False),
    ("The approach is to count complementary cases.", False),
])
def test_the_stand_alone_screen(text, flagged):
    assert (approaches.not_stand_alone(text) is not None) == flagged


def test_the_config_uses_the_alternatives_definition_of_method():
    cfg = approaches.load_config("configs/approaches.yaml")
    assert sum(cfg["items"].values()) == 600
    prompt = cfg["propose"]["prompt"].format(problem="P", definition=cfg["definition"].strip())
    assert "Do not solve this problem" in prompt and cfg["definition"].strip() in prompt
    assert json.loads('["x"]') and approaches.PROPOSALS["maxItems"] == 3
