"""The rescue census's item selection and its plain-resample estimate (leave-one-out)."""

import numpy as np

from evotaste import method, rescues


def _attempts(uid: str, outcomes: str) -> list[dict]:
    """Records of one item from a string of outcomes per sample: c correct, w wrong, t cut off (wrong)."""
    return [{"uid": uid, "sample": k, "reward": float(o == "c"), "truncated": o == "t"} for k, o in enumerate(outcomes)]


def test_selection_shows_the_designated_attempt_only_when_it_is_a_finished_wrong_answer():
    uids = [f"u{i}" for i in range(400)]
    patterns = ["wwwwwwww", "cccccccc", "tttttttt", "cwcwtwcw"]
    records = [r for i, u in enumerate(uids) for r in _attempts(u, patterns[i % 4])]
    chosen = rescues.select(records, uids, "m", 7, cap=1000)
    assert chosen == rescues.select(records, uids, "m", 7, cap=1000)
    assert all(r["reward"] == 0 and not r["truncated"] for r in chosen)
    assert all(r["sample"] == rescues.designated("m", r["uid"], 8, 7) for r in chosen)
    by_pattern = {p: sum(r["uid"] in {u for i, u in enumerate(uids) if i % 4 == k} for r in chosen)
                  for k, p in enumerate(patterns)}
    assert by_pattern["wwwwwwww"] == 100 and by_pattern["cccccccc"] == 0 and by_pattern["tttttttt"] == 0
    assert 20 < by_pattern["cwcwtwcw"] < 80  # its designated attempt is a finished wrong one half the time
    capped = rescues.select(records, uids, "m", 7, cap=50)
    assert len(capped) == 50 and {r["uid"] for r in capped} <= {r["uid"] for r in chosen}
    assert [r["uid"] for r in capped] == [u for u in uids if u in {r["uid"] for r in capped}]  # the run's order


def test_the_designated_attempt_does_not_depend_on_outcomes():
    """Changing the other attempts of an item changes neither which attempt is designated nor whether it qualifies."""
    base = rescues.select(_attempts("u", "wccccccc") + _attempts("v", "cccccccc"), ["u", "v"], "m", 3, 10)
    j = rescues.designated("m", "u", 8, 3)
    for outcomes in ("wwwwwwww", "tttttttt", "cccccccc"):
        alt = list(outcomes)
        alt[j] = "wccccccc"[j]
        again = rescues.select(_attempts("u", "".join(alt)), ["u"], "m", 3, 10)
        assert [r["sample"] for r in again] == [r["sample"] for r in base if r["uid"] == "u"]


def test_leave_one_out_is_unbiased_under_the_selection_and_biased_under_the_first_wrong_rule():
    """Simulated items with known chances: over the selected items, the mean leave-one-out pass rate equals the mean
    chance of a fresh attempt; selecting items for having any wrong attempt and showing the first overestimates it."""
    rng = np.random.default_rng(0)
    n = 30000
    p = rng.uniform(0, 1, n)  # chance of a correct answer
    t = rng.uniform(0, 0.2, n) * (1 - p)  # of a cut-off one; the rest are finished wrong answers
    u = rng.uniform(size=(n, 8))
    outcomes = np.where(u < p[:, None], "c", np.where(u < (p + t)[:, None], "t", "w"))
    uids = [f"u{i}" for i in range(n)]
    records = [r for i in range(n) for r in _attempts(uids[i], "".join(outcomes[i]))]
    by_uid = {u_: records[8 * i:8 * i + 8] for i, u_ in enumerate(uids)}
    chosen = rescues.select(records, uids, "m", 11, cap=n)
    index = {u_: i for i, u_ in enumerate(uids)}
    loo = np.array([np.divide(*rescues.leave_one_out(by_uid[r["uid"]], r["sample"])) for r in chosen])
    truth = np.array([p[index[r["uid"]]] for r in chosen])
    assert abs(loo.mean() - truth.mean()) < 0.006  # standard error about 0.002
    naive = [i for i in range(n) if "w" in outcomes[i]]  # any finished wrong attempt; show the first
    naive_loo = np.array([np.divide(*rescues.leave_one_out(by_uid[uids[i]], list(outcomes[i]).index("w")))
                          for i in naive])
    assert naive_loo.mean() - p[naive].mean() > 0.03


def test_the_different_request_is_the_alternatives_stages_own():
    mcfg = method.load_config("configs/method.yaml")
    request = rescues.different_request(mcfg)
    assert request.startswith("Solve the problem again by a genuinely different method.")
    assert request in mcfg["alternatives"]["prompt"] and "{" not in request
    cfg = rescues.load_config("configs/rescues.yaml")
    assert set(rescues.requests(cfg, mcfg)) == set(rescues.CONDITIONS)
