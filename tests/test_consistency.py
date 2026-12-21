"""The policy-consistency check: one row of each problem, robust to an isolated near-tie token, strict on broad
shifts."""

import random
from types import SimpleNamespace

import pytest
import torch

from evotaste import config
from evotaste.member import ConsistencyError, Member, check_rows
from evotaste.trainer import Sequence
from tests.conftest import TINY_PROFILE

PROBLEMS, EPISODES, TURNS, LENGTH = 12, 2, 4, 300  # a step's rows: problem-major, then episode, then turn
ROWS = PROBLEMS * EPISODES * TURNS


class StubPolicy:
    """Returns the sampler's log-probabilities plus planted discrepancies, as the trainer would with them."""

    def __init__(self, sampler_lps, planted):
        self.sampler_lps, self.planted = sampler_lps, planted

    def logprobs(self, _weights, seqs):
        out = []
        for s in seqs:
            i = s.prompt[0]
            out.append(torch.tensor(self.sampler_lps[i], dtype=torch.float32) + self.planted[i])
        return out

    def base_logprobs(self, seqs):  # the base model agrees with the sampler: a member's deviation is what is planted
        return [torch.tensor(self.sampler_lps[s.prompt[0]], dtype=torch.float32) for s in seqs]


def check(planted_fn, tmp_path, step=0):
    rng = random.Random(0)
    seqs = [Sequence([i], [rng.randrange(1000) for _ in range(LENGTH)], 0.0) for i in range(ROWS)]
    sampler = [[-rng.random() for _ in range(LENGTH)] for _ in range(ROWS)]
    noise = [torch.tensor([rng.gauss(0, 0.006) for _ in range(LENGTH)]) for _ in range(ROWS)]
    planted = [noise[i] + planted_fn(i) for i in range(ROWS)]
    run = SimpleNamespace(dir=tmp_path, cfg=_config(TINY_PROFILE), policy=StubPolicy(sampler, planted))
    return Member(run, "m0").consistency_check(seqs, sampler, check_rows(PROBLEMS, EPISODES, TURNS, step))


def _config(profile):
    return config.parse({"name": "t", "model": "m", "seed": 0, "fixed_seed": 0, "profile": profile,
                         "episode": {"turns": TURNS, "max_tokens": LENGTH, "context": 32768, "system": "s"},
                         "training": {"steps": 1, "problems": PROBLEMS, "episodes": EPISODES, "lr": 1e-4, "keep": [1]},
                         "probes": {"every": 1, "episodes": 1}, "members": [{"id": "m0", "seed": 1}]})


def test_the_check_takes_one_row_of_each_problem_and_every_turn_in_turn():
    rows = check_rows(PROBLEMS, EPISODES, TURNS, 0)
    assert [(i // (EPISODES * TURNS), i // TURNS % EPISODES, i % TURNS + 1) for i in rows] == [
        (j, 0, j % TURNS + 1) for j in range(PROBLEMS)]  # (problem, episode, turn): the first episode's
    for j in range(PROBLEMS):  # over as many steps as turns, a problem's position is checked at every turn once
        assert sorted(check_rows(PROBLEMS, EPISODES, TURNS, t)[j] % TURNS for t in range(TURNS)) == list(range(TURNS))


def test_single_near_tie_token_passes(tmp_path):
    first = check_rows(PROBLEMS, EPISODES, TURNS, 0)[0]
    stats = check(lambda i: torch.zeros(LENGTH).index_fill(0, torch.tensor([3]), 3.0 if i == first else 0.0),
                  tmp_path)
    assert (stats["rows"], stats["tokens"]) == (PROBLEMS, PROBLEMS * LENGTH)


def test_uniform_shift_fails(tmp_path):
    for step in range(TURNS):
        with pytest.raises(ConsistencyError):
            check(lambda i: torch.full((LENGTH,), 0.1), tmp_path, step)


class ServedPolicy:
    """The trainer of a member whose adapter moves every token by `deviation` from the base model, served with a gap
    of `gap` per token (plus noise) between sampler and trainer."""

    def __init__(self, sampler_lps, gap, deviation):
        self.sampler_lps, self.gap, self.deviation = sampler_lps, gap, deviation

    def logprobs(self, _weights, seqs):
        return [torch.tensor(self.sampler_lps[s.prompt[0]], dtype=torch.float32) + self.gap[s.prompt[0]] for s in seqs]

    def base_logprobs(self, seqs):
        return [x - self.deviation for x in self.logprobs(None, seqs)]


def served_check(tmp_path, gap, deviation, check):
    rng = random.Random(1)
    seqs = [Sequence([i], [rng.randrange(1000) for _ in range(LENGTH)], 0.0) for i in range(ROWS)]
    sampler = [[-rng.random() for _ in range(LENGTH)] for _ in range(ROWS)]
    gaps = [torch.tensor([rng.gauss(0, 0.006) for _ in range(LENGTH)]) + gap for _ in range(ROWS)]
    run = SimpleNamespace(dir=tmp_path, cfg=_config({**TINY_PROFILE, "check": check}),
                          policy=ServedPolicy(sampler, gaps, deviation))
    return Member(run, "m0").consistency_check(seqs, sampler, check_rows(PROBLEMS, EPISODES, TURNS, 0))


def test_limits_grow_with_the_member_s_deviation_but_still_catch_a_swap(tmp_path):
    absolute = {"token_mean_abs": 0.03, "seq_abs_per_token": 0.003}
    relative = {**absolute, "token_mean_abs_per_deviation": 0.04, "seq_abs_per_token_per_deviation": 0.02}
    # a correctly served adapter far from the base model: a systematic gap of 1% of its deviation of 0.4 per token
    with pytest.raises(ConsistencyError):
        served_check(tmp_path, 0.004, 0.4, absolute)
    stats = served_check(tmp_path, 0.004, 0.4, relative)
    assert stats["deviation"] == pytest.approx(0.4, abs=1e-4) and stats["seq_abs_per_token"] > 0.003
    # the base model served in its place: a gap as large as the deviation (here of either sign)
    for deviation in (0.4, -0.4):
        with pytest.raises(ConsistencyError):
            served_check(tmp_path, 0.4, deviation, relative)
    # near the base model the absolute parts alone decide, as before
    with pytest.raises(ConsistencyError):
        served_check(tmp_path, 0.004, 0.0, relative)
