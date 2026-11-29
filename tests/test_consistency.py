"""The policy-consistency check: robust to isolated near-tie tokens in short answers, strict on broad shifts."""

import random
from types import SimpleNamespace

import pytest
import torch

from evotaste import config
from evotaste.member import ConsistencyError, Lineage, Member, check_sample
from evotaste.trainer import Sequence
from tests.conftest import TINY_PROFILE

PROMPTS, K, LENGTH = 128, 4, 15  # terse answers: 15 tokens per rollout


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


def check(planted_fn, tmp_path):
    rng = random.Random(0)
    n = PROMPTS * K
    seqs = [Sequence([i], [rng.randrange(1000) for _ in range(LENGTH)], 0.0) for i in range(n)]
    sampler = [[-rng.random() for _ in range(LENGTH)] for _ in range(n)]
    noise = [torch.tensor([rng.gauss(0, 0.006) for _ in range(LENGTH)]) for _ in range(n)]
    planted = [noise[i] + planted_fn(i) for i in range(n)]
    cfg = config.parse({"name": "t", "model": "m", "seed": 0, "profile": TINY_PROFILE, "amplification": {"rollouts": K},
                        "seeding": {"method": "none"}, "strata": {"path": "strata.tsv", "sha256": "0" * 64},
                        "members": [{"id": "m0", "seed": 1}]}, set())
    run = SimpleNamespace(dir=tmp_path, cfg=cfg, policy=StubPolicy(sampler, planted))
    member = Member(run, Lineage("m0", "m0", 0, None, 1, status="active"))
    return member.consistency_check(seqs, sampler, K)


def one_token(i, nats=3.0):
    d = torch.zeros(LENGTH)
    if i == 0:  # the first rollout of the first prompt: always in the sample
        d[3] = nats
    return d


def test_sample_is_token_based():
    lengths = [LENGTH] * (PROMPTS * K)
    sample = check_sample(lengths, K, 3000, 8)
    assert len(sample) == 200 and sample[:3] == [0, 4, 8] and sample[128] == 1  # then second rollouts
    assert check_sample([600] * 16, 4, 3000, 8) == [0, 4, 8, 12, 1, 5, 9, 13]  # long answers: minimum rollouts
    assert len(check_sample([5] * 16, 4, 3000, 8)) == 16  # a small batch: all of it


def test_single_near_tie_token_in_short_answers_passes(tmp_path):
    stats = check(one_token, tmp_path)
    assert stats["tokens"] >= 3000 and "first_attempt" not in stats


def test_uniform_shift_fails(tmp_path):
    with pytest.raises(ConsistencyError):
        check(lambda i: torch.full((LENGTH,), 0.1), tmp_path)


def test_clustered_near_ties_are_resolved_on_the_whole_batch(tmp_path):
    stats = check(lambda i: one_token(0, 3.0) if i % K == 0 and i < 80 else torch.zeros(LENGTH), tmp_path)
    assert stats["first_attempt"]["seq_abs_per_token"] > 0.015  # 20 planted tokens fail the 3,000-token sample
    assert stats["rollouts"] == PROMPTS * K and stats["seq_abs_per_token"] <= 0.015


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
    n = PROMPTS * K
    seqs = [Sequence([i], [rng.randrange(1000) for _ in range(LENGTH)], 0.0) for i in range(n)]
    sampler = [[-rng.random() for _ in range(LENGTH)] for _ in range(n)]
    gaps = [torch.tensor([rng.gauss(0, 0.006) for _ in range(LENGTH)]) + gap for _ in range(n)]
    cfg = config.parse({"name": "t", "model": "m", "seed": 0, "profile": {**TINY_PROFILE, "check": check},
                        "amplification": {"rollouts": K}, "seeding": {"method": "none"},
                        "strata": {"path": "strata.tsv", "sha256": "0" * 64}, "members": [{"id": "m0", "seed": 1}]},
                       set())
    run = SimpleNamespace(dir=tmp_path, cfg=cfg, policy=ServedPolicy(sampler, gaps, deviation))
    return Member(run, Lineage("m0", "m0", 0, None, 1, status="active")).consistency_check(seqs, sampler, K)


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
