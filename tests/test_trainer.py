"""Advantages, the update, row packing and base log-probabilities, on a tiny random Qwen3 model."""

import random

import pytest
import torch

from evotaste.trainer import Sequence, advantages, build_rows
from tests.conftest import make_policy, random_groups


def test_equal_credits_contribute_nothing():
    rng = random.Random(0)
    for _ in range(500):  # values whose float mean differs from each of them
        v = rng.choice([0.7, 0.1, 1.0 - 0.25 * rng.random(), -0.25 * rng.random()])
        assert advantages([v] * 4) == [0.0] * 4


def test_weights_are_proportional_to_the_difference_of_credits():
    credits = [0.0, 0.0, 0.0625, 0.125]
    w = advantages(credits)
    assert w == pytest.approx([(c - 0.046875) / 0.5 for c in credits]) and abs(sum(w)) < 1e-12
    assert w[3] - w[2] == pytest.approx((w[3] - w[0]) / 2)
    assert advantages([0.5, -0.2]) == pytest.approx([0.7, -0.7])  # a group of two episodes: opposite weights
    assert advantages([1.0, 0.0, 0.0, 0.0]) == [1.5, -0.5, -0.5, -0.5]  # a full difference keeps a full-size weight
    close = advantages([0.71, 0.70, 0.70, 0.70])  # two valid programs 0.01 apart: far from a valid one against a crash
    assert close[0] == pytest.approx(0.015) and max(advantages([0.7, 0.0, 0.7, 0.7])) == pytest.approx(0.35)


def _seq_logprobs(policy, member, seqs):
    return [float(lp.sum()) for lp in policy.logprobs(member, seqs)]


def test_update_raises_what_scored_above_the_group_and_lowers_what_scored_below(base_model):
    policy = make_policy(base_model)
    member = policy.new_member(seed=1)
    prompt = [3, 14, 15, 92, 65, 35]
    completions = [[10, 11, 12, 13], [20, 21, 22], [30, 31, 32, 33, 34], [40, 41]]
    rewards = [0.9, 0.0, 0.7, 0.3]
    seqs = [Sequence(prompt, c, w) for c, w in zip(completions, advantages(rewards))]
    before = _seq_logprobs(policy, member, seqs)
    stats = policy.update(member, seqs, lr=1e-3)
    after = _seq_logprobs(policy, member, seqs)
    assert stats["sequences"] == 4 and stats["tokens"] == 14
    for s, b, a in zip(seqs, before, after):
        assert (a > b) if s.weight > 0 else (a < b), (rewards, before, after)


def test_zero_weights_change_nothing(base_model):
    policy = make_policy(base_model)
    member = policy.new_member(seed=4)
    snapshot = {k: v.clone() for k, v in member.lora.items()}
    seqs = [Sequence(s.prompt, s.completion, 0.0) for s in random_groups(seed=5)]
    assert policy.update(member, seqs, lr=1e-2)["sequences"] == 0
    assert all(torch.equal(snapshot[k], member.lora[k]) for k in snapshot) and member.optimizer is None


def _captured_grads(policy, member, seqs):
    """(the update's statistics, its gradients before the optimizer step)."""
    captured = {}
    policy._step = lambda _m, _o: captured.update({n: p.grad.clone() for n, p in policy.params.items()}) or {
        "grad_norm": 0.0}
    return policy.update(member, seqs, 1e-3), captured


def _assert_full_forward_loss(policy, member, seqs):
    """The update's loss and gradients are those of an ordinary full forward of every weighted sequence by itself."""
    weighted = [s for s in seqs if s.weight != 0.0]
    policy._activate(member)
    ref_loss = -sum(s.weight * policy.model(input_ids=torch.tensor([s.prompt + s.completion])).logits[
        0, len(s.prompt) - 1:-1].float().log_softmax(-1).gather(1, torch.tensor(s.completion)[:, None]).sum()
        for s in weighted) / sum(len(s.completion) for s in weighted)
    ref_loss.backward()
    ref = {n: p.grad.clone() for n, p in policy.params.items()}
    stats, ours = _captured_grads(policy, member, seqs)
    assert stats["loss"] == pytest.approx(ref_loss.item(), abs=1e-5) and stats["sequences"] == len(weighted)
    for name in ref:
        torch.testing.assert_close(ours[name], ref[name], rtol=1e-4, atol=1e-6)
    assert max(g.abs().max() for g in ref.values()) > 1e-4


@pytest.mark.parametrize("shared_prefix", [True, False])
def test_the_loss_is_the_weighted_log_likelihood_per_token_of_the_weighted_sequences(base_model, shared_prefix):
    policy = make_policy(base_model, shared_prefix=shared_prefix, token_budget=40)
    member = policy.new_member(seed=7, b_std=0.1)
    seqs = random_groups(n_prompts=4, k=3, seed=3)
    for s in seqs[::4]:
        s.weight = 0.0  # takes no part, and does not count in the normalisation
    _assert_full_forward_loss(policy, member, seqs)


@pytest.mark.parametrize("shared_prefix", [True, False])
def test_rows_of_a_conversation_above_the_budget_stand_alone_with_the_gradient_of_a_full_forward(base_model,
                                                                                               shared_prefix):
    """The rows of an episode: each turn's prompt is the conversation before it, so later rows are longer than the
    token budget, and each of those is a micro-batch of its own."""
    rng = random.Random(5)
    policy = make_policy(base_model, shared_prefix=shared_prefix, token_budget=48)
    member = policy.new_member(seed=7, b_std=0.1)
    conversation, seqs = [rng.randrange(96) for _ in range(12)], []
    for turn, weight in enumerate((0.4, -0.3, 0.0, 0.7)):
        answer = [rng.randrange(96) for _ in range(10 + 5 * turn)]
        seqs.append(Sequence(list(conversation), answer, weight))
        conversation += answer + [rng.randrange(96) for _ in range(8)]  # the answer, then the feedback
    batches = policy._batches(seqs)
    assert sorted(len(r.ids) for b in batches for r in b) == [22, 45, 73, 106]  # two rows above the budget of 48
    assert all(len(b) == 1 for b in batches if len(b[0].ids) > 48)
    _assert_full_forward_loss(policy, member, seqs)


def test_rows_respect_the_token_budget():
    prompt = list(range(10))
    seqs = [Sequence(prompt, [1] * n) for n in (30, 30, 5, 5, 60)]
    rows = build_rows(seqs, shared_prefix=True, token_budget=50)
    assert [[i for i, _, _ in r.spans] for r in rows] == [[0], [1, 2, 3], [4]]
    assert all(len(r.ids) <= 50 for r in rows[:2]) and len(rows[2].ids) == 70  # one long completion stands alone
    assert [r.seg[-1] for r in rows] == [1, 3, 1]


def test_shared_prefix_equals_plain(base_model):
    """Packing a prompt's completions behind one copy of the prompt gives the plain path's log-probabilities and
    gradients, also when the token budget splits a prompt's completions over several rows."""
    plain = make_policy(base_model, shared_prefix=False, token_budget=20)
    shared = make_policy(base_model, shared_prefix=True, token_budget=20)
    member = plain.new_member(seed=6, b_std=0.1)  # non-zero B: the LoRA path contributes to the gradients
    seqs = random_groups(n_prompts=4, k=3, seed=7)
    assert len(build_rows(seqs, True, 20)) > 4  # some prompt's completions are split
    for a, b in zip(plain.logprobs(member, seqs), shared.logprobs(member, seqs)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    (loss_a, grads_a), (loss_b, grads_b) = (_captured_grads(policy, member, seqs) for policy in (plain, shared))
    assert loss_a["loss"] == pytest.approx(loss_b["loss"], abs=1e-5)
    for name in grads_a:
        torch.testing.assert_close(grads_a[name], grads_b[name], rtol=1e-4, atol=1e-6)


def test_logprobs_match_full_forward(base_model):
    """The completion-only LM head returns exactly the log-softmax of the model's ordinary full forward."""
    policy = make_policy(base_model, shared_prefix=True)
    member = policy.new_member(seed=8, b_std=0.1)
    seqs = random_groups(n_prompts=2, k=2, seed=9)
    ours = policy.logprobs(member, seqs)
    with torch.no_grad():
        for s, lp in zip(seqs, ours):
            ids = torch.tensor([s.prompt + s.completion])
            logits = policy.model(input_ids=ids).logits[0, len(s.prompt) - 1:-1].float()
            ref = logits.log_softmax(-1).gather(1, torch.tensor(s.completion)[:, None])[:, 0]
            torch.testing.assert_close(lp, ref, rtol=1e-5, atol=1e-5)


def test_base_logprobs_are_the_adapter_free_model(base_model):
    policy = make_policy(base_model)
    seqs = random_groups(seed=10)
    zero_b = policy.new_member(seed=1)  # B = 0: the member is the base model
    perturbed = policy.new_member(seed=1, b_std=0.1)
    policy._activate(perturbed)  # whatever is active, the base pass ignores it
    for a, b, c in zip(policy.base_logprobs(seqs), policy.logprobs(zero_b, seqs), policy.logprobs(perturbed, seqs)):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
        assert not torch.allclose(a, c, atol=1e-3)
    assert all(p.requires_grad for p in policy.params.values())  # the adapter is trainable again afterwards
