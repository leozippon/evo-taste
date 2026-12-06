"""A member's life: it starts as the base model, then learns step by step from its own attempts, is probed at fixed
steps, and resumes from its last checkpoint after any stop.

A member lives in runs/<run>/members/<id>/; its state.json is rewritten only at checkpoints and is the commit point
for resume. Every sampling request carries a seed derived from the member's seed and the request's place (step,
problem), so two members differ by construction and a rerun is as reproducible as the sampler allows.
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch

from evotaste import config
from evotaste.open_tasks import problems, roles
from evotaste.open_tasks.harness import SCORING, score_attempts
from evotaste.prompts import check_template, prompt_ids
from evotaste.records import append_jsonl, filter_jsonl, now, read_json, read_jsonl, write_json, write_jsonl_gz
from evotaste.sampler import Request, Sample
from evotaste.seeds import stable_seed
from evotaste.trainer import (MemberWeights, NonFiniteError, Sequence, advantages, gpu_processes, length_returns,
                              load_optimizer)

log = logging.getLogger(__name__)

# The limits of the policy-consistency check are the model profile's (`check`; what they separate:
# docs/dev/ENGINE_NOTES.md). A CUDA out-of-memory error in the trainer (a co-tenant took memory on the shared card) is
# retried from clean state: OOM_ATTEMPTS tries, OOM_WAIT_S apart (about 15 minutes in all), then the error propagates.
OOM_ATTEMPTS = 10
OOM_WAIT_S = 100


def check_sample(lengths: list[int], rollouts: int, min_tokens: int, min_rollouts: int) -> list[int]:
    """Rollouts (indices into the step's batch, problem-major) for the consistency check: the first rollout of each
    problem, then the second of each, and so on, until both minimums are met, or all of them. A token-based size keeps
    an isolated near-tie token (about 2 nats in bf16) from deciding the check when answers are short."""
    order = [j * rollouts + k for k in range(rollouts) for j in range(len(lengths) // rollouts)]
    sample, tokens = [], 0
    for i in order:
        if tokens >= min_tokens and len(sample) >= min_rollouts:
            break
        sample.append(i)
        tokens += lengths[i]
    return sample


def _check_passes(stats: dict, limits: config.Check) -> bool:
    deviation = abs(stats["deviation"])  # negative when the base model was served: its samples are unlikely to the member
    return (stats["token_mean_abs"] <= limits.token_mean_abs + limits.token_mean_abs_per_deviation * deviation
            and stats["seq_abs_per_token"] <= limits.seq_abs_per_token + limits.seq_abs_per_token_per_deviation * deviation)


def retry_on_oom(policy, what: str, fn):
    """fn() with retries after CUDA out-of-memory errors. fn must not change anything before it succeeds (the
    trainer's scoring and updates copy a member's tensors and optimizer state in, and out only at the very end), so
    a retry computes exactly what an uninterrupted call would have."""
    for attempt in range(1, OOM_ATTEMPTS + 1):
        try:
            return fn()
        except torch.OutOfMemoryError as e:
            if attempt == OOM_ATTEMPTS:
                raise
            error = str(e).splitlines()[0]
        policy.release_memory()  # outside the except block, so that the failed frames' tensors are gone
        log.warning("%s: CUDA out of memory (attempt %d of %d: %s); retrying in %d s. GPU memory now:\n%s",
                    what, attempt, OOM_ATTEMPTS, error, OOM_WAIT_S, gpu_processes())
        time.sleep(OOM_WAIT_S)


class ConsistencyError(RuntimeError):
    """The trainer does not reproduce the sampler's log-probabilities: wrong or stale adapter, or a prompt mismatch."""


# What makes a step impossible for the member itself, as opposed to the machine: its update is tried once more on
# fresh attempts, and a second such failure in a row is the member's (Member.step_failed).
FAULTS = (ConsistencyError, NonFiniteError)


class Run:
    """Shared context of one prepared run directory. The worker attaches `policy` and `sampler`."""

    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        if not (self.dir / "prepared.json").exists():
            raise SystemExit(f"{self.dir} is not prepared; run `python -m evotaste.worker prepare` first")
        self.cfg = config.load(self.dir / "config.yaml")
        scoring = read_json(self.dir / "prepared.json")["scoring"]
        if scoring != SCORING:
            raise SystemExit(f"{self.dir} is at scoring version {scoring}, this code at {SCORING}: their scores do not "
                             "mean the same. Continue the run with the code it was made by, or record its move to "
                             "this version with `python -m evotaste.worker adopt`")
        self.tokenizer = self.load_tokenizer()
        check_template(self.tokenizer, self.cfg.profile.thinking_switch, self.cfg.model)
        self.policy = None
        self.sampler = None
        self.prompt = lru_cache(maxsize=4096)(lambda question: prompt_ids(self.tokenizer, question))

    def load_tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(config.model_dir(self.cfg.profile), local_files_only=True)

    @property
    def fixed(self) -> tuple[dict, ...]:
        """The run's fixed problems: what evaluation runs on."""
        return problems.fixed(self.dir)

    @property
    def probed(self) -> tuple[dict, ...]:
        """The fixed problems a probe uses: all of them, or the settings chosen when the run was prepared."""
        return problems.probe(self.dir)

    @property
    def base_probe(self) -> dict:
        return read_json(self.dir / "base" / "probe_summary.json")


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def summarize(records: list[dict]) -> dict:
    """What a set of attempts shows (a probe, a step's rollouts, a label's evaluation): the mean reward and the share
    of valid programs, overall, by role and by family; the share cut off at the token limit and the mean length.
    Validity is reported next to every score, so that writing a program that runs is not mistaken for solving
    better."""
    def by(key: str, what: str) -> dict:
        return {x: _mean(r[what] for r in records if r[key] == x) for x in sorted({r[key] for r in records})}

    return {"n": len(records), "score": _mean(r["reward"] for r in records),
            "valid": _mean(r["valid"] for r in records), "score_by_role": by("role", "reward"),
            "valid_by_role": by("role", "valid"), "score_by_family": by("family", "reward"),
            "truncated": _mean(r["finish_reason"] != "stop" for r in records),
            "completion_tokens": _mean(r["completion_tokens"] for r in records)}


def attempt_records(pairs: list[tuple[dict, Sample]]) -> list[dict]:
    """One record per (problem, sample), all scored in one batch: the problem's id, family and role, the sample, and
    the harness's record of its program (harness.score_attempts)."""
    scored = score_attempts([(problem, sample.text, sample.finish_reason) for problem, sample in pairs])
    return [{"problem": p["id"], "family": p["family"], "role": roles()[p["family"]], "text": s.text,
             "completion_tokens": len(s.token_ids), "finish_reason": s.finish_reason, "logprob": s.logprob, **a}
            for (p, s), a in zip(pairs, scored)]


def rollout_records(batch: list[dict], samples: list[list[Sample]]) -> tuple[list[dict], float]:
    """The records of a step's rollouts (problem-major) and the seconds their scoring took: what `Member.update`
    learns from."""
    t0 = time.perf_counter()
    flat = attempt_records([(problem, s) for problem, group in zip(batch, samples) for s in group])
    return flat, time.perf_counter() - t0


def probe_requests(model: str, run: Run, *seed_parts) -> list[Request]:
    """One sample per probed problem; problem i of them is drawn with seed stable_seed("probe", *seed_parts, i)."""
    return [Request(model, run.prompt(p["question"]), 1, run.cfg.probes.max_tokens,
                    stable_seed("probe", *seed_parts, i)) for i, p in enumerate(run.probed)]


@dataclass
class State:
    id: str
    seed: int
    status: str = "new"  # new (no checkpoint) | active | done | failed
    step: int = 0  # updates completed (in state.json: at the last checkpoint)
    probes: list = field(default_factory=list)  # probe summaries up to the last checkpoint
    failure: dict | None = None  # a failed member's {step, reason}


def load_state(run_dir: Path, member_id: str) -> State | None:
    path = Path(run_dir) / "members" / member_id / "state.json"
    return State(**read_json(path)) if path.exists() else None


class Member:
    def __init__(self, run: Run, member_id: str):
        self.run = run
        self.spec = run.cfg.member(member_id)
        self.training = run.cfg.training_of(self.spec)
        self.dir = run.dir / "members" / member_id
        self.state = load_state(run.dir, member_id) or State(member_id, self.spec.seed)
        if self.state.seed != self.spec.seed:
            raise RuntimeError(f"{self.dir}: started with seed {self.state.seed}, the config says {self.spec.seed}")
        self.weights: MemberWeights | None = None
        self.version: str | None = None  # adapter version currently served for this member
        self.fault: str | None = None  # why the current step could not be made at its first try, if so

    def __repr__(self):
        return f"Member({self.state.id}, step {self.state.step}, {self.state.status})"

    @property
    def id(self) -> str:
        return self.state.id

    @property
    def finished(self) -> bool:
        """Its course is over: completed, or failed. A failed member is never advanced again."""
        return self.state.status in ("done", "failed")

    def checkpoint_dir(self, step: int) -> Path:
        return self.dir / "checkpoints" / f"step_{step:06d}"

    # -- start and resume ----------------------------------------------------------------------------------------
    def restore(self) -> None:
        """A member without a checkpoint starts from scratch: fresh LoRA tensors from its seed (B = 0, so it is the
        base model). Any other is brought back to its last checkpoint: records of later steps are discarded and the
        weights and optimizer state loaded from it."""
        if self.finished:
            return
        s = self.state.step
        if self.state.status == "new":
            for sub in ("rollouts", "probes", "checkpoints"):
                shutil.rmtree(self.dir / sub, ignore_errors=True)
            (self.dir / "history.jsonl").unlink(missing_ok=True)
            self.weights = self.run.policy.new_member(self.state.seed)
            return
        filter_jsonl(self.dir / "history.jsonl", lambda r: r["step"] < s)
        for path in (self.dir / "rollouts").glob("step_*"):
            if int(path.name[5:11]) >= s:
                path.unlink()
        for path in (self.dir / "probes").glob("step_*"):
            if int(path.name[5:11]) > s:
                path.unlink()
        for path in (self.dir / "checkpoints").iterdir():
            if path.name.endswith(".tmp") or int(path.name[5:11]) > s:
                shutil.rmtree(path)
        ckpt = self.checkpoint_dir(s)
        optimizer = load_optimizer(ckpt / "optimizer.pt")
        updated = any(r["sequences"] > 0 for r in read_jsonl(self.dir / "history.jsonl"))
        if optimizer is None and updated:  # a lost file must not silently restart AdamW
            raise RuntimeError(f"{ckpt}: optimizer.pt is missing, but {self.id} has made updates before step {s}")
        self.weights = MemberWeights(self.run.policy.load_adapter(ckpt), optimizer)
        log.info("%s resumed from %s", self.id, ckpt)

    def publish(self) -> dict:
        """Hand the current weights to the sampler as a new adapter version (bf16, as vLLM serves them); returns the
        seconds spent saving, loading, unloading the previous version and removing its directory."""
        self.version, parts = self.run.sampler.publish(
            self.id, lambda path: self.run.policy.save_adapter(self.weights, path, torch.bfloat16))
        return parts

    def retire(self) -> None:
        self.run.sampler.retire(self.id)
        self.version = None

    # -- a step --------------------------------------------------------------------------------------------------
    def step_problems(self) -> list[dict]:
        """The member's batch at its current step: the step of the run's training stream, every member's alike."""
        return list(problems.stream(self.run.dir, self.state.step))

    def rollout_requests(self, batch: list[dict]) -> list[Request]:
        return [Request(self.version, self.run.prompt(p["question"]), self.training.rollouts, self.training.max_tokens,
                        stable_seed("rollout", self.state.seed, self.state.step, j)) for j, p in enumerate(batch)]

    def update(self, batch: list[dict], samples: list[list[Sample]], scored: tuple[list[dict], float],
               generate_s: float, batch_members: int) -> None:
        """One update on this step's rollouts, with their records as `rollout_records` scored them: each attempt is
        weighted by its return (the reward less the length deduction) relative to the member's other attempts at the
        same problem. Then publish the new weights, record the step and advance the step counter."""
        t, policy, tr = self.state.step, self.run.policy, self.training
        flat, score_s = scored
        seqs, sampler_lps, records, groups = [], [], [], 0
        for j, (problem, group) in enumerate(zip(batch, samples)):
            recs, flat = flat[:len(group)], flat[len(group):]
            returns = length_returns([r["reward"] for r in recs], [r["completion_tokens"] for r in recs],
                                     tr.max_tokens, tr.length.free, tr.length.slope)
            weights = advantages(returns)
            groups += any(w != 0.0 for w in weights)
            prompt = self.run.prompt(problem["question"])
            for k, (s, r, g, w) in enumerate(zip(group, recs, returns, weights)):
                seqs.append(Sequence(prompt, s.token_ids, w))
                sampler_lps.append(s.token_logprobs)
                records.append({"step": t, "position": j, "attempt": k, **r, "return": g, "weight": w})
        t0 = time.perf_counter()
        check = retry_on_oom(policy, f"{self.id} step {t} check",
                             lambda: self.consistency_check(seqs, sampler_lps, tr.rollouts))
        check_s = time.perf_counter() - t0
        stats = retry_on_oom(policy, f"{self.id} step {t} update", lambda: policy.update(self.weights, seqs, tr.lr))
        publish = self.publish()
        t0 = time.perf_counter()
        write_jsonl_gz(self.dir / "rollouts" / f"step_{t:06d}.jsonl.gz", records)
        summary = summarize(records)
        append_jsonl(self.dir / "history.jsonl", {
            "step": t, "time": now(), "version": self.version, "reward": summary["score"],
            "return": _mean(r["return"] for r in records), "valid": summary["valid"],
            "reward_by_family": summary["score_by_family"], "completion_tokens": summary["completion_tokens"],
            "truncated": summary["truncated"], "groups": groups, "problems": len(batch), **stats, "check": check,
            "timing": {"generate_s": round(generate_s, 3), "batch_members": batch_members,
                       "score_s": round(score_s, 3), "check_s": round(check_s, 3), "update_s": stats["update_s"],
                       "publish_s": round(sum(publish.values()), 3), "publish": publish,
                       "write_s": round(time.perf_counter() - t0, 3)}})
        self.state.step, self.fault = t + 1, None

    def step_failed(self, error: Exception) -> None:
        """The step's update could not be made (one of FAULTS; the member is as it was before it). The first time, the
        adapter is published afresh, which rules out a serving fault, and the step will be tried again on freshly
        generated attempts; a second failure in a row is the member's own: it has failed."""
        if self.fault is None:
            self.fault = f"{type(error).__name__}: {error}"
            log.warning("%s step %d could not be made (%s); it will be tried once more", self.id, self.state.step,
                        self.fault)
            self.publish()
        else:
            self.fail(f"step {self.state.step} could not be made twice: {type(error).__name__}: {error}")

    def fail(self, reason: str) -> None:
        """The member has failed: it stops for good, recorded with the step and the reason, with the weights it has.
        It is neither rescued nor replaced, and it stays in the population with its last kept adapter."""
        self.state.status, self.state.failure = "failed", {"step": self.state.step, "reason": reason}
        log.warning("%s failed at step %d: %s", self.id, self.state.step, reason)
        self.commit()

    def consistency_check(self, seqs: list[Sequence], sampler_lps: list[list[float]], rollouts: int) -> dict:
        """Re-score part of the batch with the trainer; fail loudly unless it matches the sampler within the model
        profile's limits.

        A wrong, stale or swapped adapter shifts every token, so it fails on any sample and again on the whole batch;
        a failure caused by a few near-tie tokens is diluted when the check is repeated on all rollouts of the step,
        which happens once before raising."""
        cfg, limits = self.run.cfg.trainer, self.run.cfg.profile.check
        sample = check_sample([len(s.completion) for s in seqs], rollouts, cfg.check_tokens, cfg.check_rollouts)
        stats = self._check_stats(seqs, sampler_lps, sample)
        if not _check_passes(stats, limits) and len(sample) < len(seqs):
            log.warning("%s step %d: consistency check failed on a sample %s; repeating on all %d rollouts",
                        self.id, self.state.step, stats, len(seqs))
            stats = {**self._check_stats(seqs, sampler_lps, list(range(len(seqs)))), "first_attempt": stats}
            log.warning("%s step %d: consistency check on all rollouts %s", self.id, self.state.step,
                        {k: v for k, v in stats.items() if k != "first_attempt"})
        if not _check_passes(stats, limits):
            raise ConsistencyError(f"{self.id} step {self.state.step} ({self.version}): trainer and sampler "
                                   f"log-probabilities disagree beyond the noise: {stats}")
        return stats

    def _check_stats(self, seqs: list[Sequence], sampler_lps: list[list[float]], idx: list[int]) -> dict:
        """The check's measures on the rollouts `idx`, and the member's deviation on them: the mean over their
        tokens of log p_member - log p_base, the weights that sampled them against the adapter-free model."""
        chosen = [seqs[i] for i in idx]
        ours, base = self.run.policy.logprobs(self.weights, chosen), self.run.policy.base_logprobs(chosen)
        token_abs, seq_abs, tokens, deviation = 0.0, [], 0, 0.0
        for i, lp, b in zip(idx, ours, base):
            theirs = torch.tensor(sampler_lps[i], dtype=torch.float32)
            token_abs += float((lp - theirs).abs().sum())
            seq_abs.append(abs(float(lp.sum() - theirs.sum())))
            tokens += len(lp)
            deviation += float((lp - b).sum())
        return {"rollouts": len(idx), "tokens": tokens, "token_mean_abs": round(token_abs / tokens, 5),
                "seq_mean_abs": round(sum(seq_abs) / len(seq_abs), 4),
                "seq_abs_per_token": round(sum(seq_abs) / tokens, 5), "deviation": round(deviation / tokens, 5)}

    # -- probes and checkpoints ----------------------------------------------------------------------------------
    def probe_due(self) -> bool:
        return self.state.step % self.run.cfg.probes.every == 0 or self.state.step >= self.training.steps

    def checkpoint_due(self, every: int) -> bool:
        return self.state.step % every == 0

    def probe_requests(self) -> list[Request]:
        return probe_requests(self.version, self.run, self.state.seed, self.state.step)

    def finish_probe(self, samples: list[list[Sample]]) -> None:
        """Record the probe at the current step, apply the failure rule, write the checkpoint (which keeps this
        step's adapter) and commit the state. A member whose probe score on the training families is below half the
        base model's at two consecutive probes has failed."""
        s = self.state.step
        records = [{"step": s, **r} for r in attempt_records([(p, g[0]) for p, g in zip(self.run.probed, samples)])]
        write_jsonl_gz(self.dir / "probes" / f"step_{s:06d}.jsonl.gz", records)
        summary = {"step": s, "time": now(), **summarize(records)}
        floor = 0.5 * self.run.base_probe["score_by_role"]["training"]
        low = [p["step"] for p in (*self.state.probes[-1:], summary) if p["score_by_role"]["training"] < floor]
        self.state.probes.append(summary)
        if len(low) == 2:
            self.state.status = "failed"
            self.state.failure = {"step": s, "reason": "probe score on the training families below half the base "
                                                       f"model's ({floor:.3f}) at steps {low[0]} and {low[1]}"}
            log.warning("%s failed at step %d: %s", self.id, s, self.state.failure["reason"])
        else:
            self.state.status = "done" if s >= self.training.steps else "active"
        self.commit()
        log.info("%s probe at step %d: score %s, valid %s", self.id, s,
                 {k: round(v, 3) for k, v in summary["score_by_role"].items()},
                 {k: round(v, 3) for k, v in summary["valid_by_role"].items()})

    def light_checkpoint(self) -> None:
        """What resume needs (adapter, optimizer, state) at the current step, without a probe."""
        self.commit()
        log.info("%s light checkpoint at step %d", self.id, self.state.step)

    def commit(self) -> None:
        """Write the checkpoint of the current step (fp32 adapter and optimizer state: exact resume), then state.json,
        the commit point; then keep only what is still needed: the adapters of the probe steps (evaluation may name
        them) and the current checkpoint, which alone keeps its optimizer state. A step is committed once, with one
        exception: a member that fails at a step it could not make, which has the weights and optimizer state of
        that step's checkpoint if there is one. That checkpoint is kept as it is and only the state is written, so
        that no kill can leave the committed step without its checkpoint."""
        final = self.checkpoint_dir(self.state.step)
        if not final.exists():
            tmp = final.with_name(final.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            self.run.policy.save_adapter(self.weights, tmp)
            if self.weights.optimizer is not None:
                torch.save(self.weights.optimizer, tmp / "optimizer.pt")
            tmp.rename(final)
        elif self.state.status != "failed":
            raise RuntimeError(f"{final} exists: step {self.state.step} of {self.id} is committed already")
        write_json(self.dir / "state.json", dataclasses.asdict(self.state))
        probe_steps = {p["step"] for p in self.state.probes}
        for path in (self.dir / "checkpoints").glob("step_*"):
            if path == final or path.name.endswith(".tmp"):
                continue
            if int(path.name[5:11]) in probe_steps:
                (path / "optimizer.pt").unlink(missing_ok=True)
            else:
                shutil.rmtree(path)
