"""A member's life: it starts as the base model, then learns step by step from its own attempts, is probed at fixed
steps, and resumes from its last committed step after any stop. One process advances one member.

A member lives in <run>/members/<id>/ (member_files lists its files by class). Every step is committed: its records,
then the one resumable checkpoint, then state.json, the only commit point, which names the checkpoint by its hashes.
A process takes a member by writing its token into `writer` and checks before every write that the token is still
its own, so of two processes on one member exactly one goes on. Every sampling request carries a seed derived from
the member's seed and the request's place (step, problem), so two members differ by construction and a step done
again after a stop is the same draw, as reproducible as the sampler allows.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch

from evotaste import config, paths
from evotaste.open_tasks import problems, roles
from evotaste.open_tasks.harness import SCORING, score_attempts
from evotaste.prompts import check_template, prompt_ids
from evotaste.records import append_jsonl, filter_jsonl, now, read_json, read_jsonl, write_json, write_jsonl_gz
from evotaste.sampler import Request, Sample
from evotaste.seeds import stable_seed
from evotaste.stages import sha256_file
from evotaste.trainer import (MemberWeights, NonFiniteError, Sequence, adapter_sha256, advantages, length_returns,
                              load_optimizer)

log = logging.getLogger(__name__)

# A process that takes a member waits this long before it touches the member's files, so that a process that held
# the member before, and checked its token just before a write, has made that write: no file of the member changes
# under the newcomer's feet. A process that stalls longer than this between its check and its write is not covered.
GRACE_S = 30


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

        return AutoTokenizer.from_pretrained(paths.model(self.cfg.model), local_files_only=True)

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


def course(cfg: config.RunConfig, spec: config.MemberSpec) -> dict:
    """What a member's course is, as the run's config gives it: its training settings and its adapter's shape. A
    member's state records it, and a state of another course is refused."""
    return json.loads(json.dumps({"training": dataclasses.asdict(cfg.training_of(spec)),
                                  "lora": dataclasses.asdict(cfg.lora)}))


@dataclass
class State:
    id: str
    seed: int
    course: dict  # course() when the member started
    status: str = "new"  # new (nothing committed) | active | done | failed
    step: int = 0  # updates committed
    probes: list = field(default_factory=list)  # the committed probes' summaries
    failure: dict | None = None  # a failed member's {step, reason}
    checkpoint: dict | None = None  # the hashes of the checkpoint of `step` (none at step 0: the member is the base model)


def load_state(run_dir: Path, member_id: str) -> State | None:
    path = Path(run_dir) / "members" / member_id / "state.json"
    if not path.exists():
        return None
    try:
        return State(**read_json(path))
    except (ValueError, TypeError) as e:
        raise SystemExit(f"{path} is unreadable ({type(e).__name__}: {e}): the member cannot be resumed") from None


def _step(name: str) -> int | None:
    """The step of a member's record or checkpoint name (step_TTTTTT...), or None for a name of no step (a file in
    the making, whose name starts with '.')."""
    return int(name[5:11]) if name.startswith("step_") else None


def member_files(run_dir: Path, member_id: str) -> dict[str, list[str]]:
    """A member's committed files by class, as paths relative to the run's directory:
    - resume: what resumes the member (state.json, writer, history.jsonl and the one checkpoint), never to be removed;
    - records: the steps' and probes' records, which no process of the member reads again once they are committed, so
      they may be copied away and removed while the member runs;
    - adapters: the adapters kept for evaluation (training.keep), which evaluation reads where they are."""
    run_dir = Path(run_dir)
    d, state = run_dir / "members" / member_id, load_state(run_dir, member_id)
    if state is None:
        return {"resume": [], "records": [], "adapters": []}

    def under(sub: str, keep) -> list[Path]:
        return sorted(p for p in (d / sub).glob("step_*/**/*" if sub in ("checkpoints", "adapters") else "step_*")
                      if p.is_file() and keep(_step(p.relative_to(d / sub).parts[0])))

    probed = {p["step"] for p in state.probes}
    kept = {s for s in config.load(run_dir / "config.yaml").training.keep if s <= state.step}
    resume = [p for p in (d / "state.json", d / "writer", d / "history.jsonl") if p.exists()]
    resume += under("checkpoints", lambda s: state.checkpoint is not None and s == state.step)
    records = under("rollouts", lambda s: s < state.step) + under("probes", lambda s: s in probed)
    return {cls: [str(p.relative_to(run_dir)) for p in files]
            for cls, files in (("resume", resume), ("records", records), ("adapters", under("adapters", kept.__contains__)))}


def _sync(path: Path) -> None:
    """Flush a file, or a directory with the files in it, to the disk."""
    for p in [*sorted(path.iterdir()), path] if path.is_dir() else [path]:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Member:
    def __init__(self, run: Run, member_id: str, token: str | None = None):
        self.run = run
        self.spec = run.cfg.member(member_id)
        self.training = run.cfg.training_of(self.spec)
        self.dir = run.dir / "members" / member_id
        self.token = token or uuid.uuid4().hex  # this process's hold on the member
        self.taken: float | None = None  # when it took the member (time.monotonic)
        self.state = State(member_id, self.spec.seed, course(run.cfg, self.spec))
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

    def adapter_dir(self, step: int) -> Path:
        return self.dir / "adapters" / f"step_{step:06d}"

    # -- holding the member --------------------------------------------------------------------------------------
    def take(self) -> None:
        """Take the member for this process: its token in `writer`. A process that held it before stops at its next
        write (mine)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json(self.dir / "writer", self.token)
        self.taken = time.monotonic()

    def mine(self) -> None:
        """Before every write: the member is still this process's. If another process has taken it since, this one
        stops at once, writing nothing more."""
        path = self.dir / "writer"
        holder = read_json(path) if path.exists() else None
        if holder != self.token:
            raise SystemExit(f"{self.id} was taken by another process (writer {holder}, this process {self.token}): "
                             "this one stops without writing")

    # -- start and resume ----------------------------------------------------------------------------------------
    def restore(self) -> None:
        """Bring the member back to its last committed step, after the grace period that lets a process that held it
        before finish the write it was in. Whatever a step in flight left (records, a checkpoint, a kept adapter, a
        probe, files in the making) is discarded, and the checkpoint is loaded only if it has the hashes the state
        names. Refused: an unreadable state, a state of another seed or course, a committed step without its history
        line, a checkpoint that is missing or differs."""
        wait = GRACE_S - (time.monotonic() - self.taken)
        if wait > 0:
            log.info("%s taken; waiting %.0f s before touching its files", self.id, wait)
            time.sleep(wait)
        self.mine()
        state = load_state(self.run.dir, self.id)
        if state is not None:
            if state.seed != self.spec.seed:
                raise SystemExit(f"{self.dir}: started with seed {state.seed}, the config says {self.spec.seed}")
            if state.course != self.state.course:
                raise SystemExit(f"{self.dir}: started on the course {state.course}, the config now gives "
                                 f"{self.state.course}")
            self.state = state
        if self.finished:
            return
        self.discard_leftovers()
        s = self.state.step
        committed = [r["step"] for r in read_jsonl(self.dir / "history.jsonl")]
        if committed != list(range(s)):
            raise SystemExit(f"{self.dir}: step {s} is committed, but the history holds the steps {committed}")
        if self.state.checkpoint is None:
            if s != 0:
                raise SystemExit(f"{self.dir}: step {s} is committed without a checkpoint")
            self.weights = self.run.policy.new_member(self.state.seed)  # B = 0: the base model
            return
        ckpt, expected = self.checkpoint_dir(s), self.state.checkpoint
        optimizer = ckpt / "optimizer.pt"
        found = {"adapter_sha256": adapter_sha256(ckpt) if (ckpt / "adapter_model.safetensors").exists() else None,
                 "optimizer_sha256": sha256_file(optimizer) if optimizer.exists() else None}
        if found != expected:
            raise SystemExit(f"{ckpt} is not the checkpoint state.json commits: it has {found}, the state names "
                             f"{expected}")
        self.weights = MemberWeights(self.run.policy.load_adapter(ckpt), load_optimizer(optimizer))
        log.info("%s resumed at step %d from %s", self.id, s, ckpt)

    def discard_leftovers(self) -> None:
        """Remove what is not committed: the records of the committed step and later (a probe's only if the state
        does not hold its summary), every checkpoint but the committed one, adapters kept after it, the history lines
        of the step in flight, and files in the making."""
        s, probed = self.state.step, {p["step"] for p in self.state.probes}
        kept = set(self.training.keep)
        committed = {"rollouts": lambda t: t is not None and t < s, "probes": lambda t: t in probed,
                     "checkpoints": lambda t: self.state.checkpoint is not None and t == s,
                     "adapters": lambda t: t is not None and t <= s and t in kept}
        for sub, keep in committed.items():
            for path in sorted((self.dir / sub).glob("*")) if (self.dir / sub).is_dir() else []:
                if not keep(_step(path.name)):
                    shutil.rmtree(path) if path.is_dir() else path.unlink()
                    log.info("%s: discarded %s, left by a step in flight", self.id, path.relative_to(self.dir))
        for path in self.dir.glob(".*"):  # a state, writer or history in the making
            path.unlink()
        self.mine()
        filter_jsonl(self.dir / "history.jsonl", lambda r: r["step"] < s)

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
               generate_s: float) -> None:
        """One update on this step's rollouts, with their records as `rollout_records` scored them: each attempt is
        weighted by its return (the reward less the length deduction) relative to the member's other attempts at the
        same problem. Then commit the step and publish the new weights."""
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
        check = self.consistency_check(seqs, sampler_lps, tr.rollouts)
        check_s = time.perf_counter() - t0
        stats = policy.update(self.weights, seqs, tr.lr)
        summary = summarize(records)
        self.commit(records, {
            "step": t, "time": now(), "version": self.version, "reward": summary["score"],
            "return": _mean(r["return"] for r in records), "valid": summary["valid"],
            "reward_by_family": summary["score_by_family"], "completion_tokens": summary["completion_tokens"],
            "truncated": summary["truncated"], "groups": groups, "problems": len(batch), **stats, "check": check,
            "timing": {"generate_s": round(generate_s, 3), "score_s": round(score_s, 3), "check_s": round(check_s, 3),
                       "update_s": stats["update_s"]}})
        self.fault = None
        self.publish()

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
        """The member has failed: it stops for good, recorded with the step and the reason, with the weights of its
        committed step. It is neither rescued nor replaced, and it stays in the population with its last kept
        adapter."""
        self.state.status, self.state.failure = "failed", {"step": self.state.step, "reason": reason}
        log.warning("%s failed at step %d: %s", self.id, self.state.step, reason)
        self.write_state()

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

    # -- probes and commits --------------------------------------------------------------------------------------
    def probe_due(self) -> bool:
        """A probe of the committed weights every `probes.every` steps and after the last step, once."""
        s = self.state.step
        return ((s % self.run.cfg.probes.every == 0 or s >= self.training.steps)
                and s not in [p["step"] for p in self.state.probes])

    def probe_requests(self) -> list[Request]:
        return probe_requests(self.version, self.run, self.state.seed, self.state.step)

    def finish_probe(self, samples: list[list[Sample]]) -> None:
        """Record the probe of the committed step (its records, then the state with its summary) and apply the
        failure rule: a member whose probe score on the training families is below half the base model's at two
        consecutive probes has failed. After the probe of the last step the member is done."""
        s = self.state.step
        records = [{"step": s, **r} for r in attempt_records([(p, g[0]) for p, g in zip(self.run.probed, samples)])]
        self.mine()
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
        self.write_state()
        log.info("%s probe at step %d: score %s, valid %s", self.id, s,
                 {k: round(v, 3) for k, v in summary["score_by_role"].items()},
                 {k: round(v, 3) for k, v in summary["valid_by_role"].items()})

    def write_state(self) -> None:
        self.mine()
        write_json(self.dir / "state.json", dataclasses.asdict(self.state))

    def commit(self, records: list[dict], history: dict) -> None:
        """Commit the step just made, in this order: its records and history line; the checkpoint of the new step
        (fp32 adapter and optimizer state: exact resume), written under a name of its own, flushed and renamed; the
        adapter kept for evaluation if `keep` names the step; state.json, the commit point, with the checkpoint's
        hashes; then the older checkpoint goes. One line on standard output says the step is committed."""
        t = self.state.step
        self.mine()
        write_jsonl_gz(self.dir / "rollouts" / f"step_{t:06d}.jsonl.gz", records)
        self.mine()
        append_jsonl(self.dir / "history.jsonl", history)
        checkpoint = self.save(self.checkpoint_dir(t + 1), exact=True)
        if t + 1 in self.training.keep:
            self.save(self.adapter_dir(t + 1), exact=False)
        self.state.step, self.state.checkpoint, self.state.status = t + 1, checkpoint, "active"
        self.write_state()
        self.mine()
        for path in (self.dir / "checkpoints").iterdir():
            if path != self.checkpoint_dir(t + 1):
                shutil.rmtree(path)
        print(f"member {self.id} committed step {t + 1} of {self.training.steps}", flush=True)

    def save(self, final: Path, exact: bool) -> dict:
        """Write the weights to the directory `final` (exact: fp32 with the optimizer state; else bf16, as the
        server serves an adapter) under a name of this process, flushed, then renamed: `final` is whole or absent.
        A write that fails (a full disk) leaves nothing and stops the member. Returns the hashes of what it wrote."""
        tmp = final.with_name(f".{final.name}.{self.token}")
        try:
            self.run.policy.save_adapter(self.weights, tmp, torch.float32 if exact else torch.bfloat16)
            if exact and self.weights.optimizer is not None:
                torch.save(self.weights.optimizer, tmp / "optimizer.pt")
            _sync(tmp)
        except Exception as e:
            shutil.rmtree(tmp, ignore_errors=True)
            free = shutil.disk_usage(final.parent).free
            raise SystemExit(f"{self.id}: writing {final} failed ({type(e).__name__}: {e}) with {free / 2**30:.1f} "
                             f"GiB free there; nothing of it is left, and the member stops at step "
                             f"{self.state.step}") from e
        optimizer = tmp / "optimizer.pt"
        hashes = {"adapter_sha256": adapter_sha256(tmp),
                  "optimizer_sha256": sha256_file(optimizer) if optimizer.exists() else None}
        self.mine()
        tmp.rename(final)
        _sync(final.parent)
        return hashes
