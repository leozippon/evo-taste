"""A member's life: it starts as the base model, then learns step by step from its own episodes (evotaste.episode),
is probed at fixed steps, and resumes from its last committed step after any stop. One process advances one member.

A member lives in <run>/members/<id>/ (member_files lists its files by class). Every step is committed: its records,
then the one resumable checkpoint, then state.json, the only commit point, which names the checkpoint by its hashes.
A process takes a member by writing its token into `writer` and checks before every write that the token is still
its own, so of two processes on one member exactly one goes on. Every sampling request carries a seed derived from
the member's seed and the request's place (step, problem, episode, turn), so two members differ by construction and a
step done again after a stop is the same draw, as reproducible as the sampler allows.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import random
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import torch

from evotaste import config, episode, paths
from evotaste.open_tasks import problems
from evotaste.open_tasks.core import TRIVIAL_SCORE
from evotaste.open_tasks.harness import SCORING
from evotaste.prompts import check_template
from evotaste.records import append_jsonl, filter_jsonl, now, read_json, read_jsonl, write_json, write_jsonl_gz
from evotaste.seeds import stable_seed
from evotaste.stages import sha256_file
from evotaste.trainer import MemberWeights, NonFiniteError, Sequence, adapter_sha256, advantages, load_optimizer

log = logging.getLogger(__name__)

# A process that takes a member waits this long before it touches the member's files, so that a process that held
# the member before, and checked its token just before a write, has made that write: no file of the member changes
# under the newcomer's feet. A process that stalls longer than this between its check and its write is not covered.
GRACE_S = 30


def check_rows(problems: int, episodes: int, turns: int, step: int) -> list[int]:
    """The rows of a step (problem-major, then episode, then turn) that the consistency check re-scores: one of each
    problem, of its first episode, at a turn that cycles with the problem's position and the step, so that every turn
    is checked as often as any other."""
    return [j * episodes * turns + (j + step) % turns for j in range(problems)]


def check_stats(rows: list[dict]) -> dict:
    """The consistency check's measures over rows as Member.row_checks gives them: the per-token mean |trainer -
    sampler| log-probability, the mean and the per-token sum of |difference| of the rows' summed log-probabilities,
    and the member's per-token deviation from the base model."""
    tokens, seq_abs = sum(r["tokens"] for r in rows), [r["seq_abs"] for r in rows]
    return {"rows": len(rows), "tokens": tokens, "token_mean_abs": round(sum(r["token_abs"] for r in rows) / tokens, 5),
            "seq_mean_abs": round(sum(seq_abs) / len(seq_abs), 4), "seq_abs_per_token": round(sum(seq_abs) / tokens, 5),
            "deviation": round(sum(r["deviation"] for r in rows) / tokens, 5)}


def _check_passes(stats: dict, limits: config.Check) -> bool:
    deviation = abs(stats["deviation"])  # negative when the base model was served: its samples are unlikely to the member
    return (stats["token_mean_abs"] <= limits.token_mean_abs + limits.token_mean_abs_per_deviation * deviation
            and stats["seq_abs_per_token"] <= limits.seq_abs_per_token + limits.seq_abs_per_token_per_deviation * deviation)


class ConsistencyError(RuntimeError):
    """The trainer does not reproduce the sampler's log-probabilities: wrong or stale adapter, or a prompt mismatch."""


# What makes a step impossible for the member itself, as opposed to the machine: its update is tried once more on
# freshly played episodes, and a second such failure in a row is the member's (Member.step_failed).
FAULTS = (ConsistencyError, NonFiniteError)


FAILURE_LEAD = 0.1  # the share of the base model's lead over the given program below which a probe score is low


def failure_floor(base: float) -> float:
    """The probe score on the training families below which a probe is low: the given program's score
    (core.TRIVIAL_SCORE) plus FAILURE_LEAD of the base model's lead over it (`base`, its probe score there). A member
    below it at two probes in a row returns the given program nearly every time: its turns then earn no credit, its
    updates are empty, and it can no longer change."""
    return TRIVIAL_SCORE + FAILURE_LEAD * (base - TRIVIAL_SCORE)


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
        if set(self.cfg.episode.texts or ()) != set(episode.TEXTS):  # it plays its own words, which need every part
            raise SystemExit(f"{self.dir} was prepared with words of the episode in other parts than this code's "
                             "(episode.TEXTS): continue the run with the code it was made by")
        self.tokenizer = self.load_tokenizer()
        check_template(self.tokenizer, self.cfg.profile.thinking_switch, self.cfg.model)
        self.policy = None
        self.sampler = None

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


def probe(run: Run, model: str, *seed_parts) -> list[dict]:
    """A probe of the served `model`: `probes.episodes` episodes of each probed problem, turn t of episode e of probed
    problem i drawn with seed stable_seed("probe", *seed_parts, i, e, t). Its records, by problem, episode and turn,
    each with the problem's `position` among the probed."""
    position = {p["id"]: i for i, p in enumerate(run.probed)}
    jobs = [(p, e) for p in run.probed for e in range(run.cfg.probes.episodes)]
    played = episode.play(run.tokenizer, run.sampler, model, jobs, run.cfg.episode,
                          lambda p, e, t: stable_seed("probe", *seed_parts, position[p["id"]], e, t))
    return [{"position": position[p["id"]], **r} for (p, _), (records, _) in zip(jobs, played) for r in records]


def permuted(values: list, seed: int, step: int, position: int, turn: int) -> list:
    """`values` of a group (by episode) in the order of the permutation that a member with permuted credit draws for
    the group of problem `position` of `step` at `turn`: a function of these values alone, so a step made again after a
    stop draws it again."""
    return random.Random(stable_seed("permuted-credit", seed, step, position, turn)).sample(values, len(values))


def course(cfg: config.RunConfig, spec: config.MemberSpec) -> dict:
    """What a member's course is, as the run's config gives it: its training settings and its adapter's shape. A
    member's state records it, and a state of another course is refused. A training setting at its default is left
    out, so that one added with a default that keeps the old behaviour (warmup) leaves earlier states' courses as
    they were."""
    training = cfg.training_of(spec)
    given = {f.name: getattr(training, f.name) for f in dataclasses.fields(training)
             if f.default is dataclasses.MISSING or getattr(training, f.name) != f.default}
    return json.loads(json.dumps({"training": given, "lora": dataclasses.asdict(cfg.lora)}))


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
    - records: the steps' episodes and the probes' records, which no process of the member reads again once they are
      committed, so they may be copied away and removed while the member runs;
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
    records = under("episodes", lambda s: s < state.step) + under("probes", lambda s: s in probed)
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
        self.weights: MemberWeights | None = None  # the trainer phase's
        self.version: str | None = None  # what serves the member in the server phase: an adapter's name, or the model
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
        probe, files in the making) is discarded. Refused: an unreadable state, a state of another seed or course, a
        committed step without its history line, a checkpoint that is missing or differs from what the state names
        (verified now, and again whenever a trainer phase loads it)."""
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
            return
        log.info("%s resumed at step %d from %s", self.id, s, self.verified_checkpoint())

    def verified_checkpoint(self) -> Path:
        """The committed step's checkpoint, refused unless it has the hashes state.json names."""
        ckpt, expected = self.checkpoint_dir(self.state.step), self.state.checkpoint
        optimizer = ckpt / "optimizer.pt"
        found = {"adapter_sha256": adapter_sha256(ckpt) if (ckpt / "adapter_model.safetensors").exists() else None,
                 "optimizer_sha256": sha256_file(optimizer) if optimizer.exists() else None}
        if found != expected:
            raise SystemExit(f"{ckpt} is not the checkpoint state.json commits: it has {found}, the state names "
                             f"{expected}")
        return ckpt

    def serve(self) -> None:
        """Serve the committed weights for a server phase, loaded once: the committed checkpoint as an adapter, or at
        step 0 the base model itself, which is what a member with B = 0 is."""
        self.version = (self.run.cfg.model if self.state.checkpoint is None else
                        self.run.sampler.load_existing(self.id, self.checkpoint_dir(self.state.step)))

    def load_weights(self) -> None:
        """The committed weights, for a trainer phase's policy: drawn from the seed at step 0 (B = 0, the base model),
        else the verified checkpoint, fp32 with the optimizer state."""
        if self.state.checkpoint is None:
            self.weights = self.run.policy.new_member(self.state.seed)
            return
        ckpt = self.verified_checkpoint()
        self.weights = MemberWeights(self.run.policy.load_adapter(ckpt), load_optimizer(ckpt / "optimizer.pt"))

    def discard_leftovers(self) -> None:
        """Remove what is not committed: the records of the committed step and later (a probe's only if the state
        does not hold its summary), every checkpoint but the committed one, adapters kept after it, the history lines
        of the step in flight, and files in the making."""
        s, probed = self.state.step, {p["step"] for p in self.state.probes}
        kept = set(self.training.keep)
        committed = {"episodes": lambda t: t is not None and t < s, "probes": lambda t: t in probed,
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

    # -- a step --------------------------------------------------------------------------------------------------
    def step_problems(self) -> list[dict]:
        """The member's batch at its current step: the step of the run's training stream, every member's alike."""
        return list(problems.stream(self.run.dir, self.state.step))

    def play_step(self) -> tuple[list[dict], list, float]:
        """The step's episodes by the served adapter: `episodes` of each of the step's problems, turn t of episode e of
        the step's problem j drawn with seed stable_seed("episode", member seed, step, j, e, t). The problems, the
        episodes as episode.play gives them (problem-major) and the seconds they took."""
        batch, t0 = self.step_problems(), time.perf_counter()
        position = {p["id"]: j for j, p in enumerate(batch)}
        played = episode.play(self.run.tokenizer, self.run.sampler, self.version,
                              [(p, e) for p in batch for e in range(self.training.episodes)], self.run.cfg.episode,
                              lambda p, e, t: stable_seed("episode", self.state.seed, self.state.step,
                                                          position[p["id"]], e, t))
        return batch, played, time.perf_counter() - t0

    def update(self, batch: list[dict], played: list, timing: dict) -> None:
        """One update on the step's episodes (play_step). Every answered turn is a row: the conversation before it, as
        sent to the server, and the answer's token ids, weighted by the turn's credit (episode.credit) relative to the
        member's other episodes of the same problem at the same turn (trainer.advantages). A member with permuted credit
        weighs a group by its credits permuted among its episodes (permuted); one with positive weights gives every
        turn below its group's mean the weight 0. The update is made at the step's learning rate (config.Training.rate).
        Then commit the step, its history line holding that rate (`lr`) and the seconds of every part of it (`timing`:
        those before the check, by name)."""
        t, n, turns = self.state.step, self.training.episodes, self.run.cfg.episode.turns
        credits = [episode.credit(records) for records, _ in played]
        weights = [[None] * (turns + 1) for _ in played]  # by episode (problem-major) and turn
        groups = 0
        for j in range(len(batch)):
            for turn in range(1, turns + 1):
                group = range(j * n, (j + 1) * n)
                earned = [credits[k][turn] for k in group]
                ws = advantages(earned if self.spec.credit == "earned" else
                                permuted(earned, self.state.seed, t, j, turn))
                if self.spec.weights == "positive":
                    ws = [0.0 if w < 0 else w for w in ws]
                groups += any(ws)
                for k, w in zip(group, ws):
                    weights[k][turn] = w
        records, seqs, sampler_lps = [], [], []
        for k, (recs, answered) in enumerate(played):
            records += [{"step": t, "position": k // n, **r, "credit": c, "weight": w}
                        for r, c, w in zip(recs, credits[k], weights[k])]
            for turn, a in enumerate(answered, 1):
                seqs.append(Sequence(a.prompt, a.sample.token_ids, weights[k][turn]))
                sampler_lps.append(a.sample.token_logprobs)
        t0 = time.perf_counter()
        check = self.consistency_check(seqs, sampler_lps, check_rows(len(batch), n, turns, t))
        check_s = time.perf_counter() - t0
        lr = self.training.rate(t)
        stats = self.run.policy.update(self.weights, seqs, lr)
        summary = episode.summary(records)
        self.commit(records, {
            "step": t, "time": now(), "version": self.version, "lr": lr, "reward": summary["score"],
            "valid": summary["valid"],
            "given": summary["given"], "reward_by_family": summary["score_by_family"],
            "completion_tokens": summary["completion_tokens"], "truncated": summary["truncated"], "groups": groups,
            "problems": len(batch), **stats, "check": check,
            "timing": {k: round(v, 3) for k, v in {**timing, "check_s": check_s, "update_s": stats["update_s"]}.items()},
            "rows": len(seqs)})
        self.fault = None

    def step_failed(self, error: Exception) -> None:
        """The step's update could not be made (one of FAULTS; the member is as it was before it). The first time, the
        step will be tried again on episodes played afresh by a new server, which loads the adapter anew and so rules
        out a serving fault; a second failure in a row is the member's own: it has failed."""
        if self.fault is None:
            self.fault = f"{type(error).__name__}: {error}"
            log.warning("%s step %d could not be made (%s); it will be tried once more", self.id, self.state.step,
                        self.fault)
        else:
            self.fail(f"step {self.state.step} could not be made twice: {type(error).__name__}: {error}")

    def fail(self, reason: str) -> None:
        """The member has failed: it stops for good, recorded with the step and the reason, with the weights of its
        committed step. It is neither rescued nor replaced, and it stays in the population with its last kept
        adapter."""
        self.state.status, self.state.failure = "failed", {"step": self.state.step, "reason": reason}
        log.warning("%s failed at step %d: %s", self.id, self.state.step, reason)
        self.write_state()

    def consistency_check(self, seqs: list[Sequence], sampler_lps: list[list[float]], rows: list[int]) -> dict:
        """Re-score the step's rows `rows` (check_rows) with the trainer; fail loudly unless the trainer reproduces the
        sampler's log-probabilities within the model profile's limits. A wrong, stale or swapped adapter shifts every
        token of every row."""
        stats = check_stats(self.row_checks(seqs, sampler_lps, rows))
        if not _check_passes(stats, self.run.cfg.profile.check):
            raise ConsistencyError(f"{self.id} step {self.state.step} ({self.version}): trainer and sampler "
                                   f"log-probabilities disagree beyond the noise: {stats}")
        return stats

    def row_checks(self, seqs: list[Sequence], sampler_lps: list[list[float]], idx: list[int]) -> list[dict]:
        """Per row of `idx`, as check_stats sums them: its completion tokens, the summed |trainer - sampler|
        log-probability over them, the |difference| of the summed log-probabilities, and the summed deviation from
        the base model (log p_member - log p_base: the weights that sampled the row against the adapter-free model)."""
        chosen = [seqs[i] for i in idx]
        ours, base = self.run.policy.logprobs(self.weights, chosen), self.run.policy.base_logprobs(chosen)
        out = []
        for i, lp, b in zip(idx, ours, base):
            theirs = torch.tensor(sampler_lps[i], dtype=torch.float32)
            out.append({"tokens": len(lp), "token_abs": float((lp - theirs).abs().sum()),
                        "seq_abs": abs(float(lp.sum() - theirs.sum())), "deviation": float((lp - b).sum())})
        return out

    # -- probes and commits --------------------------------------------------------------------------------------
    def probe_due(self) -> bool:
        """A probe of the committed weights every `probes.every` steps and after the last step, once."""
        s = self.state.step
        return ((s % self.run.cfg.probes.every == 0 or s >= self.training.steps)
                and s not in [p["step"] for p in self.state.probes])

    def play_probe(self) -> list[dict]:
        """The probe of the committed weights (probe), its records with the step."""
        s = self.state.step
        return [{"step": s, **r} for r in probe(self.run, self.version, self.state.seed, s)]

    def finish_probe(self, records: list[dict]) -> None:
        """Record the probe of the committed step (its records, then the state with its summary) and apply the
        failure rule: a member whose probe score on the training families is below `failure_floor` at two consecutive
        probes has failed. After the probe of the last step the member is done."""
        s = self.state.step
        self.mine()
        write_jsonl_gz(self.dir / "probes" / f"step_{s:06d}.jsonl.gz", records)
        summary = {"step": s, "time": now(), **episode.summary(records)}
        floor = failure_floor(self.run.base_probe["score_by_role"]["training"])
        low = [p["step"] for p in (*self.state.probes[-1:], summary) if p["score_by_role"]["training"] < floor]
        self.state.probes.append(summary)
        if len(low) == 2:
            self.state.status = "failed"
            self.state.failure = {"step": s, "reason": "probe score on the training families below the given "
                                                       "program's plus a tenth of the base model's lead over it "
                                                       f"({floor:.3f}) at steps {low[0]} and {low[1]}"}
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
        write_jsonl_gz(self.dir / "episodes" / f"step_{t:06d}.jsonl.gz", records)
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
