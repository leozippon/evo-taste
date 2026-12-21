"""Stand-ins for the tokenizer, the vLLM sampler and (where a test is not about scoring) the scorer, so that a
member's whole life runs on the CPU with the tiny model of conftest.py."""

from __future__ import annotations

import contextlib
import dataclasses
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import yaml

from evotaste import episode, worker
from evotaste.member import Member, Run
from evotaste.open_tasks import family, problems
from evotaste.open_tasks.core import program_text
from evotaste.open_tasks.harness import SCORING
from evotaste.prompts import THINK_OFF
from evotaste.records import read_json, read_jsonl, write_json, write_jsonl_gz
from evotaste.sampler import Sample
from evotaste.seeds import stable_seed
from evotaste.trainer import MemberWeights, Sequence
from tests.conftest import TINY_PROFILE, VOCAB, make_policy

MODEL = "tiny"
EOT = VOCAB - 1  # the fake end-of-turn token


class FakeTokenizer:
    """A chat template that closes an empty think block, and 4 to 8 token ids that are a function of the text. It
    remembers the text of every list of ids it gave (`texts`)."""

    def __init__(self):
        self.texts: dict[tuple, str] = {}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return "\n".join(m["content"] for m in messages) + THINK_OFF

    def __call__(self, text, add_special_tokens):
        rng = random.Random(stable_seed("prompt", text))
        ids = [rng.randrange(VOCAB - 1) for _ in range(rng.randint(4, 8))]
        self.texts[tuple(ids)] = text
        return SimpleNamespace(input_ids=ids)


class FakeRun(Run):
    """A run with the stand-in tokenizer; everything else is the real Run."""

    def load_tokenizer(self):
        return FakeTokenizer()


class FakeSampler:
    """Draws token ids from the request's seed (sample k from seed + k, as vLLM) and reports the log-probabilities
    of the adapter it serves, which it loads from an adapter directory cast to bf16, as vLLM does."""

    def __init__(self, policy):
        self.policy = policy
        self.versions: dict[str, MemberWeights] = {}
        self.counter = 0
        self.requests = []
        self.lock = threading.Lock()  # one model for every caller: a stage generates two chunks at a time

    def load_existing(self, label, path):
        self.counter += 1
        name = f"{label}@{self.counter}"
        lora = self.policy.load_adapter(path)
        self.versions[name] = MemberWeights({n: t.to(torch.bfloat16).float() for n, t in lora.items()})
        return name

    def generate(self, requests):
        self.requests += requests
        out = []
        for r in requests:
            group = []
            for k in range(r.n):
                rng = random.Random(r.seed + k)
                n = rng.randint(1, r.max_tokens)
                ids = [rng.randrange(VOCAB - 1) for _ in range(n)] + ([EOT] if n < r.max_tokens else [])
                seq = [Sequence(r.prompt, ids)]
                with self.lock:
                    lps = (self.policy.base_logprobs(seq) if r.model == MODEL else
                           self.policy.logprobs(self.versions[r.model], seq))[0].tolist()
                group.append(Sample(" ".join(map(str, ids)), ids, "stop" if ids[-1] == EOT else "length", lps))
            out.append(group)
        return out


def answer(name: str, kind: str | None) -> str:
    """A response whose program is a reference program of the family; without one for kind None."""
    return f"Here it is.\n```python\n{program_text(family(name), kind)}```" if kind else "No program."


class ProgramSampler(FakeSampler):
    """Token ids and log-probabilities as the stand-in sampler draws them; the text is a reference program of the
    family of the problem the prompt asks, by the sample's seed (standard, trivial, invalid, or no program), and every
    answer stopped."""

    def __init__(self, policy, tokenizer: FakeTokenizer, family_of: dict):
        super().__init__(policy)
        self.tokenizer, self.family_of = tokenizer, family_of  # question -> family

    def generate(self, requests):
        out = super().generate(requests)
        for r, group in zip(requests, out):
            text = self.tokenizer.texts[tuple(r.prompt)]
            name = next(f for question, f in self.family_of.items() if question in text)
            for k, s in enumerate(group):
                kind = ["standard", "trivial", "invalid", None][(r.seed + k) % 4]
                group[k] = dataclasses.replace(s, text=answer(name, kind), finish_reason="stop")
        return out


def stub_scores(jobs: list[tuple[dict, str, str]]) -> list[dict]:
    """In place of harness.score_attempts where a test is not about scoring: a graded reward from the answer's first
    token (0, 0.25, .., 1; 0 and invalid for an answer that was cut off), 0.25 for the given program, no sandbox."""
    out = []
    for _, text, finish in jobs:
        head = text.split()[0]
        level = (int(head) % 5 if head.isdigit() else 1) if finish == "stop" else 0
        out.append({"program": text if finish == "stop" else None, "status": "ok" if level else "invalid",
                    "valid": level > 0, "reproducible": True, "reward": level / 4, "instances": [], "repeat": None,
                    "introspection": []})
    return out


def stub_problem(uid: str, name: str) -> dict:
    """A problem that only a stub scorer can score: an id, a registered family (for its role) and a question."""
    return {"id": uid, "family": name, "setting": None, "params": {}, "question": f"question {uid}", "instances": [],
            "anchors": [], "time_limit_s": 2, "memory_mb": 1024, "practice": {"instances": [], "anchors": []}}


def write_run(tmp_path: Path, data: dict, fixed: list[dict], stream: list[list[dict]],
              base_training: float = 0.2) -> Path:
    """runs/<name>/ under tmp_path as `worker prepare` leaves it: the frozen config with the tiny model's profile and
    the episode's words, prepared.json, the given fixed problems and the given problems of each stream step, and a
    base probe summary with the given score on the training families (what the failure rule halves)."""
    run_dir = tmp_path / "runs" / data["name"]
    run_dir.mkdir(parents=True)
    data = {**data, "episode": {**data["episode"], "texts": dict(episode.TEXTS)}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"model": MODEL, "seed": 0, "fixed_seed": 0,
                                                         "profile": TINY_PROFILE, **data}))
    write_json(run_dir / "prepared.json", {"time": "t", "revision": "r", "scoring": SCORING})
    write_jsonl_gz(run_dir / "problems" / "fixed.jsonl.gz", fixed)
    problems.choose_probe(run_dir, 0, data.get("probes", {}).get("settings"))
    write_json(run_dir / "base" / "probe_summary.json", {"score_by_role": {"training": base_training,
                                                                        "selection": base_training}})
    for t, batch in enumerate(stream):
        write_jsonl_gz(run_dir / "problems" / "stream" / f"step_{t:06d}.jsonl.gz", batch)
    return run_dir


# Episodes of two turns of up to 12 tokens: the tiny model's own size.
EPISODE = {"turns": 2, "max_tokens": 12, "context": 64, "system": "Be exact."}


def stub_run_dir(tmp_path: Path, name: str, members: list[dict], steps: int = 4, every: int = 2,
                 base_training: float = 0.2, **sections) -> Path:
    """A run for the stub scorer: `steps` steps of three problems, two episodes each, probes every `every` steps by
    one episode of four fixed problems of two training and two selection families."""
    fixed = [stub_problem(f"{f}/fixed-{i}", f) for i, f in enumerate(("makespan", "knapsack", "set-cover", "max-cut"))]
    stream = [[stub_problem(f"{f}/train-{t}-{j}", f) for j, f in enumerate(("makespan", "set-cover", "makespan"))]
              for t in range(steps)]
    data = {"name": name, "episode": EPISODE,
            "training": {"steps": steps, "problems": 3, "episodes": 2, "lr": 1e-3,
                         "keep": list(range(every, steps + 1, every))},
            "probes": {"every": every, "episodes": 1}, "members": members, **sections}
    return write_run(tmp_path, data, fixed, stream, base_training)


class KilledSampler(FakeSampler):
    """The stand-in sampler with its own copy of the model, as a worker that can die meets it: the `fail_at`-th
    generation raises, and a generation for a member in `slow` takes longer. `threads` are the threads that generated
    besides the main one."""

    def __init__(self, policy, fail_at=None, slow=()):
        super().__init__(policy)
        self.calls, self.fail_at, self.slow, self.threads = 0, fail_at, set(slow), set()

    def generate(self, requests):
        self.calls += 1
        if threading.current_thread() is not threading.main_thread():
            self.threads.add(threading.current_thread())
        if self.calls == self.fail_at:
            raise RuntimeError("killed")
        if any(r.model.split("@")[0] in self.slow for r in requests):
            time.sleep(0.3)
        return super().generate(requests)


def advance(run_dir: Path, base_model, ids: list[str], fail_at=None, slow=()) -> FakeRun:
    """The members' processes on the run directory, one after the other, with one stand-in sampler between them: each
    takes its member, restores it from disk and advances it to the end of its course (`fail_at`: the generation,
    counted over all of them, that dies)."""
    run = FakeRun(run_dir)
    run.base_model, run.stand_in = base_model, KilledSampler(make_policy(base_model), fail_at, slow)
    run_members(run, ids)
    return run


def run_members(run: FakeRun, ids: list[str]) -> None:
    """What `worker run` does for each member in turn, with the run's stand-ins (phases)."""
    for member_id in ids:
        m = Member(run, member_id)
        m.take()
        m.restore()
        with phases(run):
            worker.advance(run, m, {})


@contextlib.contextmanager
def phases(run: FakeRun):
    """worker's phases with stand-ins: a server phase serves the run's stand-in sampler (`run.stand_in`), a trainer
    phase loads a fresh copy of the tiny policy (`run.base_model`). Neither opens while the other is open, and
    `run.phases` lists them in order."""
    run.phases = getattr(run, "phases", [])

    @contextlib.contextmanager
    def serving(server):
        assert run.policy is None and run.sampler is None, "a server opened beside the trainer or another server"
        run.phases.append("server")
        yield run.stand_in

    def load_policy(r):
        assert r.sampler is None and r.policy is None, "the trainer loaded beside a server or another trainer"
        r.phases.append("trainer")
        r.policy = make_policy(r.base_model)
    with mock.patch.object(worker, "serving", serving), mock.patch.object(worker, "load_policy", load_policy), \
            mock.patch.object(worker, "run_server", lambda run, overrides, label: None):
        yield


def outcome(run_dir: Path) -> dict:
    """Everything a run's members leave that does not depend on when or in which process it was made: states,
    history without times and adapter-version names, and every file's content (but the token of the process that
    held the member last)."""
    def content(path):
        def plain(x):
            if isinstance(x, torch.Tensor):
                return x.tolist()
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items()}
            return [plain(v) for v in x] if isinstance(x, (list, tuple)) else x
        return plain(torch.load(path, weights_only=True)) if path.suffix == ".pt" else path.read_bytes()

    out = {}
    for d in sorted((run_dir / "members").iterdir()):
        history = [{k: v for k, v in r.items() if k not in ("time", "timing", "version", "update_s")}
                   for r in read_jsonl(d / "history.jsonl")]
        state = read_json(d / "state.json")
        state["probes"] = [{k: v for k, v in p.items() if k != "time"} for p in state["probes"]]
        out[d.name] = {"state": state, "history": history,
                       "files": {str(p.relative_to(d)): content(p) for p in sorted(d.rglob("*"))
                                 if p.is_file() and p.suffix != ".jsonl" and p.name not in ("state.json", "writer")}}
    return out


def real_run_dir(tmp_path: Path, episode: dict = EPISODE) -> Path:
    """A two-member run of one step with real problems, for the real harness: the fixed set is a training family's
    problem and a selection family's, the stream step two problems with planted optima (cheap to build)."""
    fixed = [problems.build_problem((f"{name}/{setting}", name, setting, family(name).settings[setting], "test",
                                     ("test", name)))
             for name, setting in (("bin-packing", "n90-100to700"), ("blackbox", "ellipsoid-d5-b2000"))]
    planted = [job for job in problems.stream_jobs(0, 0, 12) if job[1] in ("bin-packing", "makespan")]
    stream = [[problems.build_problem(job) for job in planted]]  # of the step's twelve, one of each family
    return write_run(tmp_path, {
        "name": "real", "episode": episode,
        "training": {"steps": 1, "problems": 2, "episodes": 2, "lr": 1e-3, "keep": [1]},
        "probes": {"every": 1, "episodes": 1},
        "members": [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}]}, fixed, stream)


def program_run(run_dir: Path, base_model) -> FakeRun:
    """A worker process on a run with real problems, whose stand-in sampler answers with reference programs."""
    run = FakeRun(run_dir)
    asked = [*run.fixed, *problems.stream(run.dir, 0)]
    run.base_model = base_model
    run.stand_in = ProgramSampler(make_policy(base_model), run.tokenizer, {p["question"]: p["family"] for p in asked})
    return run
