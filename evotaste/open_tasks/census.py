"""Open-task census (docs/dev/OPEN_TASKS_SPEC.md; notes in docs/dev/OPEN_TASKS_NOTES.md): inference only.

  python -m evotaste.open_tasks.census problems configs/open-tasks.yaml [--families F,G]
  python -m evotaste.open_tasks.census attempts configs/open-tasks.yaml --model L [--shard i/n] [--families F,G]
      [server overrides]
  python -m evotaste.open_tasks.census pairs configs/open-tasks.yaml [--families F,G]
  python -m evotaste.open_tasks.census judge configs/open-tasks.yaml [--shard i/n] [--families F,G] [server overrides]

Stages, in this order, each writing under results/open-tasks/<name>/ (<name>-only-F+G with --families, for a smoke run
on some of the config's families):
  problems  every setting of every family of the config is a problem: its hidden instances with the seed each is run
            with, the anchors of its score (the trivial program's value and the reference value, computed by the
            family's own code), and the question the models see (the statement and the answer instruction); drawn once
  attempts  every subject model answers every problem with the training prompt, `attempts.samples` at temperature 1;
            the program of each answer is run in the sandbox on the problem's hidden instances and scored
  pairs     the pairs of attempts to judge, drawn once
  judge     the judge names the method of each program and relates the two (same / variant / different), greedy and
            constrained to a JSON object; then the reader sample

The stages use the method census's machinery (evotaste/method.py): manifests chained by hash, so that a stage refuses to
continue, and a later stage to read, records made under other settings (the code of the families, the harness and the
sandbox included); chunks written atomically once scored, so a restart skips finished chunks; shard i of n takes the
chunks whose index is i mod n. Families come only through evotaste.open_tasks.family, which refuses a held-back one.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import hashlib
import itertools
import json
import logging
import multiprocessing
import random
from pathlib import Path

import yaml

from evotaste import method
from evotaste.census import run_chunks
from evotaste.open_tasks import constructs, family
from evotaste.open_tasks.core import gap, statement, trivial_value
from evotaste.open_tasks.harness import Runner, extract_program
from evotaste.records import atomic_write, read_jsonl_gz, write_jsonl_gz
from evotaste.tasks import prompt_ids, stable_seed

log = logging.getLogger("evotaste.open_tasks.census")
STAGES = ("problems", "attempts", "pairs", "judge")
KEYS = {"name", "families", "seed", "instances", "time_limit_s", "memory_mb", "workers", "models", "attempts", "pairs",
        "judge"}
RELATIONS = method.RELATIONS
VERDICT = ("approach_a", "approach_b", "relation")
SCHEMA = {"type": "object",
          "properties": {"approach_a": method._APPROACH, "approach_b": method._APPROACH,
                         "relation": {"enum": list(RELATIONS)}},
          "required": list(VERDICT), "additionalProperties": False}
PACKAGE = Path(__file__).resolve().parent
# The code each stage's records depend on (hashed into its manifest).
PROBLEM_CODE = ("__init__.py", "core.py", "binpacking.py", "blackbox.py", "knapsack.py", "makespan.py", "maxcut.py",
                "pmedian.py", "setcover.py", "steiner.py", "programs")
RUN_CODE = ("harness.py", "../verify/sandbox.py", "../verify/supervisor.py")
PAIR_CODE = ("constructs.py",)
PHASES_CODE = ("phases.py", "harness.py", "../verify/sandbox.py", "../verify/supervisor.py")  # the phases stage
GROUPS = {"problems": PROBLEM_CODE, "run": RUN_CODE, "pairs": PAIR_CODE, "phases": PHASES_CODE}
STAGE_GROUPS = {"problems": ("problems",), "attempts": ("problems", "run"), "pairs": ("problems", "run", "pairs"),
                "judge": ("problems", "run", "pairs")}
# Earlier versions of that code, accepted when a finished stage is read for a report, never when a stage is run or
# continued: group -> SHA-256 -> what changed since and the evidence that its records are those the current code makes.
# An entry stands while later changes leave such records as they are; a change that would alter them removes it.
EARLIER = {
    "problems": {"723fa475d01e2c7fd483da4db07c4bdb43fae3ae5485e0a70f5d9b45e20deb47":
                 "the families before e402d77 (a black-box coordinate too large for a float was an error, not "
                 "invalid): the open-1 problems built again by e402d77 are identical, and its self-test scores the "
                 "same"},
    "run": {"b7001ce89e435692fcf210a5bf46c88841be34a1b43a4ced01e384bb2c43c04c":
            "the harness before e402d77 (other libraries importable; malformed output an error, not a crash) and the "
            "sandbox's key-store filter and the wider clock guard: the 840 scored open-1 attempts scored again after "
            "e402d77 and after the clock guard keep their records, but for two programs nondeterministic by "
            "themselves (ARPACK's eigsh without a start vector)"},
    "phases": {"b044aaa668e6dca464dce91a2e40e41d395045e9e7917cb6d113fa8d5a33cec2":
               "the phase instrument and harness before e402d77: the open-1 readings made again after e402d77 and "
               "after the clock guard are identical"},
}


# ---------------------------------------------------------------------------------------------------------------
# Configuration and manifests


def load_config(path: str | Path, families: str | None = None) -> dict:
    """The config, every family checked to be open; `families` (comma-separated) restricts it to some of its
    families, under the name <name>-only-F+G."""
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != KEYS:
        raise ValueError(f"{path}: missing keys {sorted(KEYS - set(cfg))}, unknown keys {sorted(set(cfg) - KEYS)}")
    for name in cfg["families"]:
        family(name)  # refuses a held-back or unknown family
    if families:
        chosen = sorted(families.split(","))
        for name in chosen:
            family(name)
        if not set(chosen) <= set(cfg["families"]):
            raise SystemExit(f"--families: {sorted(set(chosen) - set(cfg['families']))} are not families of {path}")
        cfg["families"], cfg["name"] = chosen, f"{cfg['name']}-only-{'+'.join(chosen)}"
    labels = set(cfg["models"])
    if cfg["judge"]["model"] not in labels or not set(cfg["pairs"]["subjects"]) <= labels:
        raise ValueError(f"{path}: judge.model and pairs.subjects must be labels of models")
    if any(len(c) != 2 or c[0] == c[1] or not set(c) <= set(cfg["pairs"]["subjects"]) for c in cfg["pairs"]["cross"]):
        raise ValueError(f"{path}: pairs.cross must list pairs of two different labels of pairs.subjects")
    method._fields(cfg["judge"]["prompt"], {"method", "relations", "problem", "a", "b"}, f"{path}: judge.prompt")
    return cfg


def out_dir(cfg: dict) -> Path:
    return Path("results/open-tasks") / cfg["name"]


def code_sha(parts: tuple[str, ...]) -> str:
    """SHA-256 over the named files (directories: their .py files), paths relative to this package."""
    h = hashlib.sha256()
    for part in parts:
        path = (PACKAGE / part).resolve()
        for f in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
            h.update(f"{f.relative_to(PACKAGE.parent)}\0".encode() + f.read_bytes() + b"\0")
    return h.hexdigest()


def model_entry(cfg: dict, label: str) -> dict:
    """A subject's weights and server, as method.serving takes them: the model profile's server settings and flags,
    with the config's replacements of its memory and speed settings."""
    from evotaste.config import load_profile

    entry = cfg["models"][label]
    profile = load_profile(entry["profile"])
    settings = {k: v for k, v in dataclasses.asdict(profile.server).items() if k != "max_loras"}
    return {"model": profile.path, "need_free_mib": entry["need_free_mib"],
            "server": settings | entry["server"] | {"args": list(profile.server_args)}}


def _model_id(cfg: dict, label: str) -> dict:
    m = model_entry(cfg, label)
    return {"label": label, "profile": cfg["models"][label]["profile"], "weights": m["model"],
            "args": m["server"]["args"]}


def codes() -> dict[str, str]:
    """The current code's SHA-256 by group."""
    return {g: code_sha(parts) for g, parts in GROUPS.items()}


def manifest(cfg: dict, stage: str, label: str | None = None, code: dict | None = None) -> dict:
    """What a stage's records depend on: its settings, the code it runs (`code`: SHA-256 by group, the current code's
    by default) and, by hash, the stages it reads."""
    code = code or codes()
    if stage == "problems":
        own = {k: cfg[k] for k in ("families", "seed", "instances", "time_limit_s", "memory_mb")}
        own["code"], up = code["problems"], []
    elif stage == "attempts":
        own = {"model": _model_id(cfg, label), "attempts": cfg["attempts"], "code": code["run"]}
        up = [("problems", None)]
    elif stage == "pairs":
        own = {"pairs": cfg["pairs"], "code": code["pairs"]}
        up = [("attempts", lbl) for lbl in cfg["pairs"]["subjects"]]
    elif stage == "judge":
        own = {"model": _model_id(cfg, cfg["judge"]["model"]), "judge": cfg["judge"]}
        up = [("pairs", None)]
    else:
        raise ValueError(f"unknown stage {stage!r}")
    body = {"stage": stage, "model": label, "config": own,
            "upstream": {method._key(s, lbl): manifest(cfg, s, lbl, code)["sha256"] for s, lbl in up}}
    return body | {"sha256": method._sha(body)}


def accepted(base: Path, stage: str, label: str | None, build, groups: tuple[str, ...]) -> dict:
    """The manifest a finished stage is read against for a report: `build(code)` for the current code or, when the
    stored manifest is that of an earlier version of the `groups`' code listed in EARLIER, for that version (logged)."""
    stored = method.stored_manifest(base, stage, label)["sha256"]
    now = codes()
    for choice in itertools.product(*([now[g], *EARLIER.get(g, {})] for g in groups)):
        code = now | dict(zip(groups, choice))
        m = build(code)
        if m["sha256"] == stored:
            earlier = [f"{g} {code[g][:12]}" for g in groups if code[g] != now[g]]
            if earlier:
                log.warning("%s: read as made by earlier code (%s; census.EARLIER says why it is accepted)",
                            method._key(stage, label), ", ".join(earlier))
            return m
    return build(now)


def report_manifest(cfg: dict, stage: str, label: str | None = None) -> dict:
    """A census stage's manifest for reading it in a report (`accepted`)."""
    return accepted(out_dir(cfg), stage, label, lambda code: manifest(cfg, stage, label, code), STAGE_GROUPS[stage])


# ---------------------------------------------------------------------------------------------------------------
# Problems


def question(fam, params: dict, instances: int, time_limit_s: float, memory_mb: int) -> str:
    """What the model is asked: the statement and the code wrapper's answer instruction, as for code items."""
    from evotaste.verify import WRAPPERS

    return (f"{statement(fam, params, instances, time_limit_s, memory_mb)}\n\n{WRAPPERS['code'].instruction} It must "
            f"define the function `{fam.function}`.")


def build_problem(job: tuple) -> dict:
    """One problem: its hidden instances (each with the seed the program is called with) and their anchors [t, r].
    Run with BLAS on one thread, so that the reference values do not depend on the machine."""
    from threadpoolctl import threadpool_limits

    seed, k, limit, memory, name, setting = job
    fam = family(name)
    params = fam.settings[setting]
    instances, anchors = [], []
    with threadpool_limits(1):
        for i in range(k):
            inst = fam.generate(params, stable_seed("open-tasks-instance", seed, name, setting, i))
            run_seed = stable_seed("open-tasks-run", seed, name, setting, i)
            t, r = trivial_value(fam, inst, run_seed), fam.reference(inst, run_seed)
            if not gap(fam, t, r) > 0:
                raise RuntimeError(f"{name}/{setting} instance {i}: the trivial value {t} is not worse than the "
                                   f"reference {r}")
            instances.append({"instance": inst, "seed": run_seed})
            anchors.append([t, r])
    return {"id": f"{name}/{setting}", "family": name, "setting": setting, "params": params,
            "question": question(fam, params, k, limit, memory), "instances": instances, "anchors": anchors}


def run_problems(cfg: dict) -> None:
    base = out_dir(cfg)
    expected = manifest(cfg, "problems")
    d = method.stage_dir(base, "problems", None)
    if method.chunk_path(d, 0).exists():
        method.stored_manifest(base, "problems", expected=expected)
        log.info("%s exists; the problems are never redrawn", method.chunk_path(d, 0))
        return
    jobs = [(cfg["seed"], cfg["instances"], cfg["time_limit_s"], cfg["memory_mb"], name, setting)
            for name in cfg["families"] for setting in family(name).settings]
    method.open_stage(base, expected, len(jobs), 1)
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(cfg["workers"], mp_context=spawn) as pool:
        problems = list(pool.map(build_problem, jobs))
    write_jsonl_gz(method.chunk_path(d, 0), problems)
    log.info("wrote %d problems of %d families", len(problems), len(cfg["families"]))


def read_problems(cfg: dict, report: bool = False) -> list[dict]:
    """The problems; `report`: read for a report, so also as made by an accepted earlier code version."""
    return method.read_stage(out_dir(cfg), "problems", None,
                             report_manifest(cfg, "problems") if report else manifest(cfg, "problems"))


# ---------------------------------------------------------------------------------------------------------------
# Attempts


def attempt_records(problem: dict, label: str, group, programs: list, assessed: list[dict]) -> list[dict]:
    out = []
    for k, (s, program, a) in enumerate(zip(group, programs, assessed)):
        cut = s.finish_reason == "length"
        out.append({"problem": problem["id"], "family": problem["family"], "setting": problem["setting"],
                    "model": label, "sample": k, "text": s.text, "completion_tokens": len(s.token_ids),
                    "finish_reason": s.finish_reason, "think_tag": method.think_tag(s.text),
                    "logprob_sum": s.logprob, "logprob_mean": s.logprob / len(s.token_ids), "program": program}
                   | a | ({"status": "cut off"} if cut else {}))
    return out


def run_attempts(cfg: dict, label: str, shard: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.sampler import Request

    if label not in cfg["models"]:
        raise SystemExit(f"--model must be one of {sorted(cfg['models'])}")
    base, a, m = out_dir(cfg), cfg["attempts"], model_entry(cfg, label)
    problems = read_problems(cfg)
    fams = {p["family"]: family(p["family"]) for p in problems}
    tok = AutoTokenizer.from_pretrained(m["model"])
    method.check_thinking_off(tok, m["model"])
    prompts = [prompt_ids(tok, p["question"]) for p in problems]
    method.check_lengths(prompts, a["max_tokens"], m["server"]["max_model_len"], f"attempts of {label}")
    chunked = method._chunked(len(problems), a["chunk_problems"])
    d = method.stage_dir(base, "attempts", label)
    method.open_stage(base, manifest(cfg, "attempts", label), len(problems), len(chunked))
    todo = method._todo(d, len(chunked), shard)
    log.info("%s attempts of %s shard %s: %d problems in %d chunks, %d to do here", base, label, shard, len(problems),
             len(chunked), len(todo))
    if not todo:
        return
    runner = Runner(cfg["workers"], cfg["time_limit_s"], cfg["memory_mb"])
    try:
        with method.serving(m, f"attempts-{label}", base, attach, overrides) as sampler:
            def generate(c: int):
                return sampler.generate([Request(m["model"], prompts[i], a["samples"], a["max_tokens"],
                                                 stable_seed("open-tasks", "attempts", label, problems[i]["id"]))
                                         for i in chunked[c]])

            def score(c: int, results) -> list[dict]:
                method.check_think_tags(c, results)
                programs = [[None if s.finish_reason == "length" else
                             extract_program(s.text, fams[problems[i]["family"]].function) for s in group]
                            for i, group in zip(chunked[c], results)]
                assessed = iter(runner.evaluate([(fams[problems[i]["family"]], problems[i], program)
                                                 for i, ps in zip(chunked[c], programs) for program in ps]))
                return [r for i, group, ps in zip(chunked[c], results, programs)
                        for r in attempt_records(problems[i], label, group, ps, [next(assessed) for _ in group])]

            run_chunks(lambda c: method.chunk_path(d, c), todo, generate, score, d / "timing.jsonl",
                       {"stage": "attempts", "model": label, "shard": shard})
    finally:
        runner.close()


def read_attempts(cfg: dict, label: str, report: bool = False) -> list[dict]:
    """A model's attempts; `report` as for read_problems."""
    return method.read_stage(out_dir(cfg), "attempts", label,
                             report_manifest(cfg, "attempts", label) if report else manifest(cfg, "attempts", label))


# ---------------------------------------------------------------------------------------------------------------
# Pairs


def best_and_modal(attempts: list[dict]) -> tuple[int, int] | None:
    """(best, modal) sample indices among a model's valid attempts at a problem: the highest score (the lowest index
    on ties), and the medoid of their construct profiles; None with fewer than two valid attempts."""
    valid = sorted((r for r in attempts if r["valid"]), key=lambda r: r["sample"])
    if len(valid) < 2:
        return None
    best = max(valid, key=lambda r: (r["score"], -r["sample"]))["sample"]
    return best, constructs.medoid({r["sample"]: constructs.profile(r["program"]) for r in valid})


def build_pairs(subjects: list[str], problems: list[str], attempts: dict, seed: int, per: int, repeats: int,
                cross: list) -> list[dict]:
    """The pairs to judge. attempts[label][problem]: that model's records at the problem.

      spontaneous  per problem and model, up to `per` disjoint pairs of valid attempts, drawn seeded
      best-modal   per problem and model, the best-scoring valid attempt against the modal one, when they differ
      cross        per problem and pair of models in `cross`, the first valid attempt of each
      repeat       `repeats` spontaneous pairs drawn seeded, repeated with the two sides swapped

    The side shown first (a) is a seeded coin flip per pair, as in method.build_pairs; `domain` is the family."""
    pairs = []

    def add(kind, pid, problem, x, y):
        if random.Random(stable_seed("open-tasks-pairs", seed, "order", pid)).random() < 0.5:
            x, y = y, x
        pairs.append({"id": pid, "kind": kind, "uid": problem, "domain": problem.split("/")[0], "a": x, "b": y,
                      "of": None})

    for label in subjects:
        for p in problems:
            records = attempts[label].get(p, [])
            ok = sorted(r["sample"] for r in records if r["valid"])
            random.Random(stable_seed("open-tasks-pairs", seed, "spontaneous", label, p)).shuffle(ok)
            for k in range(min(per, len(ok) // 2)):
                add("spontaneous", f"spontaneous:{label}:{p}:{k}", p, method._side(label, "attempts", ok[2 * k]),
                    method._side(label, "attempts", ok[2 * k + 1]))
            bm = best_and_modal(records)
            if bm is not None and bm[0] != bm[1]:
                add("best-modal", f"best-modal:{label}:{p}", p, method._side(label, "attempts", bm[0]),
                    method._side(label, "attempts", bm[1]))
    for l1, l2 in cross:
        for p in problems:
            first = [min((r["sample"] for r in attempts[lbl].get(p, []) if r["valid"]), default=None)
                     for lbl in (l1, l2)]
            if None not in first:
                add("cross", f"cross:{l1}+{l2}:{p}", p, method._side(l1, "attempts", first[0]),
                    method._side(l2, "attempts", first[1]))
    spontaneous = [p for p in pairs if p["kind"] == "spontaneous"]
    for p in random.Random(stable_seed("open-tasks-pairs", seed, "repeat")).sample(spontaneous,
                                                                                 min(repeats, len(spontaneous))):
        pairs.append(p | {"id": f"repeat:{p['id']}", "kind": "repeat", "a": p["b"], "b": p["a"], "of": p["id"]})
    return pairs


def attempts_by_problem(cfg: dict) -> dict:
    out = {}
    for label in cfg["pairs"]["subjects"]:
        out[label] = collections.defaultdict(list)
        for r in read_attempts(cfg, label):
            out[label][r["problem"]].append(r)
    return out


def run_pairs(cfg: dict) -> None:
    base = out_dir(cfg)
    path = base / "pairs.jsonl.gz"
    expected = manifest(cfg, "pairs")
    if path.exists():
        method.stored_manifest(base, "pairs", expected=expected)
        log.info("%s exists; the pairs are never redrawn", path)
        return
    pc = cfg["pairs"]
    pairs = build_pairs(pc["subjects"], [p["id"] for p in read_problems(cfg)], attempts_by_problem(cfg), pc["seed"],
                        pc["spontaneous"], pc["repeats"], pc["cross"])
    method.open_stage(base, expected, len(pairs), 1)
    write_jsonl_gz(path, pairs)
    log.info("wrote %d pairs: %s", len(pairs), dict(collections.Counter(p["kind"] for p in pairs)))


# ---------------------------------------------------------------------------------------------------------------
# Judge and the reader sample


def judge_text(j: dict, problem: str, a: str, b: str) -> str:
    return j["prompt"].format(method=j["method"].strip(), relations=j["relations"].strip(), problem=problem, a=a, b=b)


def parse_verdict(text: str) -> dict | None:
    """The reply's JSON object with exactly the keys of VERDICT in that order, non-empty approaches and a known
    relation, else None: nothing is repaired or guessed."""
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not (isinstance(obj, dict) and list(obj) == list(VERDICT) and obj["relation"] in RELATIONS
            and all(isinstance(obj[k], str) and obj[k].strip() for k in VERDICT[:2])):
        return None
    return obj


def verdict_record(pair: dict, judge: str, prompt_tokens: int, truncated: tuple[bool, bool], replies) -> dict:
    verdict = parse_verdict(replies[-1].text)
    return pair | {"judge": judge, "prompt_tokens": prompt_tokens, "truncated_a": truncated[0],
                   "truncated_b": truncated[1],
                   "replies": [{"text": s.text, "tokens": len(s.token_ids), "finish_reason": s.finish_reason}
                               for s in replies],
                   "completion_tokens": sum(len(s.token_ids) for s in replies), "parsed": verdict is not None} \
        | (verdict or dict.fromkeys(VERDICT))


def reader_instructions(j: dict) -> str:
    """What independent readers are told: the judge's own definitions, and how to label."""
    return ("Each line of reader-sample.jsonl gives an optimisation problem that asks for a program and two programs "
            "written for it. Decide whether the two compute their answers by the same method.\n\nWhat counts as the "
            f"method: {j['method'].strip()}\n\nThe relation is one of:\n{j['relations'].strip()}\n\nWrite one JSON "
            'line per pair to a labels file: {"reader_id": "o001", "relation": "same" | "variant" | "different", '
            '"reader": "<your name>"}\n')


def run_judge(cfg: dict, shard: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.sampler import Request

    base, j = out_dir(cfg), cfg["judge"]
    m = model_entry(cfg, j["model"])
    method.stored_manifest(base, "pairs", expected=manifest(cfg, "pairs"))
    pairs = read_jsonl_gz(base / "pairs.jsonl.gz")
    questions = {p["id"]: p["question"] for p in read_problems(cfg)}
    programs = {(lbl, "attempts", p, r["sample"]): r["program"]
                for lbl, by in attempts_by_problem(cfg).items() for p, rs in by.items() for r in rs}
    tok = AutoTokenizer.from_pretrained(m["model"])
    prompts, truncated = [], []
    for p in pairs:
        a, cut_a = method.truncate(tok, programs[method._text_key(p["a"], p["uid"])], j["solution_tokens"])
        b, cut_b = method.truncate(tok, programs[method._text_key(p["b"], p["uid"])], j["solution_tokens"])
        prompts.append(method.judge_ids(tok, j | {"thinking": False}, judge_text(j, questions[p["uid"]], a, b)))
        truncated.append((cut_a, cut_b))
    method.check_lengths(prompts, 2 * j["max_tokens"], m["server"]["max_model_len"], "judge (with its retry)")
    chunked = method._chunked(len(pairs), j["chunk_pairs"])
    d = base / "judge"
    expected = manifest(cfg, "judge")
    method.open_stage(base, expected, len(pairs), len(chunked))
    todo = method._todo(d, len(chunked), shard)
    log.info("%s judge shard %s: %d pairs in %d chunks, %d to do here", base, shard, len(pairs), len(chunked),
             len(todo))
    if todo:
        served = m | {"server": m["server"] | {"args": [*m["server"]["args"], *j["args"]]}}
        with method.serving(served, "judge", base, attach, overrides) as sampler:
            def request(i: int, attempt: int) -> Request:
                return Request(m["model"], prompts[i], 1, j["max_tokens"] * attempt,
                               stable_seed("open-tasks", "judge", pairs[i]["id"], attempt), temperature=0.0,
                               json_schema=SCHEMA)

            def generate(c: int):
                """Every pair once; a reply that does not parse once more, with twice the token budget."""
                first = sampler.generate([request(i, 1) for i in chunked[c]])
                replies = {i: list(g) for i, g in zip(chunked[c], first)}
                retry = [i for i in chunked[c] if parse_verdict(replies[i][0].text) is None]
                if retry:
                    log.info("chunk %d: %d replies did not parse; asking once more", c, len(retry))
                    for i, g in zip(retry, sampler.generate([request(i, 2) for i in retry])):
                        replies[i] += g
                return [replies[i] for i in chunked[c]]

            def score(c: int, results) -> list[dict]:
                return [verdict_record(pairs[i], j["model"], len(prompts[i]), truncated[i], replies)
                        for i, replies in zip(chunked[c], results)]

            run_chunks(lambda c: method.chunk_path(d, c), todo, generate, score, d / "timing.jsonl",
                       {"stage": "judge", "model": j["model"], "shard": shard})
    if not (base / "reader-sample.jsonl").exists() and not method._todo(d, len(chunked), "0/1"):
        write_reader_sample(base, j, cfg["pairs"]["seed"], method.read_stage(base, "judge", expected=expected),
                            questions, programs)


def write_reader_sample(base: Path, j: dict, seed: int, records: list[dict], questions: dict, programs: dict) -> None:
    chosen = method.reader_sample(records, j["reader_sample"], seed)
    sample, key = [], []
    for n, r in enumerate(chosen, 1):
        rid = f"o{n:03d}"
        sample.append({"reader_id": rid, "family": r["domain"], "problem": questions[r["uid"]],
                       "program_a": programs[method._text_key(r["a"], r["uid"])],
                       "program_b": programs[method._text_key(r["b"], r["uid"])]})
        key.append({"reader_id": rid, "pair": r["id"], "kind": r["kind"], "model_a": r["a"]["model"],
                    "model_b": r["b"]["model"], "relation": r["relation"]})
    atomic_write(base / "reader-key.jsonl", "".join(json.dumps(k) + "\n" for k in key).encode())
    atomic_write(base / "reader-instructions.txt", reader_instructions(j).encode())
    atomic_write(base / "reader-sample.jsonl", "".join(json.dumps(s) + "\n" for s in sample).encode())
    log.info("wrote the reader sample: %d pairs", len(sample))


# ---------------------------------------------------------------------------------------------------------------
# Command line


def main(argv=None) -> None:
    from evotaste.worker import log_uncommitted_changes, logged, server_options, server_overrides, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("config", type=Path)
    ap.add_argument("--model", help="subject model label (attempts)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process runs the chunks whose index is i mod n")
    ap.add_argument("--families", help="comma-separated families of the config (a smoke run, under its own name)")
    ap.add_argument("--attach", help="URL of a running vLLM server of the stage's model (development)")
    server_options(ap)
    args = ap.parse_args(argv)
    if (args.model is not None) != (args.stage == "attempts"):
        ap.error("--model is required for attempts, and only there")
    cfg = load_config(args.config, args.families)
    label = "-".join(x for x in (args.stage, args.model, args.shard.replace("/", "of")) if x)
    setup_logging(f"open-tasks-{cfg['name']}", label)
    log_uncommitted_changes(f"open-tasks-{cfg['name']}")
    if args.stage == "problems":
        logged(run_problems, cfg)
    elif args.stage == "attempts":
        logged(run_attempts, cfg, args.model, args.shard, args.attach, server_overrides(args))
    elif args.stage == "pairs":
        logged(run_pairs, cfg)
    else:
        logged(run_judge, cfg, args.shard, args.attach, server_overrides(args))


if __name__ == "__main__":
    main()
