"""Rescue census (docs/dev/SCALE_NOTES.md, "Rescues"): on problems where a model's own attempt failed, does asking for
a different method solve more than asking it to try again, and more than a fresh plain attempt?

  python -m evotaste.rescues configs/rescues.yaml --model L [--shard i/n] [--attach URL] [server overrides]

Reads the finished attempts of one subject model in the method census named by the config's `method` (its items,
attempts, model and server settings) and writes results/method/<run>/rescues/<label>/ (manifest, chunks, timing),
chunked, resumable and shardable like the method census's stages, whose machinery it uses.

Items. For every item of the run one of the model's attempts is designated by a seeded draw made before looking at any
outcome; the item qualifies when that attempt is wrong and was not cut off, and at most `cap` qualifying items are kept
by a seeded draw. Because qualification depends on the designated attempt alone, the model's other attempts on a
qualifying item are untouched by the selection, so their pass rate (leave-one-out) estimates a fresh plain attempt on
the selected items without bias. Choosing the first wrong attempt of an item selected for having one, or ranking items
by the model's own stratum, would select on those other attempts: they would hold all of the item's successes, and
their pass rate would overestimate a fresh attempt by a factor of up to 8/7.

Conditions, `samples` each, both showing the designated attempt as "an attempted solution to this problem, which may or
may not be correct": `different`, the alternatives stage's request for a genuinely different method (read from the
method config, so both stages ask in the same words); `again`, the config's request to solve the problem again. The
item's own answer instruction comes last, and answers are scored by its normal verifier.
"""

from __future__ import annotations

import argparse
import collections
import logging
import random
from pathlib import Path

import yaml

from evotaste import method
from evotaste.census import CensusJob, run_chunks, sample_records
from evotaste.tasks import Task, instruction, prompt_ids, score_many, stable_seed

log = logging.getLogger("evotaste.rescues")
CONDITIONS = ("different", "again")
KEYS = {"method", "seed", "cap", "samples", "max_tokens", "chunk_items", "again", "prompt"}


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != KEYS:
        raise ValueError(f"{path}: missing keys {sorted(KEYS - set(cfg))}, unknown keys {sorted(set(cfg) - KEYS)}")
    method._fields(cfg["prompt"], {"problem", "attempt", "request", "instruction"}, f"{path}: prompt")
    return cfg


def different_request(mcfg: dict) -> str:
    """The alternatives stage's request: its prompt between the shown solution and the answer instruction."""
    _, found, rest = mcfg["alternatives"]["prompt"].partition("</solution>")
    request, closed, _ = rest.partition("{instruction}")
    if not (found and closed and request.strip()):
        raise ValueError("the method config's alternatives prompt has no request between </solution> and {instruction}")
    return request.strip()


def requests(cfg: dict, mcfg: dict) -> dict[str, str]:
    return {"different": different_request(mcfg), "again": cfg["again"].strip()}


def manifest(cfg: dict, mcfg: dict, label: str) -> dict:
    """What a model's rescue records depend on, chained to its attempts stage like the method census's manifests."""
    from evotaste.verify import RULES_VERSION

    m = mcfg["models"][label]
    body = {"stage": "rescues", "model": label,
            "config": {"model": {"label": label, "weights": m["model"], "args": m["server"]["args"]},
                       "rescues": {k: v for k, v in cfg.items() if k != "method"}, "requests": requests(cfg, mcfg),
                       "verifier_rules": RULES_VERSION},
            "upstream": {f"attempts/{label}": method.manifest(mcfg, "attempts", label)["sha256"]}}
    return body | {"sha256": method._sha(body)}


def designated(label: str, uid: str, samples: int, seed: int) -> int:
    """The attempt shown for an item: a seeded draw that depends on no outcome."""
    return random.Random(stable_seed("rescues", seed, label, uid)).randrange(samples)


def select(records: list[dict], uids: list[str], label: str, seed: int, cap: int) -> list[dict]:
    """The designated attempt of each selected item, in the order of `uids`: items whose designated attempt is wrong
    and stopped by itself, at most `cap` of them by a seeded draw."""
    by_uid = collections.defaultdict(list)
    for r in records:
        by_uid[r["uid"]].append(r)
    eligible = []
    for uid in uids:
        rs = sorted(by_uid[uid], key=lambda r: r["sample"])
        r = rs[designated(label, uid, len(rs), seed)]
        if r["reward"] == 0 and not r["truncated"]:
            eligible.append(r)
    if len(eligible) > cap:
        keep = random.Random(stable_seed("rescues", seed, label, "cap")).sample(range(len(eligible)), cap)
        eligible = [eligible[i] for i in sorted(keep)]
    return eligible


def leave_one_out(records: list[dict], shown: int) -> tuple[int, int]:
    """(passes, attempts) of an item's attempts other than the shown one: the plain-resample estimate."""
    others = [r for r in records if r["sample"] != shown]
    return sum(r["reward"] == 1.0 for r in others), len(others)


def rescue_question(template: str, request: str, task: Task, attempt: str) -> str:
    return template.format(problem=task.problem, attempt=attempt.strip(), request=request,
                           instruction=instruction(task.kind, task.gold, task.wrapper))


def run(config: Path, label: str, shard: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.sampler import Request

    cfg = load_config(config)
    mcfg = method.load_config(cfg["method"])
    if label not in mcfg["models"]:
        raise SystemExit(f"--model must be one of {sorted(mcfg['models'])}")
    base, m = method.out_dir(mcfg, None), mcfg["models"][label]
    expected = manifest(cfg, mcfg, label)
    attempts = method.read_stage(base, "attempts", label, method.manifest(mcfg, "attempts", label))
    items = method.read_items(base)
    uids = [r["uid"] for r in items]
    tasks = dict(zip(uids, method._tasks_of(mcfg, items)))
    shown = select(attempts, uids, label, cfg["seed"], cfg["cap"])
    asks = requests(cfg, mcfg)
    jobs = [(tasks[r["uid"]], condition, r) for r in shown for condition in CONDITIONS]
    tok = AutoTokenizer.from_pretrained(m["model"])
    method.check_thinking_off(tok, m["model"])
    prompts = [prompt_ids(tok, rescue_question(cfg["prompt"], asks[c], t, r["text"])) for t, c, r in jobs]
    method.check_lengths(prompts, cfg["max_tokens"], m["server"]["max_model_len"], f"rescues of {label}")
    chunked = method._chunked(len(jobs), cfg["chunk_items"])
    d = method.stage_dir(base, "rescues", label)
    method.open_stage(base, expected, len(jobs), len(chunked))
    todo = method._todo(d, len(chunked), shard)
    log.info("%s rescues of %s shard %s: %d items, %d jobs in %d chunks, %d to do here", base, label, shard, len(shown),
             len(jobs), len(chunked), len(todo))
    if not todo:
        return
    with method.serving(m, f"rescues-{label}", base, attach, overrides) as sampler:
        def generate(c: int):
            return sampler.generate([Request(m["model"], prompts[i], cfg["samples"], cfg["max_tokens"],
                                             stable_seed("rescues", label, jobs[i][1], jobs[i][0].uid))
                                     for i in chunked[c]])

        def score(c: int, results) -> list[dict]:
            thinking = sum("<think>" in s.text or "</think>" in s.text for group in results for s in group)
            if thinking:
                raise RuntimeError(f"chunk {c}: {thinking} samples contain a thinking block; not writing it")
            flat = [(jobs[i][0], s.text, s.finish_reason) for i, group in zip(chunked[c], results) for s in group]
            scores = iter(score_many(flat))
            out = []
            for i, group in zip(chunked[c], results):
                task, condition, r = jobs[i]
                records = sample_records("rescues", CensusJob(task, len(group), None, condition), group,
                                         [next(scores) for _ in group])
                for rec, s in zip(records, group):
                    rec |= {"model": label, "condition": condition, "shown": r["sample"], "logprob_sum": s.logprob,
                            "logprob_mean": s.logprob / len(s.token_ids)}
                out += records
            return out

        run_chunks(lambda c: method.chunk_path(d, c), todo, generate, score, d / "timing.jsonl",
                   {"stage": "rescues", "model": label, "shard": shard})


def main(argv=None) -> None:
    from evotaste.worker import log_uncommitted_changes, logged, server_options, server_overrides, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: this process runs the chunks whose index is i mod n")
    ap.add_argument("--attach", help="URL of a running vLLM server of the model (development)")
    server_options(ap)
    args = ap.parse_args(argv)
    name = method.load_config(load_config(args.config)["method"])["name"]
    setup_logging(f"method-{name}", f"rescues-{args.model}-{args.shard.replace('/', 'of')}")
    log_uncommitted_changes(f"method-{name}")
    logged(run, args.config, args.model, args.shard, args.attach, server_overrides(args))


if __name__ == "__main__":
    main()
