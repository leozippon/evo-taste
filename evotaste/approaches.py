"""Approach census (docs/dev/SCALE_NOTES.md, "Approaches"): asked, without being shown any solution, to name the
methods by which a problem could be solved and then to solve it by each, does a model hold genuinely different methods,
whose answers stand on their own?

  python -m evotaste.approaches propose configs/approaches.yaml --model L
  python -m evotaste.approaches solve configs/approaches.yaml --model L
  python -m evotaste.approaches judge configs/approaches.yaml --model L
  python -m evotaste.approaches reader configs/approaches.yaml

Reads the method census run of the config's `method` (its items, the model's attempts, models, servers, and the judge
with its definitions) and writes results/method/<run>/approaches/<stage>/<label>/, chunked, resumable and chained by
manifests like the method census's stages, whose machinery it uses.

  propose  for a seeded draw of the run's items by domain (the same for every model), the plain problem and a request
           to name up to three genuinely different methods, one sentence each, without solving it: one call sampled as
           in training, constrained to a JSON list of 1 to 3 strings (a reply that does not parse is asked for once
           more with twice the token budget; then the item has no approaches)
  solve    for each proposed approach, the plain problem, "Solve it by the following approach: ...", and the item's
           answer instruction: one sample, scored by the normal verifier (a record's `sample` is the approach index)
  judge    the run's judge on every pair of an item's correct guided solutions, and on each correct guided solution
           against the model's first correct plain attempt of the run
  reader   once every judge stage is complete, a reader sample of the judged pairs (approaches/reader-*.jsonl)

Stop-file results/method/<run>/logs/approaches.stop: a running stage writes the chunks in flight and exits with
status 3; a stage started while it exists exits with status 3 at once.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import logging
import random
import re
from pathlib import Path

import yaml

from evotaste import method
from evotaste.census import CensusJob, run_chunks, sample_records
from evotaste.records import atomic_write
from evotaste.tasks import instruction, prompt_ids, score_many, stable_seed

log = logging.getLogger("evotaste.approaches")
STAGES = ("propose", "solve", "judge")
STOPPED = 3  # exit status of a stage stopped by the stop-file
KEYS = {"method", "seed", "items", "definition", "propose", "solve", "judge", "reader_sample"}
MAX_APPROACHES = 3
PROPOSALS = {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 400},
             "minItems": 1, "maxItems": MAX_APPROACHES}
# Signs that a guided solution does not read as an ordinary answer: it says it was given an approach, or it refers to
# another solution or method (the stand-alone check of the analysis; reported with examples, a lexical screen only).
NOT_STAND_ALONE = re.compile(
    r"\b(?:(?:the|this) (?:given|suggested|specified|prescribed|requested|provided|stated|required|indicated) "
    r"(?:approach|method|strategy|technique)"
    r"|as (?:instructed|suggested|requested|specified|prescribed|required)\b"
    r"|following the (?:given |suggested |specified |prescribed )?(?:approach|method|strategy)"
    r"|(?:we are|I am|I was|we were) (?:told|asked|instructed) to (?:use|solve|apply|follow)"
    r"|(?:another|the other|the previous|the provided|the original|the given|the shown|the above) "
    r"(?:solution|attempt)s?\b"
    r"|genuinely different|(?:an? )?alternative (?:method|approach|solution))", re.I)


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != KEYS:
        raise ValueError(f"{path}: missing keys {sorted(KEYS - set(cfg))}, unknown keys {sorted(set(cfg) - KEYS)}")
    method._fields(cfg["propose"]["prompt"], {"problem", "definition"}, f"{path}: propose.prompt")
    method._fields(cfg["solve"]["prompt"], {"problem", "approach", "instruction"}, f"{path}: solve.prompt")
    mcfg = method.load_config(cfg["method"])
    if cfg["definition"].strip() not in mcfg["alternatives"]["prompt"]:
        raise ValueError(f"{path}: the definition of method is not the one of {cfg['method']}'s alternatives request")
    if set(cfg["items"]) != set(method.DOMAINS):
        raise ValueError(f"{path}: items must give a count for each of {method.DOMAINS}")
    return cfg


def draw(items: list[dict], targets: dict[str, int], seed: int) -> list[dict]:
    """A seeded draw of targets[domain] items per domain from the run's items (rows of items.tsv), in the run's order;
    it depends on no model's outcomes."""
    chosen = set()
    for d in sorted(targets):
        pool = sorted(r["uid"] for r in items if r["domain"] == d)
        if len(pool) < targets[d]:
            raise ValueError(f"{d}: {targets[d]} items asked of {len(pool)}")
        chosen |= set(random.Random(stable_seed("approaches", seed, d)).sample(pool, targets[d]))
    return [r for r in items if r["uid"] in chosen]


def parse_proposals(text: str) -> list[str] | None:
    """The reply's JSON list of 1 to MAX_APPROACHES non-empty strings, stripped; else None (nothing repaired)."""
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not (isinstance(obj, list) and 1 <= len(obj) <= MAX_APPROACHES
            and all(isinstance(a, str) and a.strip() for a in obj)):
        return None
    return [a.strip() for a in obj]


def approach_pairs(label: str, items: list[tuple[str, str]], guided: dict, plain: dict, seed: int) -> list[dict]:
    """The pairs to judge for one model. items: (uid, domain); guided[uid][k]: reward of the solution by approach k;
    plain[uid]: sample index of the model's first correct plain attempt, or None.

      guided  every pair of an item's correct guided solutions
      plain   each correct guided solution against the first correct plain attempt

    The side shown first is a seeded coin flip per pair, as in method.build_pairs."""
    pairs = []

    def add(kind, pid, uid, domain, x, y):
        if random.Random(stable_seed("approaches-pairs", seed, "order", pid)).random() < 0.5:
            x, y = y, x
        pairs.append({"id": pid, "kind": kind, "uid": uid, "domain": domain, "a": x, "b": y, "of": None})

    for uid, domain in items:
        correct = sorted(k for k, r in guided.get(uid, {}).items() if r == 1.0)
        for k1, k2 in itertools.combinations(correct, 2):
            add("guided", f"guided:{label}:{uid}:{k1}-{k2}", uid, domain, method._side(label, "guided", k1),
                method._side(label, "guided", k2))
        if plain.get(uid) is not None:
            for k in correct:
                add("plain", f"plain:{label}:{uid}:{k}", uid, domain, method._side(label, "guided", k),
                    method._side(label, "attempts", plain[uid]))
    return pairs


def not_stand_alone(text: str) -> str | None:
    """The first phrase by which a guided solution says it was given an approach or refers to another solution."""
    m = NOT_STAND_ALONE.search(text)
    return m.group(0) if m else None


# ---------------------------------------------------------------------------------------------------------------
# Manifests and the stages


def _model(mcfg: dict, label: str) -> dict:
    m = mcfg["models"][label]
    return {"label": label, "weights": m["model"], "args": m["server"]["args"]}


def manifest(cfg: dict, mcfg: dict, stage: str, label: str) -> dict:
    """What a stage's records depend on, chained to the stages it reads like the method census's manifests."""
    from evotaste.verify import RULES_VERSION

    if stage == "propose":
        own = {"model": _model(mcfg, label), "draw": {"seed": cfg["seed"], "items": cfg["items"]},
               "definition": cfg["definition"], "propose": cfg["propose"]}
        up = {"items": method.manifest(mcfg, "items")["sha256"]}
    elif stage == "solve":
        own = {"model": _model(mcfg, label), "solve": cfg["solve"], "verifier_rules": RULES_VERSION}
        up = {f"approaches/propose/{label}": manifest(cfg, mcfg, "propose", label)["sha256"]}
    elif stage == "judge":
        j = mcfg["judge"]
        own = {"model": _model(mcfg, j["model"]), "judge": j, "chunk_pairs": cfg["judge"]["chunk_pairs"],
               "pairs_seed": cfg["seed"]}
        up = {f"approaches/solve/{label}": manifest(cfg, mcfg, "solve", label)["sha256"],
              f"attempts/{label}": method.manifest(mcfg, "attempts", label)["sha256"]}
    else:
        raise ValueError(f"unknown stage {stage!r}")
    body = {"stage": f"approaches/{stage}", "model": label, "config": own, "upstream": up}
    return body | {"sha256": method._sha(body)}


class Stopped(Exception):
    pass


def stop_file(base: Path) -> Path:
    return base / "logs" / "approaches.stop"


def _run_chunked(base: Path, stage: str, label: str, expected: dict, n_jobs: int, size: int, m: dict,
                 attach: str | None, overrides: dict, make_generate, score) -> None:
    """Open the stage, then generate and score its missing chunks on a server of model entry `m`, stopping at a chunk
    boundary when the stop-file appears."""
    chunked = method._chunked(n_jobs, size)
    name = f"approaches/{stage}"
    d = method.stage_dir(base, name, label)
    method.open_stage(base, expected, n_jobs, len(chunked))
    todo = method._todo(d, len(chunked), "0/1")
    log.info("%s %s of %s: %d jobs in %d chunks, %d to do", base, name, label, n_jobs, len(chunked), len(todo))
    if not todo:
        return
    stop = stop_file(base)
    if stop.exists():
        log.warning("stop-file %s exists; not starting", stop)
        raise SystemExit(STOPPED)
    with method.serving(m, f"approaches-{stage}-{label}", base, attach, overrides) as sampler:
        generate_jobs = make_generate(sampler)

        def generate(c: int):
            if stop.exists():
                raise Stopped
            return generate_jobs(chunked[c])

        try:
            run_chunks(lambda c: method.chunk_path(d, c), todo, generate, lambda c, res: score(c, chunked[c], res),
                       d / "timing.jsonl", {"stage": name, "model": label, "shard": "0/1"})
        except Stopped:
            log.warning("stop-file %s: the chunks in flight are written; stopping", stop)
            raise SystemExit(STOPPED) from None


def _drawn(cfg: dict, mcfg: dict, base: Path) -> tuple[list[dict], dict]:
    items = draw(method.read_items(base), cfg["items"], cfg["seed"])
    return items, dict(zip((r["uid"] for r in items), method._tasks_of(mcfg, items)))


def run_propose(cfg: dict, mcfg: dict, label: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.sampler import Request

    base, m, p = method.out_dir(mcfg, None), mcfg["models"][label], cfg["propose"]
    items, tasks = _drawn(cfg, mcfg, base)
    order = [tasks[r["uid"]] for r in items]
    tok = AutoTokenizer.from_pretrained(m["model"])
    method.check_thinking_off(tok, m["model"])
    prompts = [prompt_ids(tok, p["prompt"].format(problem=t.problem, definition=cfg["definition"].strip()))
               for t in order]
    method.check_lengths(prompts, 2 * p["max_tokens"], m["server"]["max_model_len"], f"propose of {label}")

    def make_generate(sampler):
        def request(i: int, attempt: int) -> Request:
            return Request(m["model"], prompts[i], 1, p["max_tokens"] * attempt,
                           stable_seed("approaches", "propose", label, order[i].uid, attempt), json_schema=PROPOSALS)

        def generate(idx: list[int]):
            replies = {i: list(g) for i, g in zip(idx, sampler.generate([request(i, 1) for i in idx]))}
            retry = [i for i in idx if parse_proposals(replies[i][0].text) is None]
            if retry:
                for i, g in zip(retry, sampler.generate([request(i, 2) for i in retry])):
                    replies[i] += g
            return [replies[i] for i in idx]
        return generate

    def score(c: int, idx: list[int], results) -> list[dict]:
        method.check_think_tags(c, [r[-1:] for r in results])
        out = []
        for i, replies in zip(idx, results):
            found = parse_proposals(replies[-1].text)
            out.append({"uid": order[i].uid, "domain": order[i].domain, "model": label, "approaches": found,
                        "parsed": found is not None, "think_tag": method.think_tag(replies[-1].text),
                        "replies": [{"text": s.text, "tokens": len(s.token_ids), "finish_reason": s.finish_reason}
                                    for s in replies],
                        "completion_tokens": sum(len(s.token_ids) for s in replies)})
        return out

    _run_chunked(base, "propose", label, manifest(cfg, mcfg, "propose", label), len(order), p["chunk_items"], m,
                 attach, overrides, make_generate, score)


def run_solve(cfg: dict, mcfg: dict, label: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.sampler import Request

    base, m, s = method.out_dir(mcfg, None), mcfg["models"][label], cfg["solve"]
    _, tasks = _drawn(cfg, mcfg, base)
    proposals = method.read_stage(base, "approaches/propose", label, manifest(cfg, mcfg, "propose", label))
    jobs = [(tasks[r["uid"]], k, a) for r in proposals if r["parsed"] for k, a in enumerate(r["approaches"])]
    tok = AutoTokenizer.from_pretrained(m["model"])
    method.check_thinking_off(tok, m["model"])
    prompts = [prompt_ids(tok, s["prompt"].format(problem=t.problem, approach=a,
                                                  instruction=instruction(t.kind, t.gold, t.wrapper)))
               for t, _, a in jobs]
    method.check_lengths(prompts, s["max_tokens"], m["server"]["max_model_len"], f"solve of {label}")

    def make_generate(sampler):
        def generate(idx: list[int]):
            return sampler.generate([Request(m["model"], prompts[i], 1, s["max_tokens"],
                                             stable_seed("approaches", "solve", label, jobs[i][0].uid, jobs[i][1]))
                                     for i in idx])
        return generate

    def score(c: int, idx: list[int], results) -> list[dict]:
        method.check_think_tags(c, results)
        scores = score_many([(jobs[i][0], g[0].text, g[0].finish_reason) for i, g in zip(idx, results)])
        out = []
        for i, group, sc in zip(idx, results, scores):
            task, k, approach = jobs[i]
            r = sample_records("approaches", CensusJob(task, 1, None, f"approach-{k}"), group, [sc])[0]
            smp = group[0]
            out.append(r | {"sample": k, "approach": approach, "model": label, "logprob_sum": smp.logprob,
                            "logprob_mean": smp.logprob / len(smp.token_ids), "think_tag": method.think_tag(smp.text)})
        return out

    _run_chunked(base, "solve", label, manifest(cfg, mcfg, "solve", label), len(jobs), s["chunk_jobs"], m, attach,
                 overrides, make_generate, score)


def _pairs_of(cfg: dict, mcfg: dict, base: Path, label: str) -> tuple[list[dict], dict]:
    """The model's pairs to judge and the texts of their sides."""
    items, _ = _drawn(cfg, mcfg, base)
    solved = method.read_stage(base, "approaches/solve", label, manifest(cfg, mcfg, "solve", label))
    attempts = method.read_stage(base, "attempts", label, method.manifest(mcfg, "attempts", label))
    guided = collections.defaultdict(dict)
    texts = {}
    for r in solved:
        guided[r["uid"]][r["sample"]] = r["reward"]
        texts[(label, "guided", r["uid"], r["sample"])] = r["text"]
    for r in attempts:
        texts[(label, "attempts", r["uid"], r["sample"])] = r["text"]
    plain = {u: r["sample"] for u, r in method.references(attempts).items()}
    pairs = approach_pairs(label, [(r["uid"], r["domain"]) for r in items], guided, plain, cfg["seed"])
    return pairs, texts


def run_judge(cfg: dict, mcfg: dict, label: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.sampler import Request

    base, j = method.out_dir(mcfg, None), mcfg["judge"]
    jm = mcfg["models"][j["model"]]
    _, tasks = _drawn(cfg, mcfg, base)
    pairs, texts = _pairs_of(cfg, mcfg, base, label)
    tok = AutoTokenizer.from_pretrained(jm["model"])
    prompts, cut = [], []
    for p in pairs:
        a, ca = method.truncate(tok, texts[method._text_key(p["a"], p["uid"])], j["solution_tokens"])
        b, cb = method.truncate(tok, texts[method._text_key(p["b"], p["uid"])], j["solution_tokens"])
        prompts.append(method.judge_ids(tok, j, method.judge_text(j, tasks[p["uid"]].question, a, b, p["domain"])))
        cut.append((ca, cb))
    method.check_lengths(prompts, 2 * j["max_tokens"], jm["server"]["max_model_len"], "approaches judge")
    thinking = bool(j["thinking"])
    served = jm | {"server": jm["server"] | {"args": [*jm["server"]["args"], *j["args"]]}}

    def make_generate(sampler):
        def request(i: int, attempt: int) -> Request:
            return Request(jm["model"], prompts[i], 1, j["max_tokens"] * attempt,
                           stable_seed("approaches", "judge", pairs[i]["id"], attempt), temperature=0.0,
                           json_schema=method.SCHEMA)

        def generate(idx: list[int]):
            replies = {i: list(g) for i, g in zip(idx, sampler.generate([request(i, 1) for i in idx]))}
            retry = [i for i in idx if method.parse_verdict(replies[i][0].text, thinking)[0] is None]
            if retry:
                for i, g in zip(retry, sampler.generate([request(i, 2) for i in retry])):
                    replies[i] += g
            return [replies[i] for i in idx]
        return generate

    def score(c: int, idx: list[int], results) -> list[dict]:
        return [method.verdict_record(pairs[i], j["model"], len(prompts[i]), cut[i], replies, thinking)
                for i, replies in zip(idx, results)]

    _run_chunked(base, "judge", label, manifest(cfg, mcfg, "judge", label), len(pairs), cfg["judge"]["chunk_pairs"],
                 served, attach, overrides, make_generate, score)


def run_reader(cfg: dict, mcfg: dict) -> None:
    """A reader sample of the judged pairs of every model, written once (stratified as the method census's)."""
    base = method.out_dir(mcfg, None)
    out = base / "approaches"
    if (out / "reader-sample.jsonl").exists():
        log.info("%s exists; not redrawn", out / "reader-sample.jsonl")
        return
    _, tasks = _drawn(cfg, mcfg, base)
    records, texts = [], {}
    for label in mcfg["models"]:
        records += method.read_stage(base, "approaches/judge", label, manifest(cfg, mcfg, "judge", label))
        texts |= _pairs_of(cfg, mcfg, base, label)[1]
    chosen = method.reader_sample(records, cfg["reader_sample"], cfg["seed"])
    sample, key = [], []
    for n, r in enumerate(chosen, 1):
        rid = f"a{n:03d}"
        sample.append({"reader_id": rid, "domain": r["domain"], "problem": tasks[r["uid"]].question,
                       "solution_a": texts[method._text_key(r["a"], r["uid"])],
                       "solution_b": texts[method._text_key(r["b"], r["uid"])]})
        key.append({"reader_id": rid, "pair": r["id"], "kind": r["kind"], "model_a": r["a"]["model"],
                    "model_b": r["b"]["model"], "derives_a": r["derives_a"], "derives_b": r["derives_b"],
                    "relation": r["relation"]})
    atomic_write(out / "reader-key.jsonl", "".join(json.dumps(k) + "\n" for k in key).encode())
    atomic_write(out / "reader-instructions.txt", method.reader_instructions(mcfg["judge"]).encode())
    atomic_write(out / "reader-sample.jsonl", "".join(json.dumps(s) + "\n" for s in sample).encode())
    log.info("wrote the approaches reader sample: %d pairs", len(sample))


def main(argv=None) -> None:
    from evotaste.worker import log_uncommitted_changes, logged, server_options, server_overrides, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=(*STAGES, "reader"))
    ap.add_argument("config", type=Path)
    ap.add_argument("--model", help="subject model label (propose, solve, judge)")
    ap.add_argument("--attach", help="URL of a running vLLM server of the stage's model (development)")
    server_options(ap)
    args = ap.parse_args(argv)
    if (args.model is not None) != (args.stage != "reader"):
        ap.error("--model is required for propose, solve and judge, and only there")
    cfg = load_config(args.config)
    mcfg = method.load_config(cfg["method"])
    if args.model is not None and args.model not in mcfg["models"]:
        ap.error(f"--model must be one of {sorted(mcfg['models'])}")
    setup_logging(f"method-{mcfg['name']}", f"approaches-{args.stage}-{args.model or 'all'}")
    log_uncommitted_changes(f"method-{mcfg['name']}")
    if args.stage == "reader":
        logged(run_reader, cfg, mcfg)
    else:
        run = {"propose": run_propose, "solve": run_solve, "judge": run_judge}[args.stage]
        logged(run, cfg, mcfg, args.model, args.attach, server_overrides(args))


if __name__ == "__main__":
    main()
