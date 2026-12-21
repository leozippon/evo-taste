"""The judge: a plain model that names the method of each of two programs written for one problem and relates them
(same, variant, different). Its settings, definition of method and prompt are one file, configs/judge.yaml, which
every method comparison shares, so that their verdicts mean the same.

The judge decodes greedily, constrained to a JSON object with the keys `approach_a`, `approach_b`, `relation` in that
order, so both approaches are named before the verdict. A reply is parsed strictly, nothing repaired or guessed; one
that does not parse (it was cut off) is asked for once more with twice the token budget, and a pair whose second reply
fails too is recorded as unparsed. The judge sees the problem as the models saw it and the two programs as they were
run, labelled A and B; a program longer than `solution_tokens` keeps its first two thirds and its last third of that
budget, with a marker for what is left out. Thinking is disabled.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import random
import string
from pathlib import Path

import yaml

from evotaste import config, paths
from evotaste.prompts import THINK_OFF
from evotaste.sampler import Request, Server
from evotaste.seeds import stable_seed

log = logging.getLogger(__name__)
KEYS = {"model", "max_tokens", "solution_tokens", "chunk_pairs", "reader_sample", "system", "method", "relations",
        "prompt"}
RELATIONS = ("same", "variant", "different")
VERDICT = ("approach_a", "approach_b", "relation")
APPROACH_CHARS = 160  # hard cap on one approach (the prompt asks for at most 15 words)
_APPROACH = {"type": "string", "minLength": 1, "maxLength": APPROACH_CHARS}
SCHEMA = {"type": "object",
          "properties": {"approach_a": _APPROACH, "approach_b": _APPROACH, "relation": {"enum": list(RELATIONS)}},
          "required": list(VERDICT), "additionalProperties": False}
HEAD = 2 / 3  # share of a truncated program's token budget kept from its start (the rest from its end)
MAX_MODEL_LEN = 8192  # the judge's server: prompts stay under 5,000 tokens, replies under 512


def load_config(path: str | Path) -> dict:
    j = yaml.safe_load(Path(path).read_text())
    if set(j) != KEYS:
        raise ValueError(f"{path}: missing keys {sorted(KEYS - set(j))}, unknown keys {sorted(set(j) - KEYS)}")
    found = {f for _, f, _, _ in string.Formatter().parse(j["prompt"]) if f is not None}
    if found != {"method", "relations", "problem", "a", "b"}:
        raise ValueError(f"{path}: prompt has the fields {sorted(found)}; it needs method, relations, problem, a, b")
    config.load_profile(j["model"])  # the judge is a profile of configs/models.yaml
    return j


def identity(j: dict) -> dict:
    """What the judge's verdicts depend on: its whole config, and the weights (by the model's name in the model store)
    and server flags of its model."""
    profile = config.load_profile(j["model"])
    return {"judge": j, "weights": j["model"], "args": list(profile.server_args)}


def server(j: dict, log_dir: Path, overrides: dict) -> Server:
    """The judge's vLLM server on the visible GPU: its profile's flags and settings, no adapter support."""
    profile = config.load_profile(j["model"])
    return Server(paths.model(j["model"]), j["model"], dataclasses.replace(profile.server, **overrides), None,
                  log_dir / f"vllm-judge-{os.getpid()}.log", max_model_len=MAX_MODEL_LEN,
                  extra_args=profile.server_args)


def truncate(tok, text: str, budget: int) -> tuple[str, bool]:
    """The text cut to `budget` tokens (HEAD of them from its start, the rest from its end) with a marker saying how
    many were left out; whether it was cut."""
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) <= budget:
        return text, False
    head = round(budget * HEAD)
    return (tok.decode(ids[:head]) + f"\n\n[... {len(ids) - budget} tokens omitted ...]\n\n"
            + tok.decode(ids[len(ids) - (budget - head):])), True


def prompt(tok, j: dict, problem: str, a: str, b: str) -> tuple[list[int], tuple[bool, bool]]:
    """Chat-template ids of the judge's prompt for one pair, thinking disabled, and whether each program was cut."""
    a, cut_a = truncate(tok, a, j["solution_tokens"])
    b, cut_b = truncate(tok, b, j["solution_tokens"])
    user = j["prompt"].format(method=j["method"].strip(), relations=j["relations"].strip(), problem=problem, a=a, b=b)
    messages = [{"role": "system", "content": j["system"].strip()}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not text.endswith(THINK_OFF):
        raise SystemExit(f"the judge's chat template does not disable thinking (prompt ends {text[-40:]!r})")
    return tok(text, add_special_tokens=False).input_ids, (cut_a, cut_b)


def check_lengths(prompts: list[list[int]], j: dict) -> None:
    longest = max(map(len, prompts), default=0)
    if longest + 2 * j["max_tokens"] > MAX_MODEL_LEN:
        raise SystemExit(f"the longest judge prompt has {longest} tokens, which with the retry's "
                         f"{2 * j['max_tokens']} new tokens exceeds the server's {MAX_MODEL_LEN}")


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


def ask(sampler, j: dict, model: str, pairs: list[dict], prompts: list[list[int]]) -> list[list]:
    """The judge's replies for the pairs: every pair once; a reply that does not parse once more, with twice the
    token budget (a greedy retry of the same request would only repeat it)."""
    def request(i: int, attempt: int) -> Request:
        return Request(model, prompts[i], 1, j["max_tokens"] * attempt, stable_seed("judge", pairs[i]["id"], attempt),
                       temperature=0.0, json_schema=SCHEMA)

    replies = [list(group) for group in sampler.generate([request(i, 1) for i in range(len(pairs))])]
    retry = [i for i in range(len(pairs)) if parse_verdict(replies[i][0].text) is None]
    if retry:
        log.info("%d replies did not parse; asking once more", len(retry))
        for i, group in zip(retry, sampler.generate([request(i, 2) for i in retry])):
            replies[i] += group
    return replies


def verdict_record(pair: dict, j: dict, prompt_tokens: int, truncated: tuple[bool, bool], replies) -> dict:
    verdict = parse_verdict(replies[-1].text)
    return pair | {"judge": j["model"], "prompt_tokens": prompt_tokens, "truncated_a": truncated[0],
                   "truncated_b": truncated[1],
                   "replies": [{"text": s.text, "tokens": len(s.token_ids), "finish_reason": s.finish_reason}
                               for s in replies],
                   "completion_tokens": sum(len(s.token_ids) for s in replies), "parsed": verdict is not None} \
        | (verdict or dict.fromkeys(VERDICT))


def reader_sample(records: list[dict], size: int, seed: int) -> list[dict]:
    """Up to `size` judged pairs (parsed ones), spread equally over the cells of kind, first side's label, family and
    verdict, as far as each cell reaches; seeded, in a seeded order."""
    cells = collections.defaultdict(list)
    for r in records:
        if r["parsed"]:
            cells[(r["kind"], r["a"]["label"], r["family"], r["relation"])].append(r)
    queues = []
    for key in sorted(cells):
        rs = sorted(cells[key], key=lambda r: r["id"])
        random.Random(stable_seed("reader-sample", seed, *key)).shuffle(rs)
        queues.append(rs)
    chosen = []
    while len(chosen) < size and any(queues):
        for q in queues:
            if q and len(chosen) < size:
                chosen.append(q.pop())
    random.Random(stable_seed("reader-sample", seed, "order")).shuffle(chosen)
    return chosen


def reader_instructions(j: dict) -> str:
    """What independent readers are told: the judge's own definitions, and how to label."""
    return ("Each line of reader-sample.jsonl gives an optimisation problem that asks for a program and two programs "
            "written for it. Decide whether the two compute their answers by the same method.\n\nWhat counts as the "
            f"method: {j['method'].strip()}\n\nThe relation is one of:\n{j['relations'].strip()}\n\nWrite one JSON "
            'line per pair to a labels file: {"reader_id": "r001", "relation": "same" | "variant" | "different", '
            '"reader": "<your name>"}\n')
