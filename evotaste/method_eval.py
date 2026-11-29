"""Method comparison of trained members (docs/dev/SCALE_NOTES.md, "Method comparison of members"): do a training
run's members solve problems by another method than the base model, or than their siblings? Reads evaluation records
only; no generation.

  python -m evotaste.method_eval pairs configs/method-eval/<name>.yaml
  python -m evotaste.method_eval judge configs/method-eval/<name>.yaml [--shard i/n] [server overrides]
  python -m evotaste.method_eval reader configs/method-eval/<name>.yaml
  python -m evotaste.analysis.method_eval configs/method-eval/<name>.yaml [--labels FILE ...] [--boot 1000]

The config names the run, the selection evaluation tags and which labels to read from each (a label is read from one
tag only), the base model's label, and every member's lineage and arm, which define the kinds of pair explicitly:

  member-base  a member's correct answer against a correct answer of the base model on the same item
  sibling      two members of one lineage in different arms (gN-own against gN-pln)
  cousin       two members of one arm in different lineages (gA-pln against gB-pln)
  base-base    two different correct answers of the base model on one item (the floor)

Only real-data selection items are used (procedural families excluded); a unit (a member, a pair of members, or the
base model) gets at most `cap` items (`cousin_cap` for a pair of cousins, of which a member has several), spread over
the domains as evenly as availability allows, drawn seeded; the side shown first is a seeded coin flip. The judge is
the method census's (its config's judge section: the plain base model on its server, never an adapter, with its prompt,
definitions and derive flags), and its stage is chunked, resumable and shardable. Records are read only from
runs/<run>/eval/selection/<tag>/ of complete evaluations, every record must be of the selection suite, and every uid
must belong to the open selection part: the vault is refused by construction. Output under the config's `out`, chained
by manifests to the evaluations' summaries.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import logging
import random
from pathlib import Path

import yaml

from evotaste import method
from evotaste.census import run_chunks
from evotaste.records import atomic_write, read_json, read_jsonl_gz, write_jsonl_gz
from evotaste.tasks import Suites, stable_seed

log = logging.getLogger("evotaste.method_eval")
KINDS = ("member-base", "sibling", "cousin", "base-base")
KEYS = {"run", "tags", "base", "members", "seed", "cap", "cousin_cap", "judge", "chunk_pairs", "reader_sample", "out"}
SUITE = "selection"


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != KEYS:
        raise ValueError(f"{path}: missing keys {sorted(KEYS - set(cfg))}, unknown keys {sorted(set(cfg) - KEYS)}")
    read = [label for labels in cfg["tags"].values() for label in labels]
    if len(read) != len(set(read)):
        raise ValueError(f"{path}: a label is read from more than one tag")
    if cfg["base"] in cfg["members"] or set(read) != {cfg["base"], *cfg["members"]}:
        raise ValueError(f"{path}: the tags must provide exactly the base label and the members")
    if any(set(m) != {"lineage", "arm"} for m in cfg["members"].values()):
        raise ValueError(f"{path}: every member needs a lineage and an arm")
    if any("/" in t or t in (".", "..") for t in cfg["tags"]):
        raise ValueError(f"{path}: a tag is a directory name")
    return cfg


def relations(members: dict) -> dict[str, list[tuple[str, str]]]:
    """The member pairs of each kind from the explicit mapping: siblings share a lineage and differ in arm, cousins
    share an arm and differ in lineage."""
    labels = sorted(members)
    out = {"sibling": [], "cousin": []}
    for a, b in itertools.combinations(labels, 2):
        ma, mb = members[a], members[b]
        if ma["lineage"] == mb["lineage"] and ma["arm"] != mb["arm"]:
            out["sibling"].append((a, b))
        elif ma["arm"] == mb["arm"] and ma["lineage"] != mb["lineage"]:
            out["cousin"].append((a, b))
    return out


def read_selection(run_dir: str | Path, tags: dict[str, list[str]]) -> dict[str, list[dict]]:
    """label -> its records, from complete selection evaluations only (each label from the tag that names it)."""
    groups = {}
    for tag, labels in tags.items():
        out = Path(run_dir) / "eval" / SUITE / tag
        if not (out / "params.json").exists() or read_json(out / "params.json")["suite"] != SUITE:
            raise SystemExit(f"{out}: not a selection evaluation")
        if not (out / "summary.json").exists():
            raise SystemExit(f"{out}: the evaluation is incomplete (no summary.json)")
        found = collections.defaultdict(list)
        for f in sorted(out.glob("records-*.jsonl.gz")):
            for r in read_jsonl_gz(f):
                if r["suite"] != SUITE:
                    raise ValueError(f"{f}: a record of suite {r['suite']!r}")
                found[r["adapter"]].append(r)
        missing = set(labels) - set(found)
        if missing:
            raise SystemExit(f"{out}: no records of {sorted(missing)}")
        groups |= {label: found[label] for label in labels}
    return groups


def check_open(groups: dict[str, list[dict]], suites_path: str | Path) -> None:
    """Every real-data uid must be an item of the open selection part (a count only: a stray uid could be a vault
    uid)."""
    suites = Suites(suites_path)
    open_uids = {t.uid for s in suites.selection for t in suites.items(s, SUITE)}
    stray = sum(r["uid"] not in open_uids for rs in groups.values() for r in rs if r["kind"] != "procedural")
    if stray:
        raise RuntimeError(f"{stray} records are not of the open selection part")


def correct(groups: dict[str, list[dict]]) -> tuple[dict, dict]:
    """(label -> uid -> sorted sample indices of correct answers, uid -> domain), real-data items only."""
    out, domain = {}, {}
    for label, rs in groups.items():
        out[label] = collections.defaultdict(list)
        for r in rs:
            if r["kind"] == "procedural":
                continue
            domain[r["uid"]] = r["domain"]
            if r["reward"] == 1.0:
                out[label][r["uid"]].append(r["sample"])
        for v in out[label].values():
            v.sort()
    return out, domain


def balanced(uids: list[str], domain: dict[str, str], cap: int, rng: random.Random) -> list[str]:
    """At most `cap` of the uids, spread over their domains as evenly as availability allows, seeded."""
    by = collections.defaultdict(list)
    for u in sorted(uids):
        by[domain[u]].append(u)
    take, left = {}, min(cap, len(uids))
    for i, d in enumerate(sorted(by, key=lambda d: (len(by[d]), d))):  # smallest pools first
        take[d] = min(len(by[d]), left // (len(by) - i))
        left -= take[d]
    return sorted(u for d in sorted(by) for u in rng.sample(by[d], take[d]))


def build_pairs(ok: dict, domain: dict, base: str, members: dict, seed: int, cap: int, cousin_cap: int) -> list[dict]:
    """The pairs of every kind (see the module docstring); ok[label][uid]: sorted correct sample indices."""
    pairs = []

    def side(label, sample):
        return {"model": label, "stage": "eval", "sample": sample}

    def add(kind, unit, uid, x, y, **extra):
        pid = f"{kind}:{unit}:{uid}"
        if random.Random(stable_seed("method-eval", seed, "order", pid)).random() < 0.5:
            x, y = y, x
        pairs.append({"id": pid, "kind": kind, "unit": unit, "uid": uid, "domain": domain[uid], "a": x, "b": y,
                      "of": None, **extra})

    def rng(*key):
        return random.Random(stable_seed("method-eval", seed, *key))

    for m in sorted(members):
        both = [u for u in ok[m] if ok[base].get(u)]
        for u in balanced(both, domain, cap, rng("member-base", m)):
            add("member-base", m, u, side(m, ok[m][u][0]), side(base, rng("base-sample", m, u).choice(ok[base][u])),
                arm=members[m]["arm"], lineage=members[m]["lineage"])
    rel = relations(members)
    for kind, limit in (("sibling", cap), ("cousin", cousin_cap)):
        for a, b in rel[kind]:
            both = [u for u in ok[a] if ok[b].get(u)]
            extra = ({"lineage": members[a]["lineage"]} if kind == "sibling" else {"arm": members[a]["arm"]})
            for u in balanced(both, domain, limit, rng(kind, a, b)):
                add(kind, f"{a}+{b}", u, side(a, ok[a][u][0]), side(b, ok[b][u][0]), **extra)
    two = [u for u, s in ok[base].items() if len(s) >= 2]
    for u in balanced(two, domain, cap, rng("base-base")):
        s1, s2 = rng("base-base-samples", u).sample(ok[base][u], 2)
        add("base-base", base, u, side(base, s1), side(base, s2))
    return pairs


def reader_sample(records: list[dict], size: int, seed: int) -> list[dict]:
    """Up to `size` parsed judged pairs spread equally over the cells of kind and verdict, seeded, in a seeded order."""
    cells = collections.defaultdict(list)
    for r in records:
        if r["parsed"]:
            cells[(r["kind"], r["relation"])].append(r)
    queues = []
    for key in sorted(cells):
        rs = sorted(cells[key], key=lambda r: r["id"])
        random.Random(stable_seed("method-eval-reader", seed, *key)).shuffle(rs)
        queues.append(rs)
    chosen = []
    while len(chosen) < size and any(queues):
        for q in queues:
            if q and len(chosen) < size:
                chosen.append(q.pop())
    random.Random(stable_seed("method-eval-reader", seed, "order")).shuffle(chosen)
    return chosen


# ---------------------------------------------------------------------------------------------------------------
# Manifests and stages


def _summary_sha(cfg: dict) -> dict[str, str]:
    return {f"eval/{tag}": hashlib.sha256((Path(cfg["run"]) / "eval" / SUITE / tag / "summary.json").read_bytes())
            .hexdigest() for tag in cfg["tags"]}


def manifest(cfg: dict, stage: str) -> dict:
    if stage == "pairs":
        own = {k: cfg[k] for k in ("run", "tags", "base", "members", "seed", "cap", "cousin_cap")}
        up = _summary_sha(cfg)
    elif stage == "judge":
        mcfg = method.load_config(cfg["judge"])
        j = mcfg["judge"]
        m = mcfg["models"][j["model"]]
        own = {"model": {"weights": m["model"], "args": m["server"]["args"]}, "judge": j,
               "chunk_pairs": cfg["chunk_pairs"]}
        up = {"pairs": manifest(cfg, "pairs")["sha256"]}
    else:
        raise ValueError(stage)
    body = {"stage": stage, "model": None, "config": own, "upstream": up}
    return body | {"sha256": method._sha(body)}


def _inputs(cfg: dict) -> tuple[dict, dict, dict]:
    """(records by label, texts by (label, stage, uid, sample), question by uid) after the open-part check."""
    groups = read_selection(cfg["run"], cfg["tags"])
    check_open(groups, method.load_config(cfg["judge"])["suites"])
    texts = {(label, "eval", r["uid"], r["sample"]): r["text"] for label, rs in groups.items() for r in rs}
    questions = {r["uid"]: r["question"] for rs in groups.values() for r in rs}
    return groups, texts, questions


def run_pairs(cfg: dict) -> None:
    out = Path(cfg["out"])
    expected = manifest(cfg, "pairs")
    if (out / "pairs.jsonl.gz").exists():
        method.stored_manifest(out, "pairs", expected=expected)
        log.info("%s exists; the pairs are never redrawn", out / "pairs.jsonl.gz")
        return
    groups, _, _ = _inputs(cfg)
    ok, domain = correct(groups)
    pairs = build_pairs(ok, domain, cfg["base"], cfg["members"], cfg["seed"], cfg["cap"], cfg["cousin_cap"])
    method.open_stage(out, expected, len(pairs), 1)
    write_jsonl_gz(out / "pairs.jsonl.gz", pairs)
    log.info("wrote %d pairs: %s", len(pairs), dict(collections.Counter(p["kind"] for p in pairs)))


def run_judge(cfg: dict, shard: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.sampler import Request

    out = Path(cfg["out"])
    mcfg = method.load_config(cfg["judge"])
    j = mcfg["judge"]
    jm = mcfg["models"][j["model"]]
    method.stored_manifest(out, "pairs", expected=manifest(cfg, "pairs"))
    pairs = read_jsonl_gz(out / "pairs.jsonl.gz")
    _, texts, questions = _inputs(cfg)
    tok = AutoTokenizer.from_pretrained(jm["model"])
    prompts, cut = [], []
    for p in pairs:
        a, ca = method.truncate(tok, texts[method._text_key(p["a"], p["uid"])], j["solution_tokens"])
        b, cb = method.truncate(tok, texts[method._text_key(p["b"], p["uid"])], j["solution_tokens"])
        prompts.append(method.judge_ids(tok, j, method.judge_text(j, questions[p["uid"]], a, b, p["domain"])))
        cut.append((ca, cb))
    method.check_lengths(prompts, 2 * j["max_tokens"], jm["server"]["max_model_len"], "method-eval judge")
    chunked = method._chunked(len(pairs), cfg["chunk_pairs"])
    d = out / "judge"
    method.open_stage(out, manifest(cfg, "judge"), len(pairs), len(chunked))
    todo = method._todo(d, len(chunked), shard)
    log.info("%s judge shard %s: %d pairs in %d chunks, %d to do here", out, shard, len(pairs), len(chunked), len(todo))
    thinking = bool(j["thinking"])
    if todo:
        served = jm | {"server": jm["server"] | {"args": [*jm["server"]["args"], *j["args"]]}}
        with method.serving(served, "method-eval-judge", out, attach, overrides) as sampler:
            def request(i: int, attempt: int) -> Request:
                return Request(jm["model"], prompts[i], 1, j["max_tokens"] * attempt,
                               stable_seed("method-eval", "judge", pairs[i]["id"], attempt), temperature=0.0,
                               json_schema=method.SCHEMA)

            def generate(c: int):
                first = sampler.generate([request(i, 1) for i in chunked[c]])
                replies = {i: list(g) for i, g in zip(chunked[c], first)}
                retry = [i for i in chunked[c] if method.parse_verdict(replies[i][0].text, thinking)[0] is None]
                if retry:
                    for i, g in zip(retry, sampler.generate([request(i, 2) for i in retry])):
                        replies[i] += g
                return [replies[i] for i in chunked[c]]

            def score(c: int, results) -> list[dict]:
                return [method.verdict_record(pairs[i], j["model"], len(prompts[i]), cut[i], replies, thinking)
                        for i, replies in zip(chunked[c], results)]

            run_chunks(lambda c: method.chunk_path(d, c), todo, generate, score, d / "timing.jsonl",
                       {"stage": "method-eval judge", "shard": shard})


def run_reader(cfg: dict) -> None:
    out = Path(cfg["out"])
    if (out / "reader-sample.jsonl").exists():
        log.info("%s exists; not redrawn", out / "reader-sample.jsonl")
        return
    records = method.read_stage(out, "judge", expected=manifest(cfg, "judge"))
    _, texts, questions = _inputs(cfg)
    chosen = reader_sample(records, cfg["reader_sample"], cfg["seed"])
    sample, key = [], []
    for n, r in enumerate(chosen, 1):
        rid = f"e{n:03d}"
        sample.append({"reader_id": rid, "domain": r["domain"], "problem": questions[r["uid"]],
                       "solution_a": texts[method._text_key(r["a"], r["uid"])],
                       "solution_b": texts[method._text_key(r["b"], r["uid"])]})
        key.append({"reader_id": rid, "pair": r["id"], "kind": r["kind"], "model_a": r["a"]["model"],
                    "model_b": r["b"]["model"], "derives_a": r["derives_a"], "derives_b": r["derives_b"],
                    "relation": r["relation"]})
    atomic_write(out / "reader-key.jsonl", "".join(json.dumps(k) + "\n" for k in key).encode())
    atomic_write(out / "reader-instructions.txt",
                 method.reader_instructions(method.load_config(cfg["judge"])["judge"]).encode())
    atomic_write(out / "reader-sample.jsonl", "".join(json.dumps(s) + "\n" for s in sample).encode())
    log.info("wrote the reader sample: %d pairs", len(sample))


def main(argv=None) -> None:
    from evotaste.worker import logged, server_options, server_overrides, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("pairs", "judge", "reader"))
    ap.add_argument("config", type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: this process judges the chunks whose index is i mod n")
    ap.add_argument("--attach", help="URL of a running vLLM server of the judge model (development)")
    server_options(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(f"method-eval-{Path(cfg['out']).name}", f"{args.stage}-{args.shard.replace('/', 'of')}")
    if args.stage == "pairs":
        logged(run_pairs, cfg)
    elif args.stage == "judge":
        logged(run_judge, cfg, args.shard, args.attach, server_overrides(args))
    else:
        logged(run_reader, cfg)


if __name__ == "__main__":
    main()
