"""Method comparison of an open-task run's members (docs/dev/OPEN_TASKS_NOTES.md, "Method comparison of members"): do
its members solve the open tasks by another method than the base model, or than each other, and has a lineage a
method of its own? The open-task counterpart of evotaste/method_eval.py; reads evaluation records only (no
generation).

  python -m evotaste.open_tasks.method_eval pairs configs/open-method-eval/<name>.yaml
  python -m evotaste.open_tasks.method_eval phases configs/open-method-eval/<name>.yaml
  python -m evotaste.open_tasks.method_eval judge configs/open-method-eval/<name>.yaml [--shard i/n] [server overrides]
  python -m evotaste.analysis.open_method_eval configs/open-method-eval/<name>.yaml [--labels FILE ...] [--boot 1000]

The config names the run, its open-task evaluation tags and the labels read from each (a label from one tag only), the
base model's label, and every member's lineage and step. Pairs are of valid attempts at one problem, the side shown
first a seeded coin flip:

  member-base    a member's attempt against the base model's
  member-member  two attempts of one member
  lineage        attempts of two lineages at the same step, for a seeded subset of the pairs of lineages
  base-base      two attempts of the base model (the floor)

Each unit (a member, a pair of lineages, the base model) gets at most `caps[kind]` problems, spread over the families'
roles (training, selection) as evenly as availability allows, drawn seeded. The judge is the open-task census's (its
config's judge section: the plain model, prompt, definitions, constrained reply, one retry), its stage chunked,
resumable and shardable, and it writes the reader sample when complete. The phases stage reads every valid attempt
with the phase instrument (evotaste/open_tasks/phases.py), one record file per label. Records are read only from
runs/<run>/eval/open-tasks/<tag>/ of complete evaluations; output under the config's `out`, chained by manifests to
the evaluations' summaries.
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import itertools
import logging
import random
import sys
from pathlib import Path

import yaml

from evotaste import method
from evotaste.census import run_chunks
from evotaste.method_eval import balanced
from evotaste.records import read_json, read_jsonl_gz, write_jsonl_gz
from evotaste.tasks import stable_seed

log = logging.getLogger("evotaste.open_tasks.method_eval")
KINDS = ("member-base", "member-member", "lineage", "base-base")
KEYS = {"run", "tags", "base", "members", "seed", "caps", "lineage_pairs", "census", "workers", "out"}
SUITE = "open-tasks"
STATED = sys.stdlib_module_names | {"numpy", "scipy"}  # the statement's libraries (the harness allows only these)


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != KEYS:
        raise ValueError(f"{path}: missing keys {sorted(KEYS - set(cfg))}, unknown keys {sorted(set(cfg) - KEYS)}")
    read = [label for labels in cfg["tags"].values() for label in labels]
    if len(read) != len(set(read)):
        raise ValueError(f"{path}: a label is read from more than one tag")
    if cfg["base"] in cfg["members"] or set(read) != {cfg["base"], *cfg["members"]}:
        raise ValueError(f"{path}: the tags must provide exactly the base label and the members")
    if any(set(m) != {"lineage", "step"} for m in cfg["members"].values()):
        raise ValueError(f"{path}: every member needs a lineage and a step")
    if len({(m["lineage"], m["step"]) for m in cfg["members"].values()}) != len(cfg["members"]):
        raise ValueError(f"{path}: two members with the same lineage and step")
    if set(cfg["caps"]) != set(KINDS):
        raise ValueError(f"{path}: caps must name exactly the kinds {KINDS}")
    if any("/" in t or t in (".", "..") for t in cfg["tags"]):
        raise ValueError(f"{path}: a tag is a directory name")
    return cfg


def read_evaluations(run_dir: str | Path, tags: dict[str, list[str]]) -> dict[str, list[dict]]:
    """label -> its records, from complete open-task evaluations only (each label from the tag that names it)."""
    groups = {}
    for tag, labels in tags.items():
        out = Path(run_dir) / "eval" / SUITE / tag
        if not (out / "params.json").exists() or read_json(out / "params.json")["suite"] != SUITE:
            raise SystemExit(f"{out}: not an open-task evaluation")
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


def valid(groups: dict[str, list[dict]]) -> tuple[dict, dict, dict]:
    """(label -> uid -> sorted samples of valid attempts, uid -> role, uid -> family)."""
    out, role, fam = {}, {}, {}
    for label, rs in groups.items():
        out[label] = collections.defaultdict(list)
        for r in rs:
            role[r["uid"]], fam[r["uid"]] = r["domain"], r["family"]
            if r["correct_any"]:
                out[label][r["uid"]].append(r["sample"])
        for v in out[label].values():
            v.sort()
    return out, role, fam


def lineage_pairs(members: dict, k: int, seed: int) -> list[tuple[str, str]]:
    """Per step, a seeded subset of `k` of the pairs of its members (all of them if there are fewer)."""
    out = []
    for step in sorted({m["step"] for m in members.values()}):
        labels = sorted(lbl for lbl, m in members.items() if m["step"] == step)
        pairs = list(itertools.combinations(labels, 2))
        out += sorted(random.Random(stable_seed("open-method-eval", seed, "lineages", step)).sample(pairs,
                                                                                                    min(k, len(pairs))))
    return out


def build_pairs(ok: dict, role: dict, fam: dict, base: str, members: dict, seed: int, caps: dict,
                k: int) -> list[dict]:
    """The pairs of every kind (see the module docstring); ok[label][uid]: sorted samples of valid attempts."""
    pairs = []

    def rng(*key):
        return random.Random(stable_seed("open-method-eval", seed, *key))

    def side(label, sample):
        return {"model": label, "stage": "eval", "sample": sample}

    def add(kind, unit, uid, x, y, **extra):
        pid = f"{kind}:{unit}:{uid}"
        if rng("order", pid).random() < 0.5:
            x, y = y, x
        pairs.append({"id": pid, "kind": kind, "unit": unit, "uid": uid, "domain": fam[uid], "role": role[uid],
                      "a": x, "b": y, **extra})

    def two(label, kind):
        for u in balanced([u for u, s in ok[label].items() if len(s) >= 2], role, caps[kind], rng(kind, label)):
            s1, s2 = rng(kind, "samples", label, u).sample(ok[label][u], 2)
            yield u, side(label, s1), side(label, s2)

    for m in sorted(members):
        info = {"step": members[m]["step"], "lineage": members[m]["lineage"]}
        both = [u for u in ok[m] if ok[base].get(u)]
        for u in balanced(both, role, caps["member-base"], rng("member-base", m)):
            add("member-base", m, u, side(m, rng("member-base", "sample", m, u).choice(ok[m][u])),
                side(base, rng("member-base", "base-sample", m, u).choice(ok[base][u])), **info)
        for u, x, y in two(m, "member-member"):
            add("member-member", m, u, x, y, **info)
    for a, b in lineage_pairs(members, k, seed):
        both = [u for u in ok[a] if ok[b].get(u)]
        for u in balanced(both, role, caps["lineage"], rng("lineage", a, b)):
            add("lineage", f"{a}+{b}", u, side(a, rng("lineage", "sample", a, u).choice(ok[a][u])),
                side(b, rng("lineage", "sample", b, u).choice(ok[b][u])), step=members[a]["step"],
                lineage=f"{members[a]['lineage']}+{members[b]['lineage']}")
    for u, x, y in two(base, "base-base"):
        add("base-base", base, u, x, y)
    return pairs


def foreign_imports(program: str | None) -> list[str]:
    """The top-level modules outside the statement's libraries that a program imports: import statements anywhere in
    it, and __import__ or import_module calls with a literal name."""
    try:
        tree = ast.parse(program or "")
    except (SyntaxError, ValueError):
        return []
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            names.add(n.module)
        elif isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) \
                and isinstance(n.args[0].value, str) and (getattr(n.func, "id", None) == "__import__"
                                                          or getattr(n.func, "attr", None) == "import_module"):
            names.add(n.args[0].value)
    return sorted({x.partition(".")[0] for x in names} - STATED)


# ---------------------------------------------------------------------------------------------------------------
# Manifests and stages


def _tag_of(cfg: dict, label: str) -> str:
    return next(tag for tag, labels in cfg["tags"].items() if label in labels)


def _summary_sha(cfg: dict, tags) -> dict[str, str]:
    return {f"eval/{tag}": hashlib.sha256((Path(cfg["run"]) / "eval" / SUITE / tag / "summary.json").read_bytes())
            .hexdigest() for tag in tags}


def _problems(cfg: dict) -> tuple[dict, dict, str]:
    """(uid -> problem, the run's limits, the problems' SHA-256): the run's pinned problem set."""
    from evotaste import config
    from evotaste.open_tasks import engine

    ot = config.load(Path(cfg["run"]) / "config.yaml").open_tasks
    problems = {p["id"]: p for p in engine.probe_problems(str(ot.problems), ot.sha256)}
    return problems, engine.limits(engine.problems_manifest(ot.problems)), ot.sha256


def manifest(cfg: dict, stage: str, label: str | None = None) -> dict:
    from evotaste.open_tasks import census, phases

    if stage == "pairs":
        own = {k: cfg[k] for k in ("run", "tags", "base", "members", "seed", "caps", "lineage_pairs")}
        up = _summary_sha(cfg, cfg["tags"])
    elif stage == "judge":
        ccfg = census.load_config(cfg["census"])
        own = {"model": census._model_id(ccfg, ccfg["judge"]["model"]), "judge": ccfg["judge"]}
        up = {"pairs": manifest(cfg, "pairs")["sha256"]}
    elif stage == "phases":
        own = {"code": census.codes()["phases"], "time_factor": phases.TIME_FACTOR, "degenerate": phases.DEGENERATE,
               "problems": _problems(cfg)[2]}
        up = _summary_sha(cfg, [_tag_of(cfg, label)])
    else:
        raise ValueError(stage)
    body = {"stage": stage, "model": label, "config": own, "upstream": up}
    return body | {"sha256": method._sha(body)}


def run_pairs(cfg: dict) -> None:
    out = Path(cfg["out"])
    expected = manifest(cfg, "pairs")
    if (out / "pairs.jsonl.gz").exists():
        method.stored_manifest(out, "pairs", expected=expected)
        log.info("%s exists; the pairs are never redrawn", out / "pairs.jsonl.gz")
        return
    ok, role, fam = valid(read_evaluations(cfg["run"], cfg["tags"]))
    pairs = build_pairs(ok, role, fam, cfg["base"], cfg["members"], cfg["seed"], cfg["caps"], cfg["lineage_pairs"])
    method.open_stage(out, expected, len(pairs), 1)
    write_jsonl_gz(out / "pairs.jsonl.gz", pairs)
    log.info("wrote %d pairs: %s", len(pairs), dict(collections.Counter(p["kind"] for p in pairs)))


def run_phases(cfg: dict) -> None:
    """Every valid attempt of every label read and measured by the phase instrument, a record file per label."""
    from evotaste.open_tasks import family
    from evotaste.open_tasks.phases import Instrument

    out = Path(cfg["out"])
    groups = read_evaluations(cfg["run"], cfg["tags"])
    problems, lim, _ = _problems(cfg)
    instrument = None
    try:
        for label in [cfg["base"], *sorted(cfg["members"])]:
            expected = manifest(cfg, "phases", label)
            path = method.chunk_path(method.stage_dir(out, "phases", label), 0)
            if path.exists():
                method.stored_manifest(out, "phases", label, expected)
                continue
            rs = sorted((r for r in groups[label] if r["correct_any"]), key=lambda r: (r["uid"], r["sample"]))
            jobs = [(family(r["family"]), problems[r["uid"]], r["extracted"],
                     [x["value"] for x in r["assessment"]["instances"]]) for r in rs]
            method.open_stage(out, expected, len(jobs), 1)
            instrument = instrument or Instrument(cfg["workers"], lim["time_limit_s"], lim["memory_mb"])
            write_jsonl_gz(path, [{k: r[k] for k in ("uid", "family", "domain", "sample", "reward")} | reading
                                  for r, reading in zip(rs, instrument.measure(jobs))])
            log.info("%s: %d valid attempts read and measured", label, len(jobs))
    finally:
        if instrument is not None:
            instrument.close()


def _texts(cfg: dict) -> tuple[dict, dict]:
    """(programs by (label, stage, uid, sample), question by uid)."""
    groups = read_evaluations(cfg["run"], cfg["tags"])
    programs = {(label, "eval", r["uid"], r["sample"]): r["extracted"] for label, rs in groups.items() for r in rs}
    return programs, {r["uid"]: r["question"] for rs in groups.values() for r in rs}


def judge_prompts(cfg: dict, pairs: list[dict], tok) -> tuple[list, list]:
    """The census judge's prompt for each pair, and whether each program was cut."""
    from evotaste.open_tasks import census

    j = census.load_config(cfg["census"])["judge"]
    programs, questions = _texts(cfg)
    prompts, truncated = [], []
    for p in pairs:
        a, cut_a = method.truncate(tok, programs[method._text_key(p["a"], p["uid"])], j["solution_tokens"])
        b, cut_b = method.truncate(tok, programs[method._text_key(p["b"], p["uid"])], j["solution_tokens"])
        prompts.append(method.judge_ids(tok, j | {"thinking": False}, census.judge_text(j, questions[p["uid"]], a, b)))
        truncated.append((cut_a, cut_b))
    return prompts, truncated


def run_judge(cfg: dict, shard: str, attach: str | None, overrides: dict) -> None:
    from transformers import AutoTokenizer

    from evotaste.open_tasks import census
    from evotaste.sampler import Request

    out = Path(cfg["out"])
    ccfg = census.load_config(cfg["census"])
    j, m = ccfg["judge"], census.model_entry(ccfg, ccfg["judge"]["model"])
    method.stored_manifest(out, "pairs", expected=manifest(cfg, "pairs"))
    pairs = read_jsonl_gz(out / "pairs.jsonl.gz")
    prompts, truncated = judge_prompts(cfg, pairs, AutoTokenizer.from_pretrained(m["model"]))
    method.check_lengths(prompts, 2 * j["max_tokens"], m["server"]["max_model_len"], "judge (with its retry)")
    chunked = method._chunked(len(pairs), j["chunk_pairs"])
    d = out / "judge"
    expected = manifest(cfg, "judge")
    method.open_stage(out, expected, len(pairs), len(chunked))
    todo = method._todo(d, len(chunked), shard)
    log.info("%s judge shard %s: %d pairs in %d chunks, %d to do here", out, shard, len(pairs), len(chunked), len(todo))
    if todo:
        served = m | {"server": m["server"] | {"args": [*m["server"]["args"], *j["args"]]}}
        with method.serving(served, "open-method-eval-judge", out, attach, overrides) as sampler:
            def request(i: int, attempt: int) -> Request:
                return Request(m["model"], prompts[i], 1, j["max_tokens"] * attempt,
                               stable_seed("open-method-eval", "judge", pairs[i]["id"], attempt), temperature=0.0,
                               json_schema=census.SCHEMA)

            def generate(c: int):
                first = sampler.generate([request(i, 1) for i in chunked[c]])
                replies = {i: list(g) for i, g in zip(chunked[c], first)}
                retry = [i for i in chunked[c] if census.parse_verdict(replies[i][0].text) is None]
                if retry:
                    for i, g in zip(retry, sampler.generate([request(i, 2) for i in retry])):
                        replies[i] += g
                return [replies[i] for i in chunked[c]]

            def score(c: int, results) -> list[dict]:
                return [census.verdict_record(pairs[i], j["model"], len(prompts[i]), truncated[i], replies)
                        for i, replies in zip(chunked[c], results)]

            run_chunks(lambda c: method.chunk_path(d, c), todo, generate, score, d / "timing.jsonl",
                       {"stage": "open-method-eval judge", "shard": shard})
    if not (out / "reader-sample.jsonl").exists() and not method._todo(d, len(chunked), "0/1"):
        programs, questions = _texts(cfg)
        census.write_reader_sample(out, j, cfg["seed"], method.read_stage(out, "judge", expected=expected), questions,
                                   programs)


def main(argv=None) -> None:
    from evotaste.worker import logged, server_options, server_overrides, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("pairs", "phases", "judge"))
    ap.add_argument("config", type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: this process judges the chunks whose index is i mod n")
    ap.add_argument("--attach", help="URL of a running vLLM server of the judge model (development)")
    server_options(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(f"open-method-eval-{Path(cfg['out']).name}", f"{args.stage}-{args.shard.replace('/', 'of')}")
    if args.stage == "pairs":
        logged(run_pairs, cfg)
    elif args.stage == "phases":
        logged(run_phases, cfg)
    else:
        logged(run_judge, cfg, args.shard, args.attach, server_overrides(args))


if __name__ == "__main__":
    main()
