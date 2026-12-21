"""Method comparison of a run's members: do they solve the fixed problems by another method than the base model, or
than each other, and has a lineage a method of its own? It reads complete evaluations only and generates nothing but
the judge's verdicts.

  python -m evotaste.method.comparison pairs configs/comparison/<name>.yaml
  python -m evotaste.method.comparison phases configs/comparison/<name>.yaml
  python -m evotaste.method.comparison judge configs/comparison/<name>.yaml [--shard i/n] [server overrides]
  python -m evotaste.method.report configs/comparison/<name>.yaml [--labels FILE ...] [--boot 1000]

The config names the run, its evaluation tags and the labels read from each (a label from one tag only), which label
is the base model's (every other is `<member>@<step>`), the caps and the judge's file. The base model is the
adapter-free member: a config whose only label is the base model's gives its own variation of method, the floor.

An attempt here is the program an episode returns (episode.returned), one per episode of the evaluation. Pairs are of
valid attempts at one problem, the side shown first a seeded coin flip:

  member-base    a member's attempt against the base model's
  member-member  two attempts of one member
  lineage        attempts of two members at the same step, for a seeded subset of the pairs of members
  base-base      two attempts of the base model (the floor)

Each unit (a member, a pair of members, the base model) gets at most `caps[kind]` problems, spread over the families'
roles as evenly as availability allows, drawn seeded. The phases stage reads every valid attempt with the phase
instrument (phases.py). The judge stage (judge.py) is chunked and shardable and writes the reader sample when it is
complete. Every stage is a directory under the config's `out`, a path under the results root (paths.results), whose
manifest holds its settings and the content hashes of what it read (evotaste.stages), so nothing made from other
evaluations, pairs or judge settings is ever continued or read.
"""

from __future__ import annotations

import argparse
import ast
import collections
import itertools
import json
import logging
import random
import sys
from pathlib import Path

import yaml

from evotaste import episode, evaluate, paths, stages
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.method import judge, phases
from evotaste.open_tasks import family, problems
from evotaste.open_tasks.harness import UNPARSEABLE
from evotaste.records import atomic_write, write_jsonl_gz
from evotaste.sampler import serving
from evotaste.seeds import stable_seed

log = logging.getLogger("evotaste.method.comparison")
KINDS = ("member-base", "member-member", "lineage", "base-base")
KEYS = {"run", "tags", "base", "seed", "caps", "lineage_pairs", "judge", "out"}
STATED = sys.stdlib_module_names | {"numpy", "scipy"}  # the statement's libraries (the harness allows only these)


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != KEYS:
        raise ValueError(f"{path}: missing keys {sorted(KEYS - set(cfg))}, unknown keys {sorted(set(cfg) - KEYS)}")
    read = [label for labels in cfg["tags"].values() for label in labels]
    if len(read) != len(set(read)):
        raise ValueError(f"{path}: a label is read from more than one tag")
    if cfg["base"] not in read:
        raise ValueError(f"{path}: no tag provides the base label {cfg['base']!r}")
    members(cfg)
    if set(cfg["caps"]) != set(KINDS):
        raise ValueError(f"{path}: caps must name exactly the kinds {KINDS}")
    if any("/" in t or t in (".", "..") for t in cfg["tags"]):
        raise ValueError(f"{path}: a tag is a directory name")
    if evaluate.BLIND_TAG in cfg["tags"]:
        raise ValueError(f"{path}: the blind evaluation is read by evotaste.harvest alone")
    return cfg


def members(cfg: dict) -> dict[str, dict]:
    """label -> {"member", "step"} of every label but the base model's: a member's label is `<member>@<step>`."""
    out = {}
    for label in (x for labels in cfg["tags"].values() for x in labels if x != cfg["base"]):
        member, _, step = label.partition("@")
        if not member or not step.isdigit():
            raise ValueError(f"label {label!r}: a member's label is <member>@<step>")
        out[label] = {"member": member, "step": int(step)}
    return out


def read_evaluations(cfg: dict) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """(label -> its returned programs' records, one per episode, tag -> SHA-256 of its summary), from complete
    evaluations of the run, each label from the tag that names it."""
    groups, shas = {}, {}
    for tag, labels in cfg["tags"].items():
        summary, records = evaluate.read(paths.run(cfg["run"]), tag)
        missing = set(labels) - set(summary["adapters"])
        if missing:
            raise SystemExit(f"{evaluate.tag_dir(paths.run(cfg['run']), tag)}: no records of {sorted(missing)}")
        groups |= {label: episode.returned([r for r in records if r["adapter"] == label]) for label in labels}
        shas[tag] = stages.sha256_file(evaluate.tag_dir(paths.run(cfg["run"]), tag) / "summary.json")
    return groups, shas


def valid(groups: dict[str, list[dict]]) -> tuple[dict, dict, dict]:
    """(label -> problem -> sorted episodes whose returned program is valid, problem -> role, problem -> family)."""
    out, role, fam = {}, {}, {}
    for label, rs in groups.items():
        out[label] = collections.defaultdict(list)
        for r in rs:
            role[r["problem"]], fam[r["problem"]] = r["role"], r["family"]
            if r["valid"]:
                out[label][r["problem"]].append(r["episode"])
        for v in out[label].values():
            v.sort()
    return out, role, fam


def balanced(ids: list[str], role: dict[str, str], cap: int, rng: random.Random) -> list[str]:
    """At most `cap` of the problems, spread over their roles as evenly as availability allows, seeded."""
    by = collections.defaultdict(list)
    for u in sorted(ids):
        by[role[u]].append(u)
    take, left = {}, min(cap, len(ids))
    for i, d in enumerate(sorted(by, key=lambda d: (len(by[d]), d))):  # smallest pools first
        take[d] = min(len(by[d]), left // (len(by) - i))
        left -= take[d]
    return sorted(u for d in sorted(by) for u in rng.sample(by[d], take[d]))


def lineage_pairs(members: dict, k: int, seed: int) -> list[tuple[str, str]]:
    """Per step, a seeded subset of `k` of the pairs of its members (all of them if there are fewer)."""
    out = []
    for step in sorted({m["step"] for m in members.values()}):
        labels = sorted(lbl for lbl, m in members.items() if m["step"] == step)
        pairs = list(itertools.combinations(labels, 2))
        rng = random.Random(stable_seed("comparison", seed, "lineages", step))
        out += sorted(rng.sample(pairs, min(k, len(pairs))))
    return out


def build_pairs(ok: dict, role: dict, fam: dict, base: str, members: dict, seed: int, caps: dict,
                k: int) -> list[dict]:
    """The pairs of every kind (see the module docstring); ok[label][problem]: sorted episodes whose returned program
    is valid."""
    pairs = []

    def rng(*key):
        return random.Random(stable_seed("comparison", seed, *key))

    def side(label, e):
        return {"label": label, "episode": e}

    def add(kind, unit, u, x, y, **extra):
        pid = f"{kind}:{unit}:{u}"
        if rng("order", pid).random() < 0.5:
            x, y = y, x
        pairs.append({"id": pid, "kind": kind, "unit": unit, "problem": u, "family": fam[u], "role": role[u],
                      "a": x, "b": y, **extra})

    def two(label, kind):
        for u in balanced([u for u, s in ok[label].items() if len(s) >= 2], role, caps[kind], rng(kind, label)):
            s1, s2 = rng(kind, "samples", label, u).sample(ok[label][u], 2)
            yield u, side(label, s1), side(label, s2)

    for m in sorted(members):
        both = [u for u in ok[m] if ok[base].get(u)]
        for u in balanced(both, role, caps["member-base"], rng("member-base", m)):
            add("member-base", m, u, side(m, rng("member-base", "sample", m, u).choice(ok[m][u])),
                side(base, rng("member-base", "base-sample", m, u).choice(ok[base][u])), step=members[m]["step"])
        for u, x, y in two(m, "member-member"):
            add("member-member", m, u, x, y, step=members[m]["step"])
    for a, b in lineage_pairs(members, k, seed):
        both = [u for u in ok[a] if ok[b].get(u)]
        for u in balanced(both, role, caps["lineage"], rng("lineage", a, b)):
            add("lineage", f"{a}+{b}", u, side(a, rng("lineage", "sample", a, u).choice(ok[a][u])),
                side(b, rng("lineage", "sample", b, u).choice(ok[b][u])), step=members[a]["step"])
    for u, x, y in two(base, "base-base"):
        add("base-base", base, u, x, y)
    return pairs


def foreign_imports(program: str | None) -> list[str]:
    """The top-level modules outside the statement's libraries that a program imports: import statements anywhere in
    it, and __import__ or import_module calls with a literal name."""
    try:
        tree = ast.parse(program or "")
    except UNPARSEABLE:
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
# Stages


def settings(cfg: dict, stage: str, shas: dict, label: str | None = None) -> dict:
    """What a stage's records depend on (its manifest's settings); `shas`: tag -> SHA-256 of its summary."""
    out = (paths.results() / cfg["out"])
    if stage == "pairs":
        return {k: cfg[k] for k in ("run", "tags", "base", "seed", "caps", "lineage_pairs")} | {"evaluations": shas}
    if stage == "phases":
        tag = next(t for t, labels in cfg["tags"].items() if label in labels)
        return {"label": label, "reading": phases.READING, "evaluation": shas[tag]}
    if stage == "judge":
        stages.check(out / "pairs", settings(cfg, "pairs", shas))
        return judge.identity(judge.load_config(cfg["judge"])) | {
            "pairs": stages.sha256_file(stages.chunk_path(out / "pairs", 0))}
    raise ValueError(stage)


def run_pairs(cfg: dict) -> None:
    out = (paths.results() / cfg["out"]) / "pairs"
    groups, shas = read_evaluations(cfg)
    expected = settings(cfg, "pairs", shas)
    if stages.chunk_path(out, 0).exists():
        stages.check(out, expected)
        log.info("%s exists; the pairs are never redrawn", out)
        return
    ok, role, fam = valid(groups)
    pairs = build_pairs(ok, role, fam, cfg["base"], members(cfg), cfg["seed"], cfg["caps"], cfg["lineage_pairs"])
    stages.open_stage(out, expected, len(pairs), max(len(pairs), 1))
    write_jsonl_gz(stages.chunk_path(out, 0), pairs)
    log.info("wrote %d pairs: %s", len(pairs), dict(collections.Counter(p["kind"] for p in pairs)))


def measure_label(out: Path, expected: dict, records: list[dict], by_id: dict) -> list[dict]:
    """The stage `out`: every valid attempt among one label's evaluation records read and measured by the phase
    instrument on its problem (`by_id`). Made once; a stage of other settings is refused."""
    if stages.chunk_path(out, 0).exists():
        return stages.read_stage(out, expected)
    rs = sorted((r for r in records if r["valid"]), key=lambda r: (r["problem"], r["episode"]))
    readings = phases.measure([(family(r["family"]), by_id[r["problem"]], r["program"],
                                [x["value"] for x in r["instances"]]) for r in rs])
    stages.open_stage(out, expected, len(rs), max(len(rs), 1))
    write_jsonl_gz(stages.chunk_path(out, 0), [
        {k: r[k] for k in ("problem", "family", "role", "episode", "reward")} | reading
        for r, reading in zip(rs, readings)])
    log.info("%s: %d valid attempts read and measured", out, len(rs))
    return stages.read_stage(out, expected)


def run_phases(cfg: dict) -> None:
    """Every valid attempt of every label read and measured by the phase instrument, a stage per label."""
    groups, shas = read_evaluations(cfg)
    by_id = {p["id"]: p for p in problems.fixed(paths.run(cfg["run"]))}
    for label in groups:
        measure_label((paths.results() / cfg["out"]) / "phases" / label, settings(cfg, "phases", shas, label), groups[label], by_id)


def run_judge(cfg: dict, shard: str, overrides: dict) -> None:
    from transformers import AutoTokenizer

    out = (paths.results() / cfg["out"])
    groups, shas = read_evaluations(cfg)
    j = judge.load_config(cfg["judge"])
    expected = settings(cfg, "judge", shas)
    pairs = stages.read_stage(out / "pairs", settings(cfg, "pairs", shas))
    programs = {(label, r["problem"], r["episode"]): r["program"] for label, rs in groups.items() for r in rs}
    questions = {p["id"]: p["question"] for p in problems.fixed(paths.run(cfg["run"]))}
    model = j["model"]
    tok = AutoTokenizer.from_pretrained(paths.model(model), local_files_only=True)
    built = [judge.prompt(tok, j, questions[p["problem"]], *(programs[(p[s]["label"], p["problem"], p[s]["episode"])]
                                                             for s in ("a", "b"))) for p in pairs]
    judge.check_lengths([ids for ids, _ in built], j)
    stages.open_stage(out / "judge", expected, len(pairs), j["chunk_pairs"])
    todo = stages.todo(out / "judge", shard)
    log.info("%s judge shard %s: %d pairs, %d chunks to do here, revision %s", out, shard, len(pairs), len(todo),
             revision(cfg["run"]))
    if todo:
        with serving(judge.server(j, paths.logs() / cfg["run"], overrides), "judge") as sampler:
            def generate(c: int):
                idx = stages.jobs_of(out / "judge", c)
                return judge.ask(sampler, j, model, [pairs[i] for i in idx], [built[i][0] for i in idx])

            def score(c: int, results) -> list[dict]:
                return [judge.verdict_record(pairs[i], j, len(built[i][0]), built[i][1], replies)
                        for i, replies in zip(stages.jobs_of(out / "judge", c), results)]

            stages.run_chunks(out / "judge", todo, generate, score)
    if not stages.todo(out / "judge") and not (out / "reader-sample.jsonl").exists():
        write_reader_sample(out, j, cfg["seed"], stages.read_stage(out / "judge", expected), questions, programs)


def write_reader_sample(out: Path, j: dict, seed: int, records: list[dict], questions: dict, programs: dict) -> None:
    """The pairs for independent readers (reader-sample.jsonl), the key to the judge's verdicts (reader-key.jsonl)
    and what the readers are told (reader-instructions.txt)."""
    sample, key = [], []
    for n, r in enumerate(judge.reader_sample(records, j["reader_sample"], seed), 1):
        rid = f"r{n:03d}"
        sample.append({"reader_id": rid, "family": r["family"], "problem": questions[r["problem"]],
                       **{f"program_{s}": programs[(r[s]["label"], r["problem"], r[s]["episode"])] for s in ("a", "b")}})
        key.append({"reader_id": rid, "pair": r["id"], "kind": r["kind"], "label_a": r["a"]["label"],
                    "label_b": r["b"]["label"], "relation": r["relation"]})
    atomic_write(out / "reader-key.jsonl", "".join(json.dumps(k) + "\n" for k in key).encode())
    atomic_write(out / "reader-instructions.txt", judge.reader_instructions(j).encode())
    atomic_write(out / "reader-sample.jsonl", "".join(json.dumps(s) + "\n" for s in sample).encode())
    log.info("wrote the reader sample: %d pairs", len(sample))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("pairs", "phases", "judge"))
    ap.add_argument("config", type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: this process judges the chunks whose index is i mod n")
    server_options(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    # logs go where the run's other commands write theirs
    setup_logging(cfg["run"], f"comparison-{args.stage}-{args.shard.replace('/', 'of')}")
    if args.stage == "pairs":
        logged(run_pairs, cfg)
    elif args.stage == "phases":
        logged(run_phases, cfg)
    else:
        logged(run_judge, cfg, args.shard, server_overrides(args))


if __name__ == "__main__":
    main()
