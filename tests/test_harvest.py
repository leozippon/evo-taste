"""The harvest: the ranking and its manifest, the blind evaluation's guard (every refusal), the one opening of the
blind families with its ledger line, and the comparisons of the report; a run of baselines only, which ranks
nothing, and its report against another run on the same blind problems."""

import contextlib
import itertools
import json
import subprocess

import numpy as np
import pytest
import yaml

from evotaste import episode, evaluate, harvest, open_tasks
from evotaste.open_tasks import problems
from evotaste.records import read_jsonl_gz
from tests import engine_fakes
from tests.conftest import make_policy

MEMBERS = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2, "overrides": {"lr": 5e-4}}, {"id": "c", "seed": 3},
           {"id": "w", "seed": 4, "role": "baseline"}]
LEDGER = ("# Blind ledger\n\n## Blind families of the long-horizon runs\n\n"
          f"{harvest.LEDGER_COLUMNS}\n|---|---|---|---|---|---|---|---|\n")


def git(*args):
    return subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *args], check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch, base_model):
    """A repository with a ledger and a finished run of three members and a baseline, evaluated at its last step
    (tag final, with the base model) and at its first probe step (tag early); the tokenizer, the scorer and the
    server are stand-ins. Yields (run directory, the samplers served so far)."""
    monkeypatch.chdir(tmp_path)
    git("init", "-q")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "blind-ledger.md").write_text(LEDGER)
    git("add", "docs/blind-ledger.md")
    git("commit", "-qm", "ledger")
    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)
    monkeypatch.setattr(open_tasks, "_UNSEALED", None)  # whatever a test unseals is sealed again after it
    for module in (evaluate, harvest):
        monkeypatch.setattr(module, "Run", engine_fakes.FakeRun)
        monkeypatch.setattr(module, "revision", lambda name: "rev")
    monkeypatch.setattr(evaluate, "run_server", lambda run, overrides, label: None)
    samplers = []

    @contextlib.contextmanager
    def serving(server):
        samplers.append(engine_fakes.KilledSampler(make_policy(base_model)))
        yield samplers[-1]
    monkeypatch.setattr(evaluate, "serving", serving)
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    engine_fakes.advance(run_dir, base_model, ["a", "b", "c", "w"])
    evaluate.run_evaluation(run_dir, ["base", "population@4"], 2, "0/1", "final", 4, {})
    evaluate.run_evaluation(run_dir, ["population@2"], 2, "0/1", "early", 4, {})
    return run_dir, samplers


def commit_manifest(name="r"):
    git("add", f"docs/harvest/{name}.yaml")
    git("commit", "-qm", "harvest")


def baselines_only(tmp_path, base_model, name, **sections):
    """A finished run of two baselines in the repository of `repo`, evaluated with the base model at its last step
    (tag final)."""
    run_dir = engine_fakes.stub_run_dir(tmp_path, name, [
        {"id": "v1", "seed": 5, "role": "baseline"},
        {"id": "v2", "seed": 6, "role": "baseline", "overrides": {"lr": 5e-4}}], **sections)
    engine_fakes.advance(run_dir, base_model, ["v1", "v2"])
    evaluate.run_evaluation(run_dir, ["base", "population@4"], 2, "0/1", "final", 4, {})
    return run_dir


def test_rank_writes_the_manifest_the_same_every_time(repo):
    run_dir, _ = repo
    harvest.rank(run_dir, "final", "early", None)
    path = harvest.manifest_path("r")
    text = path.read_text()
    harvest.rank(run_dir, "final", "early", None)
    assert path.read_text() == text and "time" not in text  # the same inputs, the same file
    m = yaml.safe_load(text)
    summary, _ = evaluate.read(run_dir, "final")
    assert (m["run"], m["revision"], m["scoring"]) == ("r", "rev", harvest.SCORING)
    assert m["problems_sha256"] == summary["problems_sha256"] and m["harvest"]["episodes"] == 2
    assert m["base"]["selection"] == pytest.approx(summary["adapters"]["base"]["score_by_role"]["selection"], abs=1e-6)
    for part, tag, step in (("harvest", "final", 4), ("early", "early", 2)):
        h, s = m[part], evaluate.read(run_dir, tag)[0]["adapters"]
        assert (h["tag"], h["step"]) == (tag, step)
        ranked, baselines = h["members"][:3], h["members"][3:]
        assert [e["rank"] for e in ranked] == [1, 2, 3] and sorted(e["member"] for e in ranked) == ["a", "b", "c"]
        # the rule on the evaluation's own figures: each selection family's places, their mean, ties by mean score
        families = ["knapsack", "max-cut"]
        scores = {e["member"]: {f: s[f"{e['member']}@{step}"]["score_by_family"][f] for f in families} for e in ranked}
        assert h["families"] == families and [(e["member"], e["place"]) for e in ranked] == [
            (m, round(place, 6)) for m, place, _ in harvest.order(scores, families)]
        assert h["places"] == {e["member"]: [harvest.places({m: x[f] for m, x in scores.items()})[e["member"]]
                                             for f in families] for e in ranked}
        assert h["left_out"] == {"knapsack": harvest.order(scores, ["max-cut"])[0][0],
                                 "max-cut": harvest.order(scores, ["knapsack"])[0][0]}
        assert h["harvested"] == ranked[0]["member"] and h["top3"] == [e["member"] for e in ranked]
        assert [(e["member"], e["role"], e["rank"], e["episodes"]) for e in baselines] == [("w", "baseline", None, 2)]
        for e in h["members"]:  # what the blind evaluation will hold every adapter to
            evaluated = s[f"{e['member']}@{step}"]
            assert e["adapter_sha256"] == evaluated["adapter_sha256"] and e["step"] == step and e["status"] == "done"
            assert e["selection"] == pytest.approx(evaluated["score_by_role"]["selection"], abs=1e-6)
            assert e["training"] == pytest.approx(evaluated["score_by_role"]["training"], abs=1e-6)
            assert e["lr"] == (5e-4 if e["member"] == "b" else 1e-3)
    # readable: one line per member
    assert sum(line.lstrip().startswith("- {member:") for line in text.splitlines()) == 8


def test_the_harvest_rule_ranks_by_mean_place_over_the_selection_families():
    # a is far ahead on one family and last on the two others: one first place and no more
    scores = {"a": {"f": 0.9, "g": 0.3, "h": 0.3}, "b": {"f": 0.4, "g": 0.5, "h": 0.5},
              "c": {"f": 0.4, "g": 0.4, "h": 0.4}}
    assert harvest.places({m: s["f"] for m, s in scores.items()}) == {"a": 1, "b": 2.5, "c": 2.5}  # a tie shares
    assert [(m, round(place, 4)) for m, place, _ in harvest.order(scores, ["f", "g", "h"])] == [
        ("b", 1.5), ("c", 2.1667), ("a", 2.3333)]
    assert harvest.order(scores, ["f"])[0][0] == "a"  # with f alone
    # equal mean places go by the mean of the family scores, then by id
    tied = {"d": {"f": 0.6, "g": 0.4}, "e": {"f": 0.5, "g": 0.7}, "x": {"f": 0.5, "g": 0.7}}
    assert [m for m, _, _ in harvest.order(tied, ["f", "g"])] == ["e", "x", "d"]


def test_the_best_of_four_ranks_each_subset_among_its_own_members():
    scores = {"a": {"f": 0.7, "g": 0.7, "h": 0.3}, "b": {"f": 0.6, "g": 0.9, "h": 0.6},
              "c": {"f": 0.2, "g": 0.8, "h": 0.9}, "d": {"f": 0.2, "g": 0.3, "h": 0.9},
              "e": {"f": 0.7, "g": 0.6, "h": 0.8}}
    population = [m for m, _, _ in harvest.order(scores, ["f", "g", "h"])]
    assert population == ["b", "c", "e", "a", "d"]
    # of the five subsets of four, b heads four in the population's order; among a, b, d and e alone, e comes first
    assert [m for m, _, _ in harvest.order({m: scores[m] for m in "abde"}, ["f", "g", "h"])][0] == "e"
    assert harvest.best_of_four(scores, population) == [0.6, 0.2, 0.2, 0, 0]


def test_rank_refuses_an_unfinished_population_a_missing_label_and_a_changed_adapter(repo, tmp_path, base_model):
    run_dir, _ = repo
    with pytest.raises(SystemExit, match="lacks the base model"):
        harvest.rank(run_dir, "early", "early", None)
    state = run_dir / "members" / "c" / "state.json"
    done = state.read_text()
    state.write_text(done.replace('"status": "done"', '"status": "active"'))
    with pytest.raises(SystemExit, match="c have neither completed their course nor failed"):
        harvest.rank(run_dir, "final", "early", None)
    harvest.rank(run_dir, "final", "early", 4)  # before the horizon: at a kept step every member has reached
    with pytest.raises(SystemExit, match="--step 3: .* no kept adapter at that step"):
        harvest.rank(run_dir, "final", "early", 3)
    state.write_text(done)
    with pytest.raises(SystemExit, match="a@2 is not in the evaluation final"):
        harvest.rank(run_dir, "final", "early", 2)
    weights = run_dir / "members" / "a" / "adapters" / "step_000004" / "adapter_model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="a@4: the adapter evaluated under final is not the one"):
        harvest.rank(run_dir, "final", "early", None)


BLIND = open_tasks.draw_pool()[0]  # the one blind family of `blind_family`'s draw


@pytest.fixture
def blind_family(monkeypatch, drawn_roles):
    """One blind family (the draw's only candidate: every other family of the draw failed the gate), with code
    behind it (another family's), and problems only the stub scorer can score, which depend on the run's fixed seed as
    the real ones do."""
    drawn_roles(failed=[n for n in open_tasks.draw_pool() if n != BLIND])
    monkeypatch.setattr(open_tasks, "MODULES", {**open_tasks.MODULES, BLIND: "makespan"})
    built = []

    def build(jobs, receipt=None, **how):
        built.append((receipt, [j[0] for j in jobs]))
        return (engine_fakes.stub_problem(j[0], j[1]) | {"params": {"seed": j[5][0]}} for j in jobs)
    monkeypatch.setattr(problems, "build", build)
    return built


def refused(run_dir, match):
    ledger = (run_dir.parents[1] / "docs" / "blind-ledger.md").read_text()
    with pytest.raises(PermissionError, match=match):
        harvest.blind(run_dir, "0/1", 4, {})
    assert (run_dir.parents[1] / "docs" / "blind-ledger.md").read_text() == ledger  # nothing was opened
    assert not (run_dir / "eval" / "blind").exists() and open_tasks._UNSEALED is None


def test_the_blind_evaluation_refuses_without_a_committed_unmodified_manifest_of_these_adapters(repo, blind_family):
    run_dir, samplers = repo
    served = len(samplers)
    refused(run_dir, "there is no harvest manifest")
    harvest.rank(run_dir, "final", "early", None)
    refused(run_dir, "is not committed at HEAD")
    git("add", "docs/harvest/r.yaml")
    refused(run_dir, "is not committed at HEAD")  # staged is not committed
    git("commit", "-qm", "harvest")
    path = harvest.manifest_path("r")
    committed = path.read_text()
    path.write_text(committed.replace("harvested: ", "harvested:  "))
    refused(run_dir, "differs from the committed version")
    git("add", "docs/harvest/r.yaml")
    refused(run_dir, "differs from the committed version")  # also when the change is staged
    path.write_text(committed)
    git("add", "docs/harvest/r.yaml")
    for old, new in (("run: r\n", "run: other\n"), (f"scoring: {harvest.SCORING}\n", "scoring: 0\n")):
        path.write_text(committed.replace(old, new))  # a committed manifest of another run or scoring version
        git("commit", "-qam", "other")
        refused(run_dir, "not of r at")
    path.write_text(committed)
    git("commit", "-qam", "restored")
    weights = run_dir / "members" / "b" / "adapters" / "step_000004" / "adapter_model.safetensors"
    original = weights.read_bytes()
    weights.write_bytes(original + b"\0")
    refused(run_dir, "the adapter b@4 on disk is not the one the manifest names")
    weights.unlink()
    refused(run_dir, "the manifest's adapter b@4 is not on disk")
    weights.write_bytes(original)
    ledger = run_dir.parents[1] / "docs" / "blind-ledger.md"
    ledger.write_text("# Blind ledger\n")
    refused(run_dir, "has no table with the columns")
    ledger.write_text(LEDGER)
    open_tasks.ROLES_FILE.write_text((open_tasks.CONFIGS / "family-roles.yaml").read_text())  # no draw recorded
    open_tasks.roles.cache_clear()
    refused(run_dir, "no blind family is registered")
    assert len(samplers) == served and blind_family == []  # no server, no problem


def test_the_blind_evaluation_opens_the_blind_families_once_for_exactly_the_manifest_s_adapters(repo, blind_family,
                                                                                               monkeypatch):
    run_dir, samplers = repo
    tmp_results = run_dir.parents[1] / "results" / "r" / "harvest"
    with pytest.raises(PermissionError, match="no complete blind evaluation"):
        harvest.method(run_dir)  # before the blind evaluation there is nothing to read, and no receipt
    harvest.rank(run_dir, "final", "early", None)
    commit_manifest()
    manifest = yaml.safe_load(harvest.manifest_path("r").read_text())
    ledger = run_dir.parents[1] / "docs" / "blind-ledger.md"
    served = len(samplers)
    harvest.blind(run_dir, "0/1", 4, {})
    rows = ledger.read_text()[len(LEDGER):].splitlines()
    early = f"{manifest['early']['harvested']}@2"
    labels = ["base", "a@4", "b@4", "c@4", "w@4", early]
    assert len(rows) == 1 and rows[0].split(" | ")[1:3] == ["r", "rev"]
    named = [f"{e['member']}@4" for e in manifest["harvest"]["members"]] + [early]  # in the manifest's order
    assert rows[0].split(" | ")[4] == ", ".join(["base", *named])
    assert rows[0].split(" | ")[5:] == ["2", "0/1", f"{BLIND} |"]
    # the problems were built at that moment, by that command, into the evaluation's own directory, under its receipt
    (receipt, built), = blind_family
    assert receipt.line == rows[0] + "\n" and len(built) == 8 and all(b.startswith(f"{BLIND}/") for b in built)
    out = run_dir / "eval" / "blind"
    assert [p["id"] for p in read_jsonl_gz(out / "problems.jsonl.gz")] == built
    assert not any(BLIND in p.read_text(errors="ignore") for p in (run_dir / "problems").rglob("*") if p.is_file())
    summary, records = evaluate.read(run_dir, "blind")
    assert sorted(summary["adapters"]) == sorted(labels) and summary["episodes"] == 2
    assert {r["role"] for r in records} == {"blind"} and len(episode.returned(records)) == len(labels) * 8 * 2
    for e in manifest["harvest"]["members"]:
        assert summary["adapters"][f"{e['member']}@4"]["adapter_sha256"] == e["adapter_sha256"]
    assert len(samplers) == served + 1
    # the ledger line was written before anything was generated
    assert samplers[-1].requests and rows[0].split(" | ")[0].lstrip("| ") <= summary["time"]
    harvest.blind(run_dir, "0/1", 4, {})  # every invocation is written down, also one that finds nothing left to do
    assert len(ledger.read_text()[len(LEDGER):].splitlines()) == 2 and len(samplers) == served + 1
    assert len(blind_family) == 1  # and the problems are not built again
    with pytest.raises(SystemExit, match="the blind evaluation's"):
        evaluate.run_evaluation(run_dir, ["base"], 2, "0/1", "blind", 4, {})

    # afterwards the phase instrument may read that evaluation's attempts, under its receipt: the ledger's line
    from evotaste.method import phases

    measured = []

    def measure(jobs):  # a stand-in for the instrument: the stub's programs are not programs
        measured.append((open_tasks._UNSEALED, sorted({problem["id"] for _, problem, _, _ in jobs})))
        open_tasks.candidates(fam.name for fam, _, _, _ in jobs)
        return [{"phase": len(program) % 2 == 0, "effect": "working" if len(program) % 4 == 0 else None,
                 "kinds": [], "elsewhere": [], "instances": []} for _, _, program, _ in jobs]
    monkeypatch.setattr(phases, "measure", measure)
    monkeypatch.setattr(open_tasks, "_UNSEALED", None)  # another process, later
    harvest.method(run_dir)
    assert len(ledger.read_text()[len(LEDGER):].splitlines()) == 2  # nothing is generated: no line is added
    seals = {seal for seal, _ in measured}
    assert seals == {open_tasks.Receipt(rows[0] + "\n")}  # the line of the first opening under this manifest
    assert any(all(i.startswith(f"{BLIND}/") for i in ids) for _, ids in measured)  # blind programs on their own problems
    phase_dirs = sorted(p.parent.relative_to(tmp_results / "phases").as_posix()
                        for p in (tmp_results / "phases").rglob("manifest.json"))
    assert phase_dirs == sorted(f"{tag}/{m}@4" for tag in ("blind", "final") for m in "abcw")

    # the report reads the blind evaluation made under this manifest, and only that
    harvest.report(run_dir, 50)
    report = (run_dir.parents[1] / "results" / "r" / "harvest" / "report.txt").read_text()
    for part in ("== the population: 3 members", "== learning rate 0.001: 2 members",
                 "== learning rate 0.0005: 1 members", "1. harvested minus the base model", "minus w@4",
                 "2. selection and blind scores across members", "4. harvested minus the early harvest",
                 "5. method (H4), rank correlations across members", "== scores by adapter"):
        assert part in report, part
    path = harvest.manifest_path("r")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(SystemExit, match="made under another manifest"):
        harvest.report(run_dir, 50)
    with pytest.raises(PermissionError, match="made under another manifest"):
        harvest.blind_receipt(engine_fakes.FakeRun(run_dir))  # the receipt is this evaluation's under this manifest
    path.write_text(path.read_text()[:-1])
    ledger.write_text(LEDGER)
    with pytest.raises(PermissionError, match="holds no opening of r under the manifest"):
        harvest.blind_receipt(engine_fakes.FakeRun(run_dir))


def test_a_run_of_baselines_only_ranks_nothing_and_is_opened_under_the_same_guard(repo, blind_family, base_model,
                                                                                   tmp_path, monkeypatch):
    run_dir, _ = repo
    with pytest.raises(SystemExit, match="the run has members to rank: name the evaluation of its early harvest"):
        harvest.rank(run_dir, "final", None, None)
    v = baselines_only(tmp_path, base_model, "v")
    with pytest.raises(SystemExit, match=r"no member to rank \(baselines only\), so no early harvest"):
        harvest.rank(v, "final", "early", None)
    assert not harvest.manifest_path("r").exists() and not harvest.manifest_path("v").exists()
    harvest.rank(run_dir, "final", "early", None)
    harvest.rank(v, "final", None, None)
    ranked, m = (yaml.safe_load(harvest.manifest_path(name).read_text()) for name in ("r", "v"))
    assert list(m) == list(ranked) and list(m["harvest"]) == list(ranked["harvest"])  # the same keys
    h, s = m["harvest"], evaluate.read(v, "final")[0]["adapters"]
    assert (h["tag"], h["step"], h["episodes"], h["harvested"], h["top3"], m["early"]) == ("final", 4, 2, None, [], None)
    assert [(e["member"], e["role"], e["rank"], e["lr"]) for e in h["members"]] == [
        ("v1", "baseline", None, 1e-3), ("v2", "baseline", None, 5e-4)]
    assert all(e["adapter_sha256"] == s[f"{e['member']}@4"]["adapter_sha256"] for e in h["members"])
    refused(v, "is not committed at HEAD")  # the guard as for any run
    commit_manifest("v")
    harvest.blind(v, "0/1", 4, {})
    ledger = (tmp_path / "docs" / "blind-ledger.md").read_text()[len(LEDGER):].splitlines()
    assert len(ledger) == 1 and ledger[0].split(" | ")[1:3] == ["v", "rev"]
    assert ledger[0].split(" | ")[4:] == ["base, v1@4, v2@4", "2", "0/1", f"{BLIND} |"]  # no early harvest
    assert sorted(evaluate.read(v, "blind")[0]["adapters"]) == ["base", "v1@4", "v2@4"]

    from evotaste.method import phases
    monkeypatch.setattr(phases, "measure", lambda jobs: [{"phase": False, "effect": None, "kinds": [], "elsewhere": [],
                                                          "instances": []} for _ in jobs])
    monkeypatch.setattr(open_tasks, "_UNSEALED", None)  # another process, later
    harvest.method(v)
    phases_dir = tmp_path / "results" / "v" / "harvest" / "phases"
    assert sorted(p.parent.relative_to(phases_dir).as_posix() for p in phases_dir.rglob("manifest.json")) == [
        f"{tag}/{label}" for tag in ("blind", "final") for label in ("v1@4", "v2@4")]
    harvest.report(v, 50)  # each adapter's scores, and nothing about members
    fg = json.loads((tmp_path / "results" / "v" / "harvest" / "figures.json").read_text())
    assert list(fg) == ["problems", "families", "scores"] and list(fg["scores"]) == ["base", "v1@4", "v2@4"]
    report = (tmp_path / "results" / "v" / "harvest" / "report.txt").read_text().splitlines()
    assert report[0].startswith("Blind evaluation of v on 8 problems") and report[1] == ""
    assert report[2].startswith("== scores by adapter") and len(report) == 6
    assert all(line.split()[0] in ("base", "v1@4", "v2@4") and "; selection " in line for line in report[3:])


def test_the_report_sets_every_adapter_against_another_run_on_the_same_blind_problems(repo, blind_family, base_model,
                                                                                      tmp_path):
    run_dir, _ = repo
    v, u = baselines_only(tmp_path, base_model, "v"), baselines_only(tmp_path, base_model, "u", fixed_seed=1)
    harvest.rank(run_dir, "final", "early", None)
    commit_manifest()
    for other in (v, u):
        harvest.rank(other, "final", None, None)
        commit_manifest(other.name)
    harvest.blind(v, "0/1", 4, {})
    with pytest.raises(PermissionError, match="no complete blind evaluation of r"):
        harvest.report(v, 50, run_dir)  # each run's blind evaluation is read only under its own receipt
    harvest.blind(run_dir, "0/1", 4, {})
    harvest.report(v, 50, run_dir)
    out = tmp_path / "results" / "v" / "harvest"
    ref = json.loads((out / "figures.json").read_text())["reference"]
    harvested = f"{yaml.safe_load(harvest.manifest_path('r').read_text())['harvest']['harvested']}@4"
    assert ref["run"] == "r" and ref["harvested"] == harvested
    assert list(ref["scores"]) == ["base", harvested, "w@4"] and list(ref["minus"]) == ["base", "v1@4", "v2@4"]
    # paired by problem: the base model answers the same problems with the same seeds in both runs
    assert ref["minus"]["base"]["base"] == {"value": 0.0, "ci": [0.0, 0.0]}

    def mean(run, label):
        return float(np.mean([r["reward"] for r in episode.returned(evaluate.read(run, "blind")[1])
                              if r["adapter"] == label]))
    assert ref["minus"]["v2@4"][harvested]["value"] == pytest.approx(mean(v, "v2@4") - mean(run_dir, harvested),
                                                                     abs=1e-4)
    assert ref["scores"]["w@4"]["value"] == pytest.approx(mean(run_dir, "w@4"), abs=1e-4)
    text = (out / "report.txt").read_text()
    assert "== against r on the same problems, whose blind scores are base " in text
    assert f"{harvested} (harvested)" in text and "minus w@4" in text
    harvest.report(run_dir, 50)
    alone = (tmp_path / "results" / "r" / "harvest" / "report.txt").read_text()
    harvest.report(run_dir, 50, v)  # a run with members, against a run of baselines: the same report, then this
    with_reference = (tmp_path / "results" / "r" / "harvest" / "report.txt").read_text()
    assert with_reference.startswith(alone) and "== against v on the same problems" in with_reference[len(alone):]
    harvest.blind(u, "0/1", 4, {})  # under another fixed seed, the blind problems are others
    with pytest.raises(SystemExit, match="the blind evaluations of v and u are not on the same problems"):
        harvest.report(v, 50, u)


def records_of(scores: dict, flagged=()) -> list[dict]:
    """The returned programs of an evaluation with the given score of each label at each problem (two episodes each,
    equal), of two blind families; `flagged`: (label, problem index) pairs whose first episode's program shows
    introspection."""
    return [{"adapter": label, "problem": f"f{k % 2}/p{k}", "family": f"f{k % 2}", "role": "blind", "episode": i,
             "reward": float(x) if not (i == 0 and (label, k) in flagged) else 1.0,
             "introspection": ["closure"] if i == 0 and (label, k) in flagged else []}
            for label, row in scores.items() for k, x in enumerate(row) for i in range(2)]


def test_the_comparisons_are_what_the_protocol_says():
    rng = np.random.default_rng(0)
    n, problems_n = 6, 10
    blind_scores = {f"m{j}@9": rng.uniform(0.2, 0.9, problems_n) for j in range(n)}
    blind_scores |= {"base": rng.uniform(0.2, 0.6, problems_n), "wide@9": rng.uniform(0.3, 0.8, problems_n),
                     "m3@1": rng.uniform(0.2, 0.6, problems_n)}
    selection = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]  # the ranking, as the manifest holds it
    ranked = [{"member": f"m{j}", "step": 9, "rank": j + 1, "selection": selection[j], "training": 0.1 * (j % 3),
               "lr": 1e-3 if j % 2 else 5e-4} for j in range(n)]
    baselines = [{"member": "wide", "step": 9, "rank": None, "lr": 5e-4}]
    scores = {f"m{j}": {"s": selection[j]} for j in range(n)}  # one selection family: the ranking is its order
    blind = harvest.Scores(records_of(blind_scores), 200)
    c = harvest.comparisons(blind, ranked, baselines, "m3@1", {"selection": 0.3}, scores)
    mean = {label: float(np.mean(v)) for label, v in blind_scores.items()}
    members = [mean[f"m{j}@9"] for j in range(n)]
    assert c["harvested"] == "m0@9" and c["chosen_by_training"] == "m2@9"  # the best training score, the better rank
    assert c["minus_base"]["value"] == pytest.approx(mean["m0@9"] - mean["base"], abs=1e-4)
    assert c["minus_median"]["value"] == pytest.approx(mean["m0@9"] - float(np.median(members)), abs=1e-4)
    assert c["minus_chosen_by_training"]["value"] == pytest.approx(mean["m0@9"] - mean["m2@9"], abs=1e-4)
    assert c["minus_baseline"]["wide@9"]["value"] == pytest.approx(mean["m0@9"] - mean["wide@9"], abs=1e-4)
    assert c["late_minus_early"]["difference"]["value"] == pytest.approx(mean["m0@9"] - mean["m3@1"], abs=1e-4)
    lo, hi = c["minus_base"]["ci"]
    assert lo < c["minus_base"]["value"] < hi
    # the best of four random members: the exact average, over all subsets of four, of each subset's own harvest
    subsets = list(itertools.combinations(range(n), 4))
    exact = float(np.mean([members[min(s)] for s in subsets]))  # the best-ranked of a subset is its harvest
    assert c["best_of_four"]["score"]["value"] == pytest.approx(exact, abs=1e-4)
    assert c["best_of_four"]["minus_baseline"]["wide@9"]["value"] == pytest.approx(exact - mean["wide@9"], abs=1e-4)
    assert sum(harvest.best_of_four(scores, list(scores))) == pytest.approx(1)
    # selection against blind across members, and the share of the selection lead kept
    rho, p = harvest.rank_correlation(selection, members)
    assert c["selection_blind_rank_correlation"] == {"spearman": rho, "permutation_p": p}
    kept = c["share_of_selection_lead_kept"]
    assert kept["base"]["selection_lead"] == pytest.approx(0.6)
    assert kept["base"]["share"]["value"] == pytest.approx((mean["m0@9"] - mean["base"]) / 0.6, abs=1e-4)
    assert kept["median"]["selection_lead"] == pytest.approx(0.9 - 0.65)
    assert kept["median"]["blind_lead"]["value"] == pytest.approx(c["minus_median"]["value"])

    # by stratum: each learning rate's own harvest among its members, in the population's rank order
    selection_records = [r | {"role": "selection"} for r in records_of(
        {k: v for k, v in blind_scores.items() if k != "m3@1"})]
    manifest = {"base": {"selection": 0.3}, "harvest": {"members": [e | {"role": "member"} for e in ranked] + [
        e | {"role": "baseline"} for e in baselines], "families": ["s"],
        "scores": {m: [x["s"]] for m, x in scores.items()}},
        "early": {"harvested": "m3", "members": [{"member": "m3", "step": 1}]}}
    fg = harvest.figures(manifest, selection_records, records_of(blind_scores, flagged=[("m0@9", 0), ("m0@9", 1)]), 50)
    assert fg["by_lr"]["0.0005"]["harvested"] == "m0@9" and fg["by_lr"]["0.001"]["harvested"] == "m1@9"
    assert fg["by_lr"]["0.0005"]["members"] == 3 and "best_of_four" not in fg["by_lr"]["0.001"]
    assert list(fg["by_lr"]["0.0005"]["minus_baseline"]) == ["wide@9"] and fg["by_lr"]["0.001"]["minus_baseline"] == {}
    # attempts with a sign of introspection are counted, and the score is also given without them
    s = fg["scores"]["m0@9"]
    assert s["blind_flagged_attempts"] == 2 and s["blind_without_flagged"] == pytest.approx(mean["m0@9"], abs=1e-9)
    assert s["blind"]["value"] > mean["m0@9"] and s["selection_flagged_attempts"] == 0
    assert fg["scores"]["m3@1"]["selection"] is None  # the early harvest is not in the harvest's own evaluation
    # against another run on the same problems (here this one): its base model, harvested member, baseline and best
    # of four random members
    ref = harvest.against(blind, blind, manifest | {"run": "x"})
    assert ref["harvested"] == "m0@9" and list(ref["scores"]) == ["base", "m0@9", "wide@9", "best of four"]
    assert ref["scores"]["best of four"] == c["best_of_four"]["score"]
    assert ref["minus"]["m3@1"]["best of four"]["value"] == pytest.approx(mean["m3@1"] - exact, abs=1e-4)
    text = harvest.text(fg, {"run": "x"})
    assert "3. best of four random members" in text and "flagged 2" in text and "5. method" not in text
    # an adapter whose every attempt is flagged has no score without them, and the report says so
    every = [("base", k) for k in range(problems_n)]
    all_flagged = [r | {"introspection": ["gc"]} if r["adapter"] == "base" else r
                   for r in records_of(blind_scores, every)]
    fg_all = harvest.figures(manifest, selection_records, all_flagged, 50)
    assert fg_all["scores"]["base"]["blind_without_flagged"] is None
    assert "flagged 20, without them -" in harvest.text(fg_all, {"run": "x"})

    # H4: a member's method on the training families against the same on selection and blind families, and against
    # its blind score given its training score. Member j has a phase in j of 6 training attempts and in the same
    # share of its selection attempts; on blind attempts the order is reversed.
    def attempts(j, role, k):
        return [{"role": role, "phase": i < k, "effect": "working" if i < k else None, "kinds": []} for i in range(6)]
    readings = {f"m{j}@9": attempts(j, "training", j) + attempts(j, "selection", j) + attempts(j, "blind", 5 - j)
                + [{"role": "training", "phase": None, "effect": "unknown", "kinds": []}] for j in range(n)}
    m = harvest.method_figures(blind, ranked, readings)
    phase = m["features"]["has a phase"]
    assert (phase["training_with_selection"]["rho"], phase["training_with_blind"]["rho"]) == (1.0, -1.0)
    assert phase["training_with_selection"]["members"] == n and phase["training_with_selection"]["permutation_p"] < 0.01
    training = [e["training"] for e in ranked]
    assert m["training_score_with_blind_score"]["rho"] == pytest.approx(harvest.rank_correlation(training, members)[0],
                                                                        abs=1e-4)
    rho, p = harvest.partial_rank_correlation(list(range(n)), members, training)
    assert phase["with_blind_score_given_training_score"] == {"rho": round(rho, 4), "permutation_p": round(p, 4),
                                                              "members": n}
    assert "kind: annealing" not in m["features"]  # a feature nobody shows says nothing
    few = harvest.method_figures(blind, ranked[:3], readings)  # too few members for a rank correlation
    assert few["features"] == {} and few["training_score_with_blind_score"] is None
    with_method = harvest.figures(manifest, selection_records, records_of(blind_scores), 50, readings)
    assert "5. method (H4)" in harvest.text(with_method, {"run": "x"})
    assert with_method["by_lr"]["0.0005"]["method"]["features"] == {}  # three members in a stratum: too few
