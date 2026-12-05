"""Resumable stages: one manifest per directory, records in chunks, nothing mixed, nothing lost but the chunks in
flight."""

import threading

import pytest

from evotaste import stages
from evotaste.records import read_json, read_jsonl, write_jsonl_gz

SETTINGS = {"samples": 2, "adapters": {"base": None, "a@4": "abc"}, "scoring": 4}


def records(c, results):
    return [{"job": i, "completion_tokens": 1} for i in results]


def test_a_stage_is_opened_once_and_continued_only_as_itself(tmp_path):
    d = tmp_path / "stage"
    with pytest.raises(SystemExit, match="has not been run"):
        stages.check(d, SETTINGS)
    stages.open_stage(d, SETTINGS, 10, 4)
    manifest = read_json(d / "manifest.json")
    assert (manifest["settings"], manifest["jobs"], manifest["chunk"]) == (SETTINGS, 10, 4)
    stages.open_stage(d, dict(reversed(SETTINGS.items())), 10, 4)  # the same settings: continued
    assert read_json(d / "manifest.json") == manifest
    with pytest.raises(SystemExit, match="other settings .samples differ"):
        stages.open_stage(d, {**SETTINGS, "samples": 8}, 10, 4)
    with pytest.raises(SystemExit, match="other settings .adapters, scoring differ"):
        stages.check(d, {**SETTINGS, "scoring": 5, "adapters": {"base": None, "a@4": "abd"}})
    with pytest.raises(SystemExit, match="10 jobs in chunks of 4 recorded"):
        stages.open_stage(d, SETTINGS, 10, 5)
    other = tmp_path / "unmarked"
    write_jsonl_gz(stages.chunk_path(other, 0), [{}])
    with pytest.raises(SystemExit, match="records without a manifest"):
        stages.open_stage(other, SETTINGS, 1, 1)


def test_shards_partition_the_chunks_and_a_stage_is_read_only_when_complete(tmp_path):
    d = tmp_path / "stage"
    stages.open_stage(d, SETTINGS, 10, 4)
    assert [list(stages.jobs_of(d, c)) for c in range(3)] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert stages.todo(d) == [0, 1, 2] and stages.todo(d, "0/2") == [0, 2] and stages.todo(d, "1/2") == [1]
    with pytest.raises(SystemExit, match="shard 2/2"):
        stages.todo(d, "2/2")
    stages.run_chunks(d, stages.todo(d, "1/2"), lambda c: list(stages.jobs_of(d, c)), records)
    assert stages.todo(d) == [0, 2] and stages.todo(d, "1/2") == []
    with pytest.raises(SystemExit, match="2 chunks missing"):
        stages.read_stage(d, SETTINGS)
    stages.run_chunks(d, stages.todo(d, "0/2"), lambda c: list(stages.jobs_of(d, c)), records)
    assert [r["job"] for r in stages.read_stage(d, SETTINGS)] == list(range(10))  # in job order, whoever made what
    with pytest.raises(SystemExit, match="other settings"):
        stages.read_stage(d, {**SETTINGS, "samples": 1})
    assert [(t["chunk"], t["records"], t["tokens"]) for t in read_jsonl(d / "timing.jsonl")] == [(1, 4, 4), (0, 4, 4),
                                                                                                 (2, 2, 2)]


def test_the_next_chunk_generates_while_one_is_scored_and_a_failure_keeps_the_finished_chunks(tmp_path):
    d = tmp_path / "stage"
    stages.open_stage(d, SETTINGS, 8, 2)
    generated, scoring_started = [], threading.Event()

    def generate(c):
        generated.append(c)
        if c == 2:  # chunk 2 starts generating only once chunk 0 has come back, so while chunk 0 is scored
            assert scoring_started.wait(10)
        return list(stages.jobs_of(d, c))

    def score(c, results):
        scoring_started.set()
        if c == 2:
            raise RuntimeError("the scorer died")
        return records(c, results)

    with pytest.raises(RuntimeError, match="the scorer died"):
        stages.run_chunks(d, stages.todo(d), generate, score)
    assert stages.todo(d) == [2, 3] and generated[:3] == [0, 1, 2]  # two finished, the failed one not written
    assert not list(d.glob(".*tmp")) and not list(d.glob("*.tmp"))
    done = []
    stages.run_chunks(d, stages.todo(d), lambda c: done.append(c) or list(stages.jobs_of(d, c)), records)
    assert done == [2, 3] and len(stages.read_stage(d, SETTINGS)) == 8  # the restart makes only what is missing
