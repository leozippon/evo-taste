"""A job's weights (scripts/zenith/weights.py): fetched where allowed, and never accepted unless every file of the
manifest is there with its SHA-256 and nothing else is; a cache on personal storage within a budget, topped up by one
job at a time, never holding a partial or bad file. ModelScope is stood in for by file:// URLs."""

import hashlib
import os
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO / "scripts" / "zenith"))
import weights  # noqa: E402

FILES = {"model.safetensors": b"tensors" * 1000, "tokenizer.json": b"tok" * 500, "config.json": b'{"layers": 2}',
         "chat_template.jinja": b"ours"}  # 7,000, 1,500, 13 and 4 bytes


@pytest.fixture
def model(tmp_path):
    """(the hub's URL pattern, the manifest's directory, the copy's directory). The chat template is in the
    repository's directory only; the hub serves another one, as ModelScope does."""
    hub, spec = tmp_path / "hub", tmp_path / "spec"
    hub.mkdir()
    spec.mkdir()
    for name, data in FILES.items():
        (hub / name).write_bytes(b"theirs" if name == "chat_template.jinja" else data)
    (spec / "chat_template.jinja").write_bytes(FILES["chat_template.jinja"])
    (spec / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in FILES.items()))
    return f"file://{hub}/{{name}}", spec, tmp_path / "models" / "m"


def test_a_copy_is_fetched_from_the_hub_and_the_repository_then_found_verified(model, capsys):
    url, spec, copy = model
    weights.ensure("m", copy, "modelscope", spec, url)
    assert {p.name: p.read_bytes() for p in copy.iterdir()} == FILES
    for p in Path(url[len("file://"):]).parent.iterdir():
        p.unlink()  # a second call that fetched anything would now fail
    weights.ensure("m", copy, "modelscope", spec, url)
    assert "4 files verified" in capsys.readouterr().out


def test_weights_that_differ_from_the_manifest_never_pass(model):
    url, spec, copy = model
    weights.ensure("m", copy, "modelscope", spec, url)
    (copy / "config.json").write_bytes(b'{"layers": 3}')
    with pytest.raises(SystemExit, match="allows no fetch"):  # a published copy is only verified
        weights.ensure("m", copy, "none", spec, url)
    Path(url[len("file://"):].format(name="config.json")).write_bytes(b"changed upstream")
    with pytest.raises(SystemExit, match="config.json: no copy with the manifest's SHA-256"):
        weights.ensure("m", copy, "modelscope", spec, url)
    (copy / "config.json").write_bytes(FILES["config.json"])
    (copy / "extra.safetensors").write_bytes(b"x")
    with pytest.raises(SystemExit, match="files the manifest does not name"):
        weights.ensure("m", copy, "modelscope", spec, url)


def test_the_cache_keeps_the_largest_files_within_its_budget_and_a_job_fetches_only_the_rest(model, tmp_path):
    url, spec, copy = model
    cache, want = tmp_path / "cache" / "m", weights.manifest(spec)
    weights.ensure("m", copy, "modelscope", spec, url, cache)
    assert weights.top_up(copy, cache, want, 7000 + 13) == ["model.safetensors", "config.json"]  # tokenizer: too big
    assert sorted(p.name for p in cache.iterdir()) == ["config.json", "model.safetensors"]
    for name in ("model.safetensors", "config.json"):
        Path(url[len("file://"):].format(name=name)).unlink()  # a fetch of a cached file would now fail
    later = tmp_path / "later" / "m"
    weights.ensure("m", later, "modelscope", spec, url, cache)
    assert {p.name: p.read_bytes() for p in later.iterdir()} == FILES
    assert weights.top_up(later, cache, want, 2**30) == ["tokenizer.json", "chat_template.jinja"]


def test_one_job_tops_up_at_a_time_and_a_stopped_job_leaves_no_file_or_lock_for_good(model, tmp_path, monkeypatch):
    url, spec, copy = model
    cache, want = tmp_path / "cache" / "m", weights.manifest(spec)
    weights.ensure("m", copy, "modelscope", spec, url)

    def stopped(src, dst):  # the job is stopped halfway through its first file
        Path(dst).write_bytes(Path(src).read_bytes()[:10])
        raise OSError("stopped")
    monkeypatch.setattr(weights.shutil, "copyfile", stopped)
    with pytest.raises(OSError, match="stopped"):
        weights.top_up(copy, cache, want, 2**30)
    monkeypatch.undo()
    assert [p.name for p in cache.iterdir()] == [".model.safetensors.part"]  # nothing under a real name
    assert weights.seed(cache, tmp_path / "later" / "m", want) == set()
    (cache / ".lock").mkdir()  # a job that is topping up, or one killed with no chance to release its lock
    assert weights.top_up(copy, cache, want, 2**30) is None
    assert sorted(p.name for p in cache.iterdir()) == [".lock", ".model.safetensors.part"]
    old = time.time() - weights.STALE - 1
    os.utime(cache / ".lock", (old, old))
    assert len(weights.top_up(copy, cache, want, 2**30)) == 4
    assert {p.name: p.read_bytes() for p in cache.iterdir()} == FILES


def test_a_bad_cached_file_is_fetched_again_and_leaves_the_cache(model, tmp_path, capsys):
    url, spec, copy = model
    cache = tmp_path / "cache" / "m"
    weights.ensure("m", copy, "modelscope", spec, url, cache)
    weights.top_up(copy, cache, weights.manifest(spec), 2**30)
    (cache / "model.safetensors").write_bytes(b"bit rot")
    later = tmp_path / "later" / "m"
    weights.ensure("m", later, "modelscope", spec, url, cache)
    assert (later / "model.safetensors").read_bytes() == FILES["model.safetensors"]
    assert not (cache / "model.safetensors").exists()
    assert "model.safetensors from the cache differs from the manifest; removed" in capsys.readouterr().out


def test_the_repository_holds_what_must_come_from_our_copy():
    spec = REPO / "configs" / "weights" / "Qwen3.8-27B-FP8"
    want = weights.manifest(spec)
    held = {p.name for p in spec.iterdir()} - {"SHA256SUMS"}
    assert held == {"chat_template.jinja", "tokenizer_config.json", "LICENSE"}
    assert all(weights.sha256(spec / n) == want[n] for n in held)
