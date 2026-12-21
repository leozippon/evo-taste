"""A job's weights (scripts/zenith/weights.py): fetched where allowed, and never accepted unless every file of the
manifest is there with its SHA-256 and nothing else is. ModelScope is stood in for by file:// URLs."""

import hashlib
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO / "scripts" / "zenith"))
import weights  # noqa: E402

FILES = {"model.safetensors": b"tensors" * 1000, "config.json": b'{"layers": 2}', "chat_template.jinja": b"ours"}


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
    assert "3 files verified" in capsys.readouterr().out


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


def test_the_repository_holds_what_must_come_from_our_copy():
    spec = REPO / "configs" / "weights" / "Qwen3.8-27B-FP8"
    want = weights.manifest(spec)
    held = {p.name for p in spec.iterdir()} - {"SHA256SUMS"}
    assert held == {"chat_template.jinja", "tokenizer_config.json", "LICENSE"}
    assert all(weights.sha256(spec / n) == want[n] for n in held)
