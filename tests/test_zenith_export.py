"""Export and prune (scripts/zenith/export.py) with stand-ins for the machine and the copy: the machine side runs
in-process on a directory standing for personal storage, and the copy is a local file copy that can break halfway."""

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "zenith"))
import export  # noqa: E402
import zenith  # noqa: E402

LAYOUT = {"resume": ["members/m00/state.json", "members/m00/checkpoint/optimizer.pt"],
          "records": ["members/m00/episodes/step_000001.jsonl.gz", "members/m00/episodes/step_000002.jsonl.gz",
                      "members/m00/probes/step_000002.json"],
          "adapters": ["members/m00/adapters/step_000002/adapter.safetensors"]}


@pytest.fixture
def sides(tmp_path, monkeypatch):
    """(the platform's run directory, the Compute side's runs root, a switch that breaks the next copy halfway)."""
    home, local = tmp_path / "platform", tmp_path / "compute" / "runs"
    run = home / "runs" / "r"
    for cls in LAYOUT.values():
        for p in cls:
            (run / p).parent.mkdir(parents=True, exist_ok=True)
            (run / p).write_bytes(p.encode() * 100)
    monkeypatch.setenv("EVOTASTE_RUNS", str(home / "runs"))
    monkeypatch.setenv("ZENITH_HOME", str(home))
    monkeypatch.setattr(export, "member_files", lambda r, m: LAYOUT)
    monkeypatch.setattr(export, "machine", lambda rev, what, r, ms, data=None:
                        export.manifest(r, ms.split(",")) if what == "manifest" else export.prune(r, ms.split(","),
                                                                                                    data))
    breaks = []

    def copy(source, target, paths):
        for i, p in enumerate(paths):
            if breaks and i == len(paths) // 2:
                breaks.clear()
                raise zenith.PlatformError("connection closed")
            (target / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(source) / p, target / p)
    monkeypatch.setattr(export, "copy", copy)
    return run, local, breaks


def test_an_interrupted_export_removes_nothing_and_a_second_one_removes_only_verified_records(sides, capsys):
    run, local, breaks = sides
    breaks.append(True)
    with pytest.raises(zenith.PlatformError):
        export.export("r", ["m00"], "rev", True, local)
    assert all((run / p).exists() for cls in LAYOUT.values() for p in cls)
    assert export.export("r", ["m00"], "rev", True, local) == 0
    assert not any((run / p).exists() for p in LAYOUT["records"])
    assert all((run / p).exists() for p in LAYOUT["resume"] + LAYOUT["adapters"])
    assert all((local / "r" / p).read_bytes() == p.encode() * 100 for p in LAYOUT["records"] + LAYOUT["adapters"])
    assert not any((local / "r" / p).exists() for p in LAYOUT["resume"])
    out = capsys.readouterr().out
    assert "removed 3 records" in out and "GiB of personal storage" in out


def test_a_record_whose_copy_differs_or_that_changed_since_is_kept(sides, monkeypatch, capsys):
    run, local, _ = sides
    copy = export.copy

    def copy_then_change(source, target, paths):
        copy(source, target, paths)
        (target / LAYOUT["records"][0]).write_bytes(b"damaged in transit")
        (run / LAYOUT["records"][1]).write_bytes(b"rewritten on the platform after the manifest")
    monkeypatch.setattr(export, "copy", copy_then_change)
    assert export.export("r", ["m00"], "rev", True, local) == 1
    assert [p for p in LAYOUT["records"] if (run / p).exists()] == LAYOUT["records"][:2]
    out = capsys.readouterr().out
    assert "differing: ['members/m00/episodes/step_000001.jsonl.gz']" in out
    assert "removed 1 records" in out
