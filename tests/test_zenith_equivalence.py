"""The comparison of two machines' problems (scripts/zenith/equivalence.py): identical files pass, and any differing
number, status or problem is reported by family and fails."""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "zenith"))
import equivalence  # noqa: E402

PROBLEM = {"family": "f", "anchors": [[1.5, 2.0]], "practice": [[3.0, 4.0]],
           "programs": {"strong": {"status": "ok", "instances": [["ok", 10.0, 0.95]]}}}
BASE = {"meta": {"kernel": "Haswell"}, "problems": {"f/a": PROBLEM, "g/a": {**copy.deepcopy(PROBLEM), "family": "g"}}}


def test_identical_files_pass_and_every_difference_is_reported_by_family(capsys):
    assert equivalence.compare(BASE, copy.deepcopy(BASE)) == 0
    assert "2 families, 2 identical" in capsys.readouterr().out
    other = copy.deepcopy(BASE)
    other["problems"]["f/a"]["anchors"][0][0] = 1.5000001
    other["problems"]["f/a"]["programs"]["strong"]["instances"][0][0] = "timeout"
    del other["problems"]["g/a"]["programs"]  # programs are compared only when both files have them
    assert equivalence.compare(BASE, other) == 1
    out = capsys.readouterr().out
    assert "differing: f" in out and "'ok' != 'timeout'" in out
    assert [line.split()[3] for line in out.splitlines() if line.startswith(("f ", "g "))] == ["1", "0"]
    del other["problems"]["g/a"]
    assert equivalence.compare(BASE, other) == 1
    assert "g/a only in base" in capsys.readouterr().out
