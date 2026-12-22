"""The draw of the families written in December (docs/design/refinement-run-proposal.md, "Families", step 3).

    python -m evotaste.open_tasks.draw <gate>

reads the committed gate result docs/gate/<gate>.yaml (evotaste.gate), takes as candidates the families of the roles
file's draw that passed, draws their roles (open_tasks.drawn) and records the draw in the roles file: the gate's name,
the gated families that failed (a December one gets no role, an old one leaves selection), the candidates and the
blind and selection families. A draw that is recorded is never made again.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import yaml

from evotaste import open_tasks
from evotaste.records import atomic_write

GATES = Path("docs/gate")  # relative to the repository root, where every command runs


def flow(value) -> str:
    """A name, or a list of names, as the roles file writes them."""
    return f"[{', '.join(value)}]" if isinstance(value, list) else value


def record(gate: str, passed: dict[str, bool]) -> dict:
    """Record the draw in the roles file from the gate's verdicts (family -> passed), which must cover the draw's
    families and the selection families; the block it added."""
    data = open_tasks._roles_file()
    draw = data["draw"]
    if "candidates" in draw:
        raise SystemExit(f"{open_tasks.ROLES_FILE}: the draw is recorded already (gate {draw['gate']})")
    gated = set(draw["families"]) | set(data["selection"])
    if sorted(gated - set(passed)):
        raise SystemExit(f"the gate {gate} has no verdict on {sorted(gated - set(passed))}")
    failed = sorted(n for n in gated if not passed[n])
    candidates = sorted(set(draw["families"]) - set(failed))
    block = {"gate": gate, "failed": failed, "candidates": candidates, **open_tasks.drawn(draw["seed"], candidates)}
    text = open_tasks.ROLES_FILE.read_text().rstrip("\n") + "\n"
    text += "".join(f"  {key}: {flow(value)}\n" for key, value in block.items())
    if yaml.safe_load(text) != {**data, "draw": {**draw, **block}}:
        raise SystemExit(f"{open_tasks.ROLES_FILE}: the draw must be its last block")
    atomic_write(open_tasks.ROLES_FILE, text.encode())
    open_tasks.roles.cache_clear()
    open_tasks.roles()  # the file records its draw
    return block


def committed(path: Path) -> None:
    """Refuse a file that is not committed as it is."""
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True)
    changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)])
    if tracked.returncode != 0 or changed.returncode != 0:
        raise SystemExit(f"{path}: the draw reads a committed gate result; commit it first")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gate", help="the gate result's name: docs/gate/<gate>.yaml")
    gate = ap.parse_args(argv).gate
    path = GATES / f"{gate}.yaml"
    committed(path)
    verdicts = {name: v["pass"] for name, v in yaml.safe_load(path.read_text())["families"].items()}
    block = record(gate, verdicts)
    print(f"blind: {', '.join(block['blind'])}\nselection: {', '.join(block['selection'])}\nfailed: "
          f"{', '.join(block['failed']) or 'none'}\nrecorded in {open_tasks.ROLES_FILE}: commit it", flush=True)


if __name__ == "__main__":
    main()
