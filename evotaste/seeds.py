"""Seeds that are pure functions of what they are for."""

from __future__ import annotations

import hashlib


def stable_seed(*parts) -> int:
    """31-bit seed that is a pure function of its arguments (no Python hash randomization)."""
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
