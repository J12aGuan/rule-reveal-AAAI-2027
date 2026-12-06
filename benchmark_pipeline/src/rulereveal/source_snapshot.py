"""Anonymous, deterministic identifier of the producing source tree.

This module deliberately does NOT record a git commit hash: commit ids of
the development repository are publicly resolvable (they identify the repo
and its authors on the hosting service) and therefore never belong in
submission-facing artifacts, manifests, or reproducibility packages. The
checksum below identifies the exact code that ran without pointing at any
repository.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

# src/rulereveal/source_snapshot.py -> benchmark_pipeline root.
_ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@functools.lru_cache(maxsize=1)
def source_snapshot() -> str:
    """Anonymous, deterministic identifier of the producing source tree:
    sha256 over sorted (posix relative path, file sha256) pairs of every
    ``*.py`` file under ``src/rulereveal/`` and ``scripts/`` relative to
    the benchmark_pipeline root. Deliberately NOT a git commit hash --
    commit ids of the development repository are publicly resolvable and
    never belong in submission-facing artifacts."""
    entries = []
    for base in (_ROOT / "src" / "rulereveal", _ROOT / "scripts"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            entries.append((path.relative_to(_ROOT).as_posix(), _sha256_file(path)))
    digest = hashlib.sha256()
    for rel, sha in sorted(entries):
        digest.update(rel.encode("utf-8"))
        digest.update(sha.encode("utf-8"))
    return digest.hexdigest()
