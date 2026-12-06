"""Thin stdlib-only mirror of the run-scoped reference-artifact contract.

The authoritative specification lives in
``benchmark_pipeline/src/rulereveal/artifact_store.py`` (module docstring);
this file re-implements exactly that contract for agent_runner, which cannot
import the benchmark package (both projects ship a top-level package named
``rulereveal``). The shared contract tests in
``benchmark_pipeline/tests/test_artifact_store.py`` load this file by path and
run the identical behavior suite against both implementations -- change the
contract in both places or the tests fail.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

ENV_VAR = "RULEREVEAL_ARTIFACT_ROOT"
LIVE_DIR_NAME = "reference_artifacts"
MARKER_FILENAME = ".rulereveal-live-store"
MARKER_CONTENT = '{"schema": "rulereveal-live-artifact-store/2"}\n'
CATEGORIES = ("Seed", "Generated_Input", "Collected_Input", "Output")

RUN_ID_RE = re.compile(r"^seed_[0-9]{1,10}_cfg_[0-9a-f]{12}$")

GENERATED_CORE_FILENAME = "01_core_matrices.zip"
GENERATED_TIE_FILENAME = "01_core_tie_structure.zip"
GENERATED_DEPLOYED_FILENAME = "03_deployed_algorithm.zip"
GENERATED_LLM_FILENAME = "04_llm_derived.zip"
COLLECTED_LLM_FILENAME = "04_llm_collection.zip"
COLLECTED_LLM_RAW_CACHE_FILENAME = "04_llm_raw_cache.zip"
SEED_PACKAGE_FILENAME = "seed_package.zip"


class ArtifactStoreError(RuntimeError):
    pass


class InvalidRunIdError(ArtifactStoreError):
    pass


class NotALiveStoreError(ArtifactStoreError):
    pass


class ArtifactMissingError(ArtifactStoreError):
    def __init__(self, path: Path, what: str):
        super().__init__(
            f"required artifact is missing: {what} (expected at {path}); "
            "generate or publish it first -- there is no other store and no "
            "fallback"
        )
        self.path = path


class ArtifactConflictError(ArtifactStoreError):
    def __init__(self, path: Path, existing_sha256: str, incoming_sha256: str):
        super().__init__(
            f"artifact conflict at {path}: stored sha256 {existing_sha256} != "
            f"incoming sha256 {incoming_sha256}. The stored artifact was NOT "
            "replaced. A conflicting scientific run must use a new run ID."
        )
        self.path = path
        self.existing_sha256 = existing_sha256
        self.incoming_sha256 = incoming_sha256


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise InvalidRunIdError(
            f"invalid run id {run_id!r}: expected the canonical "
            "seed_<digits>_cfg_<12-hex> form (no separators, no traversal)"
        )
    return run_id


def _validate_filename(filename: str) -> str:
    if (
        not isinstance(filename, str)
        or not filename
        or filename != os.path.basename(filename)
        or filename in (".", "..")
        or filename.startswith(".")
        or "/" in filename
        or "\\" in filename
    ):
        raise ArtifactStoreError(f"invalid artifact filename {filename!r}")
    return filename


def _ensure_live_root(path: Path) -> Path:
    """Resolve and initialize/verify the live-store root: fresh/skeleton
    directories get the marker; any other non-empty directory is rejected so
    a mispointed override can never silently become the live store."""
    resolved = Path(path).resolve()
    marker = resolved / MARKER_FILENAME
    if marker.is_file():
        return resolved
    if resolved.exists():
        if not resolved.is_dir():
            raise NotALiveStoreError(f"{resolved} exists and is not a directory")
        stray = [p.name for p in resolved.iterdir() if p.name not in CATEGORIES]
        if stray:
            raise NotALiveStoreError(
                f"{resolved} is non-empty and carries no {MARKER_FILENAME} marker; "
                f"refusing to treat it as the live artifact store (found e.g. {stray[:3]})"
            )
    resolved.mkdir(parents=True, exist_ok=True)
    marker.write_text(MARKER_CONTENT, encoding="utf-8")
    return resolved


def default_artifact_root() -> Path:
    override = os.environ.get(ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    # .../RuleReveal/agent_runner/artifact_resolver.py -> parents[1] is the
    # combined repository root. Never derived from cwd.
    return Path(__file__).resolve().parents[1] / LIVE_DIR_NAME


@dataclass(frozen=True)
class PublishResult:
    path: Path
    sha256: str
    reused: bool


class ArtifactStore:
    def __init__(self, root=None):
        self.root = _ensure_live_root(Path(root) if root is not None else default_artifact_root())

    def category_dir(self, category: str) -> Path:
        if category not in CATEGORIES:
            raise ArtifactStoreError(f"unknown artifact category {category!r}; expected one of {CATEGORIES}")
        return self.root / category

    def run_dir(self, category: str, run_id: str) -> Path:
        return self.category_dir(category) / validate_run_id(run_id)

    def try_resolve(self, category: str, run_id: str, filename: str):
        path = self.run_dir(category, run_id) / _validate_filename(filename)
        return path if path.is_file() else None

    def resolve(self, category: str, run_id: str, filename: str) -> Path:
        path = self.run_dir(category, run_id) / _validate_filename(filename)
        if not path.is_file():
            raise ArtifactMissingError(path, f"{category}/{run_id}/{filename}")
        return path

    def list_run(self, category: str, run_id: str):
        run_dir = self.run_dir(category, run_id)
        if not run_dir.is_dir():
            return []
        return sorted(p.name for p in run_dir.iterdir() if p.is_file() and not p.name.startswith("."))

    def read_bytes(self, category: str, run_id: str, filename: str) -> bytes:
        return self.resolve(category, run_id, filename).read_bytes()

    def publish_bytes(self, category: str, run_id: str, filename: str, data: bytes) -> PublishResult:
        if not isinstance(data, (bytes, bytearray)):
            raise ArtifactStoreError("publish_bytes requires bytes")
        dest_dir = self.run_dir(category, run_id)
        _validate_filename(filename)
        dest = dest_dir / filename
        incoming_sha = sha256_bytes(bytes(data))
        dest_dir.mkdir(parents=True, exist_ok=True)
        lock_path = dest_dir / ".publish.lock"
        with open(lock_path, "w") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                if dest.exists():
                    existing_sha = sha256_file(dest)
                    if existing_sha == incoming_sha:
                        return PublishResult(path=dest, sha256=existing_sha, reused=True)
                    raise ArtifactConflictError(dest, existing_sha, incoming_sha)
                fd, tmp_name = tempfile.mkstemp(prefix=f".{filename}.tmp-", dir=str(dest_dir))
                try:
                    with os.fdopen(fd, "wb") as tmp:
                        tmp.write(bytes(data))
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    os.replace(tmp_name, dest)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
                dir_fd = os.open(str(dest_dir), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
                return PublishResult(path=dest, sha256=incoming_sha, reused=False)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def publish_file(self, category: str, run_id: str, src, filename=None) -> PublishResult:
        src = Path(src)
        if not src.is_file():
            raise ArtifactMissingError(src, f"source file to publish into {category}/{run_id}")
        return self.publish_bytes(category, run_id, filename or src.name, src.read_bytes())
