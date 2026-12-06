"""Stable scientific-input fingerprint, and the historical-witness binding.

The fingerprint identifies the run's SCIENTIFIC inputs only:

* the byte content of every Seed bank CSV in the published Seed package;
* the configuration identity the Seed manifest records (run id, root seed,
  full config hash, generation-config checksums).

It deliberately ignores everything that legitimately changes between two
honest rebuilds of the same science: generation/freeze timestamps, the
rendered validation PDF, packaging order, and zip-level bytes.

Two further values complete the covered input set:

* the frozen calibration/test split (``agent_runner/data/frozen_split_
  seed2099.csv``) — a shipped scientific data input to Core derivation;
* the tie-structure scientific hash, which identifies the exact tie
  mathematics derived from the Seed and the recorded agent objectives
  (admissible sets, exact rational scores, consistency groups,
  canonical-rule selections) while ignoring the volatile provenance
  checksums the tie artifact embeds (the Seed package's zip-level sha
  changes with harmless timestamps; the science does not). Because every
  agent objective enters the tie structure's cell-level content, a change
  to the agent definitions/objectives changes this hash even when the Seed
  is untouched — code identity is covered through its derived scientific
  record rather than through brittle source-byte hashing.

``docs/provenance/historical_tie_witness.binding.json`` records both values
alongside the witness file's own sha256. Every use of the historical
witness must verify the binding first: if the Seed, the configuration, the
objectives, or the tie structure change scientifically, the witness is
REJECTED as incompatible (``ScientificInputMismatchError``) and a new
validation of any preserved realization is required. A binding mismatch is
an input-compatibility failure, not a software error, and is reported as
such.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

FINGERPRINT_SCHEMA = "rulereveal-scientific-input-fingerprint/1"
BINDING_SCHEMA = "rulereveal-historical-witness-binding/1"
BINDING_FILENAME = "historical_tie_witness.binding.json"

# Seed-manifest keys that carry scientific identity. Everything else in the
# manifest (frozen_at, generation_timestamp, run_status, generator_version,
# pregeneration_artifacts with its rendered-PDF checksum, the redundant
# banks block) may change between honest rebuilds of identical science.
_MANIFEST_SCIENCE_KEYS = ("run_id", "root_seed", "full_config_hash", "config_checksums")


class ScientificInputMismatchError(RuntimeError):
    """The historical witness is bound to different scientific inputs.

    This is NOT a software failure: it means the Seed, configuration,
    objectives or tie structure changed scientifically since the witness
    was validated, so the preserved realization must not be reused until a
    new validation binds it (or a new witness) to the current inputs.
    """

    def __init__(self, mismatches: list[dict]):
        self.mismatches = mismatches
        parts = "; ".join(
            f"{m['component']}: expected {m['expected'][:16]}…, got {m['actual'][:16]}…"
            for m in mismatches
        )
        super().__init__(
            "historical witness rejected: scientific inputs changed "
            f"({parts}). A new validation is required; the witness is never "
            "silently reused against different scientific inputs."
        )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(obj) -> str:
    return _sha256_bytes(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def seed_scientific_content(seed_zip: Path | bytes) -> dict:
    """The scientific content of a published Seed package: per-CSV content
    hashes plus the manifest's scientific-identity keys."""
    data = seed_zip if isinstance(seed_zip, bytes) else Path(seed_zip).read_bytes()
    members: dict[str, str] = {}
    manifest = None
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith("/"):
                continue
            base = name.split("/", 1)[1] if "/" in name else name
            if base == "manifest.json":
                manifest = json.loads(zf.read(name).decode("utf-8"))
                continue
            if base.endswith(".csv"):
                members[base] = _sha256_bytes(zf.read(name))
            # everything else (rendered PDFs, packaging extras) is volatile
    if manifest is None:
        raise ValueError("seed package has no manifest.json member")
    science_manifest = {k: manifest[k] for k in _MANIFEST_SCIENCE_KEYS if k in manifest}
    missing = [k for k in _MANIFEST_SCIENCE_KEYS if k not in science_manifest]
    if missing:
        raise ValueError(f"seed manifest lacks scientific-identity keys: {missing}")
    return {"csv_members": members, "manifest_science": science_manifest}


def seed_scientific_fingerprint(seed_zip: Path | bytes) -> str:
    return _canonical_json_sha256(
        {"schema": FINGERPRINT_SCHEMA, "seed": seed_scientific_content(seed_zip)}
    )


def tie_structure_scientific_sha256(tie_zip: Path | bytes) -> str:
    """Hash of the tie structure's scientific content: the full record with
    the volatile provenance block (embedded input zip checksums) removed."""
    data = tie_zip if isinstance(tie_zip, bytes) else Path(tie_zip).read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        record = json.loads(zf.read("tie_structure.json").decode("utf-8"))
    record.pop("derived_from", None)
    return _canonical_json_sha256(record)


def default_split_csv_path() -> Path:
    return Path(__file__).resolve().parents[3] / "agent_runner" / "data" / "frozen_split_seed2099.csv"


@dataclass(frozen=True)
class Fingerprint:
    seed_scientific_fingerprint: str
    split_csv_sha256: str | None
    tie_structure_scientific_sha256: str | None

    @property
    def combined(self) -> str:
        return _canonical_json_sha256(
            {
                "schema": FINGERPRINT_SCHEMA,
                "seed_scientific_fingerprint": self.seed_scientific_fingerprint,
                "split_csv_sha256": self.split_csv_sha256,
                "tie_structure_scientific_sha256": self.tie_structure_scientific_sha256,
            }
        )

    def as_dict(self) -> dict:
        return {
            "schema": FINGERPRINT_SCHEMA,
            "seed_scientific_fingerprint": self.seed_scientific_fingerprint,
            "split_csv_sha256": self.split_csv_sha256,
            "tie_structure_scientific_sha256": self.tie_structure_scientific_sha256,
            "combined": self.combined,
        }


def compute_fingerprint(
    seed_zip: Path | bytes,
    tie_zip: Path | bytes | None = None,
    split_csv: Path | bytes | None = None,
) -> Fingerprint:
    if split_csv is None and default_split_csv_path().is_file():
        split_csv = default_split_csv_path()
    if isinstance(split_csv, bytes):
        split_sha = _sha256_bytes(split_csv)
    elif split_csv is not None:
        split_sha = _sha256_file(Path(split_csv))
    else:
        split_sha = None
    return Fingerprint(
        seed_scientific_fingerprint=seed_scientific_fingerprint(seed_zip),
        split_csv_sha256=split_sha,
        tie_structure_scientific_sha256=(
            None if tie_zip is None else tie_structure_scientific_sha256(tie_zip)
        ),
    )


def default_binding_path() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "provenance" / BINDING_FILENAME


def build_binding(
    *,
    run_id: str,
    seed_zip: Path | bytes,
    tie_zip: Path | bytes,
    witness_path: Path,
    split_csv: Path | bytes | None = None,
) -> dict:
    fp = compute_fingerprint(seed_zip, tie_zip, split_csv)
    return {
        "schema": BINDING_SCHEMA,
        "run_id": run_id,
        "witness_file_sha256": _sha256_file(Path(witness_path)),
        "seed_scientific_fingerprint": fp.seed_scientific_fingerprint,
        "split_csv_sha256": fp.split_csv_sha256,
        "tie_structure_scientific_sha256": fp.tie_structure_scientific_sha256,
        "combined_fingerprint": fp.combined,
        "statement": (
            "The historical tie witness is valid only against these scientific "
            "inputs. If any recorded value no longer matches the live "
            "artifacts, the witness must be rejected and re-validated; "
            "timestamp and packaging differences do not enter these values."
        ),
    }


def load_binding(path: Path | None = None) -> dict:
    binding_path = Path(path or default_binding_path())
    if not binding_path.is_file():
        raise FileNotFoundError(f"witness binding not found at {binding_path}")
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    if binding.get("schema") != BINDING_SCHEMA:
        raise ValueError(f"unexpected witness-binding schema: {binding.get('schema')!r}")
    return binding


def verify_binding(
    binding: dict,
    *,
    run_id: str,
    seed_zip: Path | bytes,
    tie_zip: Path | bytes,
    witness_path: Path,
    split_csv: Path | bytes | None = None,
) -> Fingerprint:
    """Verify the witness binding against the live artifacts.

    Returns the freshly computed fingerprint on success; raises
    ``ScientificInputMismatchError`` (never a generic error) when any
    scientific component differs from what the witness was validated
    against."""
    fp = compute_fingerprint(seed_zip, tie_zip, split_csv)
    actual = {
        "run_id": run_id,
        "witness_file_sha256": _sha256_file(Path(witness_path)),
        "seed_scientific_fingerprint": fp.seed_scientific_fingerprint,
        "split_csv_sha256": fp.split_csv_sha256,
        "tie_structure_scientific_sha256": fp.tie_structure_scientific_sha256,
        "combined_fingerprint": fp.combined,
    }
    mismatches = [
        {"component": key, "expected": str(binding.get(key)), "actual": str(value)}
        for key, value in actual.items()
        if str(binding.get(key)) != str(value)
    ]
    if mismatches:
        raise ScientificInputMismatchError(mismatches)
    return fp
