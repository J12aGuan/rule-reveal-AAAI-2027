"""Demo/External published-slot model for the three Agent Data populations
(core matrices, deployed algorithms, LLM case study).

A population can have BOTH a Demo and an External published dataset at the
same time. The track is derived ONLY from the validated bundle's manifest
``data_source`` -- never from a client-supplied toggle:

    data_source == "external"  -> External track
    anything else (demo_synthetic, hybrid, ...) -> Demo track

Storage layout (backward compatible): the historical single slot
``<root>/<run_id>/`` remains the PRIMARY slot and holds whichever track was
published there first. When the OTHER track is also published, it goes to a
sibling ``<root>/_alt/<run_id>/``. Either track therefore resolves to
whichever of {primary, alt} currently holds a manifest of that track. This
keeps every existing single-track reader/test unchanged while letting the
two tracks coexist and be deleted independently.

Nothing here mutates data; it only resolves paths and reads manifests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DEMO_TRACK = "demo"
EXTERNAL_TRACK = "external"
TRACKS = (DEMO_TRACK, EXTERNAL_TRACK)

_ALT_DIRNAME = "_alt"


def track_of_data_source(data_source: str | None) -> str:
    return EXTERNAL_TRACK if data_source == "external" else DEMO_TRACK


def _load_manifest(slot: Path) -> dict | None:
    manifest_path = slot / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def track_of_slot(slot: Path) -> str | None:
    """The track a published slot currently holds, or None if empty."""
    manifest = _load_manifest(slot)
    if manifest is None:
        return None
    return track_of_data_source(manifest.get("data_source"))


def primary_slot(root: Path, run_id: str) -> Path:
    return root / run_id


def alt_slot(root: Path, run_id: str) -> Path:
    return root / _ALT_DIRNAME / run_id


def dataset_id_of(slot: Path) -> str | None:
    """The stable dataset/bundle identity a slot records (bundle_id, then
    dataset_id), falling back to a content hash of every file. Used for
    stale-request protection on delete. None only if the slot is empty."""
    manifest = _load_manifest(slot)
    if manifest is None:
        return None
    recorded = manifest.get("bundle_id") or manifest.get("dataset_id")
    if recorded:
        return recorded
    hasher = hashlib.sha256()
    for p in sorted(slot.rglob("*")):
        if p.is_file():
            hasher.update(p.relative_to(slot).as_posix().encode())
            hasher.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return f"content:{hasher.hexdigest()[:32]}"


def resolve_slot_for_track(root: Path, run_id: str, track: str) -> Path | None:
    """The directory currently holding this track's published bundle, or
    None. Checks the primary slot first, then the alt slot."""
    for slot in (primary_slot(root, run_id), alt_slot(root, run_id)):
        if track_of_slot(slot) == track:
            return slot
    return None


def target_slot_for_publish(root: Path, run_id: str, track: str) -> Path:
    """Where a newly-published bundle of ``track`` must be written so it
    never overwrites the other track:

    - the primary slot if it is empty or already holds this same track;
    - otherwise the alt slot (the primary is occupied by the other track).
    """
    primary = primary_slot(root, run_id)
    primary_track = track_of_slot(primary)
    if primary_track is None or primary_track == track:
        return primary
    return alt_slot(root, run_id)


def both_tracks_present(root: Path, run_id: str) -> dict[str, dict]:
    """Compact per-track presence/identity summary for a population, for the
    dashboard's Demo/External status panels."""
    out: dict[str, dict] = {}
    for track in TRACKS:
        slot = resolve_slot_for_track(root, run_id, track)
        if slot is None:
            out[track] = {"present": False, "dataset_id": None, "location": None}
        else:
            out[track] = {
                "present": True,
                "dataset_id": dataset_id_of(slot),
                "location": "primary" if slot == primary_slot(root, run_id) else "alt",
            }
    return out
