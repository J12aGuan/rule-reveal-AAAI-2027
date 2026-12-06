"""Run identity: canonical configuration hashing and run-ID construction.

A "run" is the complete output of one generation for one exact combination
of (root seed, subset configuration, scheduling configuration, generator
version). Two invocations with the same root seed and semantically
identical configurations must always resolve to the same run ID -- key
order in the source YAML, the machine's clock, and the output paths chosen
on the command line must never affect it -- so a run ID can be used to
detect "this was already generated" without re-running anything.

This module only computes identity (hashing, ID construction/parsing). It
never touches the filesystem or discovers existing runs; that is
src/rulereveal/run_catalog.py's job.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re

from rulereveal.schemas import SchedulingConfig, SubsetConfig

# Bump this if the *shape* of what gets hashed changes (e.g. a new field is
# added to what counts as "the configuration"), so old and new run IDs never
# collide even if the underlying YAML happens to be identical.
#
# Bumped to 2: SubsetConfig/SchedulingConfig were restructured for the
# six-bank v2 redesign (candidate_standard/candidate_stress split,
# deployment_template with matched/shifted ranges, pairing_transformation)
# -- an entirely different dict shape than v1, so this bump is largely
# redundant with that shape change already producing a different hash, but
# is set explicitly per this module's own stated policy.
RUN_SCHEMA_VERSION = 2

SHORT_HASH_LENGTH = 12

_RUN_ID_PATTERN = re.compile(r"^seed_(-?\d+)_cfg_([0-9a-f]{12})$")


def _canonicalize_subset_config(config: SubsetConfig) -> dict:
    """Canonical dict view of a subset config: no seed, paths, or timestamps.

    SubsetConfig (and its nested SubsetDistribution fields) never carries a
    seed, timestamp, or filesystem path in the first place, so a plain
    dataclasses.asdict() is already exactly the canonical content -- tuples
    (used for ranges) are preserved as JSON arrays, keeping range order
    meaningful ([min, max], not sorted).
    """
    return dataclasses.asdict(config)


def _canonicalize_scheduling_config(config: SchedulingConfig) -> dict:
    """Canonical dict view of a scheduling config. See _canonicalize_subset_config."""
    return dataclasses.asdict(config)


def compute_config_hash(
    subset_config: SubsetConfig,
    scheduling_config: SchedulingConfig,
    generator_version: str,
) -> str:
    """Compute the full SHA-256 configuration hash identifying one run.

    Depends only on the semantic content of both configs, the generator
    version, and RUN_SCHEMA_VERSION -- never on the root seed (a separate,
    explicit part of the run ID), a timestamp, or any file/output path.
    Dict keys are sorted recursively and the JSON is serialized with fixed
    separators, so differently-ordered-but-equal source YAML always
    produces the same hash; list/tuple order is preserved verbatim since it
    is semantically meaningful (e.g. a [min, max] range).

    Uses hashlib.sha256, never Python's built-in hash() (which is salted
    per-process and would make the hash non-reproducible across runs).
    """
    payload = {
        "run_schema_version": RUN_SCHEMA_VERSION,
        "generator_version": generator_version,
        "subset_config": _canonicalize_subset_config(subset_config),
        "scheduling_config": _canonicalize_scheduling_config(scheduling_config),
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def build_run_id(root_seed: int, config_hash: str) -> str:
    """Build the deterministic run ID: seed_<root_seed>_cfg_<first-12-hex-chars>."""
    short_hash = config_hash[:SHORT_HASH_LENGTH]
    return f"seed_{root_seed}_cfg_{short_hash}"


def is_valid_run_id(run_id: str) -> bool:
    """Check whether a string matches the seed_<int>_cfg_<12-hex> run-ID shape."""
    return bool(_RUN_ID_PATTERN.match(run_id))


def parse_run_id(run_id: str) -> tuple[int, str]:
    """Parse a run ID into (root_seed, short_config_hash).

    Raises ValueError with a clear message if run_id is malformed.
    """
    match = _RUN_ID_PATTERN.match(run_id)
    if not match:
        raise ValueError(
            f"Malformed run ID {run_id!r}; expected the form seed_<int>_cfg_<12 hex characters>"
        )
    return int(match.group(1)), match.group(2)
