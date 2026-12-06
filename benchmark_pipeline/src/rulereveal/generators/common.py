"""Domain-independent utilities shared by the subset and scheduling generators.

Covers deterministic seed derivation, RNG construction, ID formatting, and
stable file I/O helpers (checksums, deterministic CSV writing). No generator
should hardcode a configuration range or an output path here; this module
only holds mechanics that both generators need.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

# Bumped to 2.0.0: six-bank redesign -- paired matched/shifted deployment
# templates, candidate standard/stress split, base_menu_id/
# candidate_condition columns, and menu_summary.csv all change what a run's
# published output contains, so this must be a new run identity (see
# run_identity.compute_config_hash, which hashes this constant), never an
# in-place overwrite of a 1.x run's files.
#
# Bumped to 3.0.0: the senior author's confirmed subset stress/shifted risk
# range change ([0.30, 0.75] -> [0.20, 0.60], see configs/subset_generation
# .yaml) plus the three new paired-oracle/empty-oracle post-generation
# checks change what a "valid generated run" means, so this must be a new
# run identity, never an in-place overwrite of a 2.x run's files.
GENERATOR_VERSION = "3.0.0"

DOMAIN_PREFIXES = {"subset": "SUB", "scheduling": "SCH"}
BANK_PREFIXES = {
    "candidate": "CAND",
    "matched_deployment": "MATCH",
    "shifted_deployment": "SHIFT",
}


def format_template_id(domain: str, template_index: int) -> str:
    """Build a deterministic deployment-template ID, e.g. SUB-TEMPLATE-000001.

    This is the base_menu_id shared by exactly one matched_deployment menu
    and one shifted_deployment menu (the two paired outputs of this
    template) -- it is never itself a published menu_id.
    """
    return f"{DOMAIN_PREFIXES[domain]}-TEMPLATE-{template_index:06d}"


def format_rejected_menu_id(domain: str, bank: str, attempt_index: int) -> str:
    """Build a menu_id for a rejected (never published) generation attempt.

    Guaranteed never to collide with a real format_menu_id output (which
    never contains "REJECTED"), so menu_summary.csv rows for rejected
    attempts are unambiguous even though they never appear in menus.csv.
    """
    domain_prefix = DOMAIN_PREFIXES[domain]
    bank_prefix = BANK_PREFIXES[bank]
    return f"{domain_prefix}-{bank_prefix}-REJECTED-{attempt_index:06d}"


def percentile_preserving_remap(percentile: float, target_range: tuple[float, float]) -> float:
    """The pairing_transformation: map a shared [0, 1] percentile linearly
    into target_range.

    Used to derive both the matched and shifted value (risk or deadline) of
    a paired deployment menu from one shared per-item/per-job percentile
    draw, so a template's matched and shifted versions are the same
    underlying draw expressed in each range -- not two independent samples.
    Name/version ("percentile_preserving_linear_remap", "1.0") are recorded
    in configuration (see schemas.PairingTransformation) and hashed into run
    identity, so a future change to this transformation always produces a
    new run rather than silently reinterpreting old menus.
    """
    lo, hi = target_range
    return lo + percentile * (hi - lo)


def derive_seed(root_seed: int, *parts: str) -> int:
    """Deterministically derive a child seed from a root seed and string parts.

    Uses SHA-256 (not Python's built-in hash(), which is randomized per
    process for strings) so the same root seed and parts always produce the
    same child seed across runs and machines.
    """
    payload = f"{root_seed}|{'|'.join(parts)}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:16], 16) % (2**32)


def make_rng(seed: int) -> np.random.Generator:
    """Build a numpy random Generator from an integer seed."""
    return np.random.default_rng(seed)


def format_menu_id(domain: str, bank: str, bank_menu_index: int) -> str:
    """Build a deterministic menu ID, e.g. SUB-CAND-000001."""
    domain_prefix = DOMAIN_PREFIXES[domain]
    bank_prefix = BANK_PREFIXES[bank]
    return f"{domain_prefix}-{bank_prefix}-{bank_menu_index:06d}"


def format_row_id(prefix: str, index: int) -> str:
    """Build a two-digit row ID such as I01 or J01 (I03, J12, ...)."""
    return f"{prefix}{index:02d}"


def round_stable(value: float, ndigits: int = 4) -> float:
    """Round a float to a fixed precision for stable, reproducible CSV text."""
    return float(np.round(value, ndigits))


def sha256_of_file(path: Path) -> str:
    """Compute the SHA-256 checksum of a file's contents."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_of_config(path: Path) -> str:
    """Compute the SHA-256 checksum of a configuration file."""
    return sha256_of_file(path)


def positive_int(value: str) -> int:
    """Argparse type: parse a positive integer, rejecting zero and negative values."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {parsed}")
    return parsed


@dataclass
class GenerationAttemptResult:
    """One menu-generation attempt: accepted or rejected, plus its oracle
    diagnostic (summary_row, ready to append to menu_summary.csv) and its
    domain-specific payload (only meaningful when accepted).
    """

    accepted: bool
    rejection_reason: str
    summary_row: Any
    payload: Any


def generate_with_oracle_filter(
    attempt_fn: Callable[[], GenerationAttemptResult], max_attempts: int, context: str,
) -> tuple[GenerationAttemptResult, list[GenerationAttemptResult]]:
    """Repeatedly call attempt_fn until it returns an accepted result.

    Every call to attempt_fn draws fresh randomness from the caller's own
    RNG stream, so a rejected attempt is never repeated identically -- this
    is the shared "reject and regenerate" loop used by both the candidate
    and paired-deployment generation paths (rulereveal.generators.subset,
    rulereveal.generators.scheduling), bounded so a systematically
    unsatisfiable configuration fails fast (RuntimeError) instead of
    looping forever.

    Returns (accepted_result, all_attempt_results_including_rejected) --
    callers use the second element to build menu_summary.csv rows for every
    attempt, accepted or not.
    """
    attempts: list[GenerationAttemptResult] = []
    for _ in range(max_attempts):
        result = attempt_fn()
        attempts.append(result)
        if result.accepted:
            return result, attempts
    raise RuntimeError(
        f"{context}: exceeded {max_attempts} generation attempts without producing an accepted menu "
        "-- the configured ranges/thresholds may be too strict; inspect the rejection reasons in "
        "menu_summary.csv for the attempts made so far, or relax min_feasible_actions / "
        "oracle_tie_count_threshold / oracle_tie_fraction_threshold."
    )


def write_csv_deterministic(df: pd.DataFrame, path: Path, sort_columns: list[str]) -> None:
    """Sort rows deterministically and write a CSV with stable formatting.

    Floats are already rounded by the generators before this call; this
    function only fixes row order and avoids pandas index columns so that
    repeated runs with the same input produce byte-identical files.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_df = df.sort_values(by=sort_columns, kind="mergesort").reset_index(drop=True)
    sorted_df.to_csv(path, index=False, float_format="%.4f")
