"""
Selective prediction beyond the reference library, per the 18 July rulings.

Novelty score of a held-out agent: minimum normalized Hamming distance between
its signature on the B selected menus and any reference signature. The
abstention threshold is chosen on a calibration split and evaluated on a
disjoint test split; the 2-of-8 operating point is reported as a comparison,
never used for selection. Small novelty is an empirical confidence signal, not
a guarantee; the formal guarantee stays with the finite reference library.
"""

from __future__ import annotations

import numpy as np


def novelty_scores(ref_sig: np.ndarray, held_sig: np.ndarray) -> np.ndarray:
    """Min over reference agents of mean action mismatch on selected menus."""
    H, B = held_sig.shape
    out = np.empty(H)
    for h in range(H):
        out[h] = (ref_sig != held_sig[h]).mean(axis=1).min()
    return out


def nearest_prediction(ref_sig, held_sig, ref_target):
    """Tied-nearest-signature average of the reference deployment regret."""
    H = held_sig.shape[0]
    pred = np.empty(H)
    for h in range(H):
        d = (ref_sig != held_sig[h]).sum(axis=1)
        tied = np.flatnonzero(d == d.min())
        pred[h] = float(ref_target[tied].mean())
    return pred


def risk_coverage(novelty, abs_err, thresholds):
    rows = []
    for t in thresholds:
        acc = novelty <= t + 1e-12
        rows.append({"threshold": float(t), "coverage": float(acc.mean()),
                     "risk": float(abs_err[acc].mean()) if acc.any() else np.nan,
                     "n_accepted": int(acc.sum())})
    return rows


def auc_separation(novelty, is_outside):
    """Mann-Whitney AUC: probability a random outside agent scores higher
    novelty than a random in-family one."""
    a, b = novelty[is_outside], novelty[~is_outside]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    wins = (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()
    return float(wins / (len(a) * len(b)))


def calibrate_threshold(novelty_cal, err_cal, thresholds, risk_target=0.05,
                        min_coverage=0.25):
    """Largest threshold whose calibration risk stays within target, subject to
    a coverage floor; falls back to the minimum-risk threshold meeting the
    floor if none meets the target."""
    best, fallback = None, None
    for t in thresholds:
        acc = novelty_cal <= t + 1e-12
        if acc.mean() < min_coverage or not acc.any():
            continue
        r = err_cal[acc].mean()
        if fallback is None or r < fallback[1]:
            fallback = (t, r)
        if r <= risk_target:
            best = (t, r)
    return best or fallback
