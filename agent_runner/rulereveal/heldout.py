"""
Task N6: held-out agent evaluation.

The finite-library guarantee covers agents inside the reference library. This
module measures what happens outside it: a held-out agent is run on the
selected menus only, matched to the nearest reference signature by Hamming
distance, and its deployment regret is predicted from that neighbour.

Reporting a single MAE would hide the thing reviewers will ask about, so the
output separates exact-signature matches from approximate ones and records how
often the match is ambiguous.
"""

from __future__ import annotations

import numpy as np


def predict_heldout_behavior(selected_menus, reference_actions,
                             reference_deploy_regret, heldout_actions,
                             heldout_deploy_regret=None,
                             reference_families=None, heldout_families=None,
                             menu_weights=None) -> dict:
    """
    selected_menus            list[int], indices into the candidate bank
    reference_actions         (L, M_test) int
    reference_deploy_regret   (L, M_dep) float
    heldout_actions           (H, M_test) int
    heldout_deploy_regret     (H, M_dep) float, optional, enables MAE
    reference_families        list[str] length L, optional
    heldout_families          list[str] length H, optional
    menu_weights              (M_dep,) optional deployment weights
    """
    S = list(selected_menus)
    ref_sig = np.asarray(reference_actions)[:, S]
    hel_sig = np.asarray(heldout_actions)[:, S]
    L, H = ref_sig.shape[0], hel_sig.shape[0]

    R = np.asarray(reference_deploy_regret, dtype=float)
    w = (np.ones(R.shape[1]) / R.shape[1] if menu_weights is None
         else np.asarray(menu_weights, dtype=float))
    ref_mean = R @ w

    rows = []
    for h in range(H):
        d = (ref_sig != hel_sig[h]).sum(axis=1)
        dmin = int(d.min()) if L else -1
        tied = np.flatnonzero(d == dmin).tolist()
        pred = float(ref_mean[tied].mean())
        row = {"heldout": h, "hamming": dmin, "exact_match": dmin == 0,
               "n_tied": len(tied), "matched": tied, "predicted_regret": pred,
               "tied_spread": float(ref_mean[tied].max() - ref_mean[tied].min())}
        if heldout_deploy_regret is not None:
            actual = float(np.asarray(heldout_deploy_regret, dtype=float)[h] @ w)
            row["actual_regret"] = actual
            row["abs_error"] = abs(pred - actual)
        if reference_families is not None and heldout_families is not None:
            votes = [reference_families[i] for i in tied]
            pred_fam = max(set(votes), key=votes.count)
            row["predicted_family"] = pred_fam
            row["actual_family"] = heldout_families[h]
            row["family_correct"] = pred_fam == heldout_families[h]
        rows.append(row)

    out = {"n_heldout": H, "n_selected_menus": len(S), "per_agent": rows,
           "exact_match_rate": float(np.mean([r["exact_match"] for r in rows])),
           "mean_hamming": float(np.mean([r["hamming"] for r in rows])),
           "mean_tie_size": float(np.mean([r["n_tied"] for r in rows]))}
    if heldout_deploy_regret is not None:
        errs = np.array([r["abs_error"] for r in rows])
        ex = np.array([r["exact_match"] for r in rows], dtype=bool)
        out["mae"] = float(errs.mean())
        out["mae_exact_match"] = float(errs[ex].mean()) if ex.any() else None
        out["mae_approx_match"] = float(errs[~ex].mean()) if (~ex).any() else None
        # Baseline every reviewer will ask for: predict the library mean.
        out["mae_library_mean_baseline"] = float(
            np.mean([abs(float(np.asarray(heldout_deploy_regret)[h] @ w)
                         - ref_mean.mean()) for h in range(H)]))
    if reference_families is not None and heldout_families is not None:
        out["family_accuracy"] = float(np.mean([r["family_correct"] for r in rows]))
    return out
