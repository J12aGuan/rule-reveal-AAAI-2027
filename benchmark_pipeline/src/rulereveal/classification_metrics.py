"""Generic binary-classification metrics (AUROC/AUPRC) for prespecified
family-membership PROXY comparisons only -- e.g. "is this agent's novelty
score higher because it is outside the reference library's represented
families" (in-library-family vs. outside-family/deployed-algorithm/
language-model agents).

This module is deliberately separate from rulereveal.novelty.
auroc_auprc_status, which is an intentional, unrelated stub for a
different, not-yet-scientifically-confirmed use (a binary "was this
prediction acceptably accurate" correctness label for the main reference/
calibration/test pipeline). Nothing here changes that stub's behavior or
its "not yet defined" status.

Family-membership classification is a PROXY for behavioral novelty, never
a claim about prediction correctness -- see the paper's own framing
("family membership is treated only as a proxy for behavioral novelty").
Callers must label results accordingly and must never present this proxy
AUROC/AUPRC as validating prediction accuracy.
"""

from __future__ import annotations

import numpy as np

MIN_CLASSIFICATION_N = 4


def _unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason, "auroc": None, "auprc": None}


def _rank_based_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC via the Mann-Whitney U statistic (rank-sum), no external
    dependency. positives = labels == 1, scored so that a HIGHER score is
    predicted-more-likely-positive (matches novelty score used to predict
    "outside/novel" membership).
    """
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    sorted_scores = scores[order]
    # Average ranks across ties (1-indexed), the standard Mann-Whitney tie handling.
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    rank_sum_pos = ranks[labels == 1].sum()
    u_statistic = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_statistic / (n_pos * n_neg))


def _auprc_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve) via the
    standard step-function definition, thresholding at every distinct
    observed score, descending.
    """
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    n_pos = int(labels.sum())

    tp = 0
    fp = 0
    average_precision = 0.0
    prev_recall = 0.0
    for label in sorted_labels:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / n_pos
        average_precision += precision * (recall - prev_recall)
        prev_recall = recall
    return float(average_precision)


def compute_auroc(scores: dict[str, float], labels: dict[str, bool]) -> dict:
    """AUROC for a prespecified binary label, using `scores` (e.g. novelty
    scores) as the classifier's decision statistic and `labels` as ground
    truth. label True/1 must be the class EXPECTED TO SCORE HIGHER (e.g.
    "outside-family"/"is_novel_population" -- never "represented_family"
    directly, since represented-family agents are expected to have LOWER
    novelty; callers distinguishing represented- from outside-family
    agents must pass `labels[agent_id] = not represented_family[agent_id]`).

    Returns {"available": False, "reason": ...} when fewer than
    MIN_CLASSIFICATION_N agents have both a score and a label, or when only
    one class is present (AUROC/AUPRC are undefined with a single class --
    this is the expected, correct outcome for a population that is
    entirely one label, e.g. an LLM-only population where every agent has
    represented_family=False by construction, never an error to work
    around).
    """
    agent_ids = sorted(set(scores) & set(labels))
    if len(agent_ids) < MIN_CLASSIFICATION_N:
        return _unavailable(
            f"fewer than {MIN_CLASSIFICATION_N} agents have both a score and a label ({len(agent_ids)} available)"
        )
    label_array = np.array([1 if labels[a] else 0 for a in agent_ids], dtype=float)
    if label_array.sum() == 0 or label_array.sum() == len(label_array):
        return _unavailable("only one class is present in this population -- AUROC/AUPRC require both classes")
    score_array = np.array([scores[a] for a in agent_ids], dtype=float)
    auroc = _rank_based_auroc(score_array, label_array)
    return {"available": True, "reason": None, "auroc": auroc, "auprc": None, "n": len(agent_ids)}


def compute_auprc(scores: dict[str, float], labels: dict[str, bool]) -> dict:
    """AUPRC (average precision) for the same prespecified binary-label
    setup as compute_auroc. See compute_auroc's docstring for the shared
    availability rules.
    """
    agent_ids = sorted(set(scores) & set(labels))
    if len(agent_ids) < MIN_CLASSIFICATION_N:
        return _unavailable(
            f"fewer than {MIN_CLASSIFICATION_N} agents have both a score and a label ({len(agent_ids)} available)"
        )
    label_array = np.array([1 if labels[a] else 0 for a in agent_ids], dtype=float)
    if label_array.sum() == 0 or label_array.sum() == len(label_array):
        return _unavailable("only one class is present in this population -- AUROC/AUPRC require both classes")
    score_array = np.array([scores[a] for a in agent_ids], dtype=float)
    auprc = _auprc_from_scores(score_array, label_array)
    return {"available": True, "reason": None, "auroc": None, "auprc": auprc, "n": len(agent_ids)}


def compute_auroc_auprc(scores: dict[str, float], labels: dict[str, bool]) -> dict:
    """Convenience wrapper computing both metrics in one pass; returns a
    single {"available", "reason", "auroc", "auprc", "n"} dict.
    """
    auroc_result = compute_auroc(scores, labels)
    if not auroc_result["available"]:
        return auroc_result
    auprc_result = compute_auprc(scores, labels)
    return {
        "available": True,
        "reason": None,
        "auroc": auroc_result["auroc"],
        "auprc": auprc_result["auprc"],
        "n": auroc_result["n"],
    }


def compute_family_novelty_classification_report(
    scores: dict[str, float], represented_family: dict[str, bool], population: str,
) -> dict:
    """AUROC/AUPRC for one POPULATION's own represented-family vs.
    outside-family novelty-based classification, with every field the
    project's provenance contract requires stated explicitly rather than
    left for a caller to infer: the score used, the positive/negative
    class identities and direction, both class counts, total count,
    positive-class prevalence, and which population these agents came
    from. label = NOT represented_family (positive/expected-higher-score
    class is "outside_family", matching compute_auroc's own documented
    label-direction contract) -- callers must never pass
    represented_family directly as the label. Marks unavailable (with the
    exact reason) rather than fabricating a score when this population has
    fewer than MIN_CLASSIFICATION_N agents or only one class -- e.g. a
    population that is, by construction, entirely one family status is a
    correct, expected "unavailable" outcome, never an error to work
    around.
    """
    labels = {a: (not represented_family[a]) for a in scores if a in represented_family}
    usable_scores = {a: s for a, s in scores.items() if a in labels}
    total_count = len(usable_scores)
    positive_count = sum(1 for v in labels.values() if v)
    negative_count = total_count - positive_count
    result = compute_auroc_auprc(usable_scores, labels)
    return {
        "population": population,
        "score_used": "signature_novelty",
        "positive_class": "outside_family",
        "negative_class": "represented_family",
        "positive_class_count": positive_count,
        "negative_class_count": negative_count,
        "total_count": total_count,
        "positive_class_prevalence": (positive_count / total_count) if total_count else None,
        **result,
    }


MIN_ASSOCIATION_N = 3


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks across ties (1-indexed) -- the standard tie-handling
    convention, shared with _rank_based_auroc above.
    """
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    sorted_values = values[order]
    i = 0
    n = len(sorted_values)
    while i < n:
        j = i
        while j + 1 < n and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def compute_novelty_prediction_error_association(
    novelty_by_agent: dict[str, float], absolute_error_by_agent: dict[str, float], population: str,
) -> dict:
    """Spearman rank correlation between signature novelty and absolute
    prediction error for one POPULATION, with the statistic name, value,
    sample size, and population stated explicitly (Source of Truth
    Section 7's required "association between novelty and prediction
    error"). Rank-based (not Pearson) for the same reason _rank_based_
    auroc is rank-based: no linear-relationship assumption is scientifically
    confirmed. Computed via Pearson correlation of the RANKS (the standard
    Spearman definition), no external dependency. Marks unavailable, with
    an honest reason, when fewer than MIN_ASSOCIATION_N paired observations
    exist or either series is constant (rank correlation is undefined for
    a constant series -- never silently reported as 0.0 or 1.0).
    """
    agent_ids = sorted(set(novelty_by_agent) & set(absolute_error_by_agent))
    n = len(agent_ids)
    if n < MIN_ASSOCIATION_N:
        return {
            "population": population, "statistic": "spearman_rank_correlation", "value": None, "n": n,
            "available": False,
            "reason": f"fewer than {MIN_ASSOCIATION_N} agents have both a novelty score and a prediction error ({n} available)",
        }
    x = np.array([novelty_by_agent[a] for a in agent_ids], dtype=float)
    y = np.array([absolute_error_by_agent[a] for a in agent_ids], dtype=float)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return {
            "population": population, "statistic": "spearman_rank_correlation", "value": None, "n": n,
            "available": False,
            "reason": "novelty score or absolute prediction error is constant across this population -- rank correlation is undefined",
        }
    rank_x, rank_y = _rank(x), _rank(y)
    correlation_matrix = np.corrcoef(rank_x, rank_y)
    return {
        "population": population, "statistic": "spearman_rank_correlation",
        "value": float(correlation_matrix[0, 1]), "n": n, "available": True, "reason": None,
    }
