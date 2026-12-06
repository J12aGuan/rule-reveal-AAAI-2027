"""Tests for src/rulereveal/deployment_weights.py: uniform default, custom
CSV validation, explicit normalization, and matched/shifted separation.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rulereveal.deployment_weights import (
    normalize_deployment_weights,
    resolve_deployment_weights,
    uniform_deployment_weights,
    validate_deployment_weights,
    weight_vector,
)
from rulereveal.validation import ValidationError

MENU_IDS = ["M1", "M2", "M3", "M4"]


def test_uniform_weights_sum_to_one_and_one_row_per_menu():
    weights_df = uniform_deployment_weights(MENU_IDS)
    assert len(weights_df) == len(MENU_IDS)
    assert weights_df["weight"].sum() == pytest.approx(1.0)
    assert weights_df["weight"].tolist() == pytest.approx([1 / len(MENU_IDS)] * len(MENU_IDS))


def test_resolve_without_custom_path_is_uniform():
    weights_df = resolve_deployment_weights(MENU_IDS, None, "test")
    assert weights_df["weight"].tolist() == pytest.approx([1 / len(MENU_IDS)] * len(MENU_IDS))


def test_resolve_with_valid_custom_csv(tmp_path):
    path = tmp_path / "weights.csv"
    pd.DataFrame({"menu_index": [0, 1, 2, 3], "menu_id": MENU_IDS, "weight": [0.4, 0.3, 0.2, 0.1]}).to_csv(
        path, index=False
    )
    weights_df = resolve_deployment_weights(MENU_IDS, path, "test")
    assert weights_df["weight"].tolist() == pytest.approx([0.4, 0.3, 0.2, 0.1])


def test_custom_csv_missing_menu_rejected(tmp_path):
    path = tmp_path / "weights.csv"
    pd.DataFrame({"menu_index": [0, 1, 2], "menu_id": MENU_IDS[:3], "weight": [0.4, 0.3, 0.3]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValidationError):
        resolve_deployment_weights(MENU_IDS, path, "test")


def test_custom_csv_extra_menu_rejected(tmp_path):
    path = tmp_path / "weights.csv"
    pd.DataFrame(
        {"menu_index": [0, 1, 2, 3, 4], "menu_id": MENU_IDS + ["M5"], "weight": [0.2] * 5}
    ).to_csv(path, index=False)
    with pytest.raises(ValidationError):
        resolve_deployment_weights(MENU_IDS, path, "test")


def test_custom_csv_duplicate_menu_id_rejected(tmp_path):
    path = tmp_path / "weights.csv"
    pd.DataFrame(
        {"menu_index": [0, 1, 2, 3], "menu_id": ["M1", "M1", "M3", "M4"], "weight": [0.25] * 4}
    ).to_csv(path, index=False)
    with pytest.raises(ValidationError, match="duplicate"):
        resolve_deployment_weights(MENU_IDS, path, "test")


def test_custom_csv_negative_weight_rejected(tmp_path):
    path = tmp_path / "weights.csv"
    pd.DataFrame({"menu_index": [0, 1, 2, 3], "menu_id": MENU_IDS, "weight": [1.5, -0.5, 0.0, 0.0]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValidationError, match="nonnegative"):
        resolve_deployment_weights(MENU_IDS, path, "test")


def test_custom_csv_non_summing_weights_rejected(tmp_path):
    path = tmp_path / "weights.csv"
    pd.DataFrame({"menu_index": [0, 1, 2, 3], "menu_id": MENU_IDS, "weight": [0.1, 0.1, 0.1, 0.1]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValidationError, match="sum"):
        resolve_deployment_weights(MENU_IDS, path, "test")


def test_custom_csv_reordered_rows_still_valid_if_content_matches(tmp_path):
    path = tmp_path / "weights.csv"
    # Rows out of menu_index order on disk; resolve must sort before use.
    pd.DataFrame(
        {"menu_index": [2, 0, 3, 1], "menu_id": ["M3", "M1", "M4", "M2"], "weight": [0.2, 0.4, 0.1, 0.3]}
    ).to_csv(path, index=False)
    weights_df = resolve_deployment_weights(MENU_IDS, path, "test")
    assert weights_df["menu_id"].tolist() == MENU_IDS
    assert weights_df["weight"].tolist() == pytest.approx([0.4, 0.3, 0.2, 0.1])


def test_custom_csv_wrong_menu_order_rejected(tmp_path):
    path = tmp_path / "weights.csv"
    # Correct menu_ids present but assigned to the wrong menu_index slots.
    pd.DataFrame(
        {"menu_index": [0, 1, 2, 3], "menu_id": ["M2", "M1", "M3", "M4"], "weight": [0.25] * 4}
    ).to_csv(path, index=False)
    with pytest.raises(ValidationError):
        resolve_deployment_weights(MENU_IDS, path, "test")


def test_validate_deployment_weights_never_normalizes_silently(tmp_path):
    df = pd.DataFrame({"menu_index": [0, 1], "menu_id": ["A", "B"], "weight": [1.0, 1.0]})
    with pytest.raises(ValidationError, match="sum"):
        validate_deployment_weights(df, ["A", "B"], "test")
    # No normalization side effect: the caller's DataFrame is untouched.
    assert df["weight"].tolist() == [1.0, 1.0]


def test_normalize_deployment_weights_is_explicit_and_correct():
    df = pd.DataFrame({"menu_index": [0, 1], "menu_id": ["A", "B"], "weight": [3.0, 1.0]})
    normalized = normalize_deployment_weights(df)
    assert normalized["weight"].tolist() == pytest.approx([0.75, 0.25])
    # Original untouched.
    assert df["weight"].tolist() == [3.0, 1.0]


def test_normalize_deployment_weights_rejects_zero_sum():
    df = pd.DataFrame({"menu_index": [0, 1], "menu_id": ["A", "B"], "weight": [0.0, 0.0]})
    with pytest.raises(ValidationError):
        normalize_deployment_weights(df)


def test_weight_vector_is_in_menu_index_order():
    df = pd.DataFrame({"menu_index": [1, 0], "menu_id": ["B", "A"], "weight": [0.3, 0.7]})
    vec = weight_vector(df)
    assert vec.tolist() == pytest.approx([0.7, 0.3])


def test_matched_and_shifted_weights_are_independent(tmp_path):
    matched_path = tmp_path / "matched.csv"
    shifted_path = tmp_path / "shifted.csv"
    pd.DataFrame({"menu_index": [0, 1], "menu_id": ["A", "B"], "weight": [0.9, 0.1]}).to_csv(matched_path, index=False)
    pd.DataFrame({"menu_index": [0, 1], "menu_id": ["A", "B"], "weight": [0.1, 0.9]}).to_csv(shifted_path, index=False)

    matched_weights = resolve_deployment_weights(["A", "B"], matched_path, "matched")
    shifted_weights = resolve_deployment_weights(["A", "B"], shifted_path, "shifted")

    assert matched_weights["weight"].tolist() != shifted_weights["weight"].tolist()
