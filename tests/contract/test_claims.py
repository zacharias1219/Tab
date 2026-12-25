"""HF-4 and PREREG section 1: when a headline may be called a claim, and how folds are paired."""

import numpy as np
import pytest

from evalkit.headline import build_headline, compare_systems
from evalkit.schema import SchemaError, validate_def
from evalkit.stats import bootstrap_mean_ci


def _skills(n, value, folds=5):
    return {f"d{i:02d}": np.full(folds, value) + 0.001 * np.arange(folds) for i in range(n)}


def _versus(name, n):
    return compare_systems(name, _skills(20, 0.5), _skills(n, 0.4))


def test_every_comparison_needs_enough_shared_datasets():
    head = build_headline("tab", [_versus("flaml", 20), _versus("autogluon", 2)], n_datasets=20)
    assert not head["is_claim"]
    assert any("autogluon" in r and "2 datasets" in r for r in head["not_a_claim_because"])


def test_no_baseline_is_no_claim():
    assert not build_headline("tab", [], n_datasets=20)["is_claim"]


def test_outside_reasons_block_a_claim_and_are_shown():
    head = build_headline("tab", [_versus("flaml", 20)], n_datasets=20, blockers=["FLAML only"])
    assert not head["is_claim"] and head["not_a_claim_because"] == ["FLAML only"]


def test_a_full_comparison_is_a_claim():
    head = build_headline("tab", [_versus("flaml", 20)], n_datasets=20)
    assert head["is_claim"] and head["not_a_claim_because"] == []


def test_unequal_fold_counts_are_an_error_not_a_guess():
    with pytest.raises(ValueError, match="d00.*folds"):
        compare_systems("x", _skills(2, 0.5, folds=5), _skills(2, 0.5, folds=4))


def test_a_score_that_is_not_a_number_never_becomes_a_tie():
    with pytest.raises(ValueError, match="finite"):
        bootstrap_mean_ci(np.array([0.1, np.nan]))
    scores = {"scored_by": "x", "log_loss": float("nan")}
    with pytest.raises(SchemaError, match="log_loss.*finite"):
        validate_def(scores, "results", "scores")
