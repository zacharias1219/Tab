"""HF-1 on the real pipeline: preprocessing, base models, stacker and calibrator inside `Tab.fit`,
each with a deliberately leaky variant that the same check must catch."""

import numpy as np
import pytest

import tab.api
import tab.calibration
from tab.calibration import TemperatureScaler
from tab.preprocess import Preprocessor
from tab.stacking import Stacker
from tests.canary.pipeline_checks import (
    check_cross_fitting,
    check_inner_preprocessing,
    noise_advantage,
    noise_table,
)

MAX_HONEST_ADVANTAGE = 0.02


def test_no_inner_model_beats_the_prior_on_noise():
    assert noise_advantage() < MAX_HONEST_ADVANTAGE


def test_canary_models_fitted_on_validation_rows_are_caught(monkeypatch):
    honest = tab.api.inner_folds
    monkeypatch.setattr(
        tab.api, "inner_folds", lambda y, k, s: [(np.arange(len(y)), va) for _, va in honest(y, k, s)]
    )
    assert noise_advantage() > 5 * MAX_HONEST_ADVANTAGE


def test_inner_preprocessing_never_sees_validation_rows(monkeypatch):
    check_inner_preprocessing(monkeypatch)


def test_canary_preprocessor_fitted_on_all_rows_is_caught(monkeypatch):
    X_all, _ = noise_table()

    class Leaky(Preprocessor):
        extra_rows = tuple(X_all.index)

        def fit(self, X):
            return super().fit(X_all)

    with pytest.raises(AssertionError, match="fitted on them"):
        check_inner_preprocessing(monkeypatch, Leaky)


def test_stacker_is_cross_fitted(monkeypatch):
    check_cross_fitting(monkeypatch, tab.api, "Stacker")


def test_calibrator_is_cross_fitted(monkeypatch):
    check_cross_fitting(monkeypatch, tab.calibration, "TemperatureScaler")


@pytest.mark.parametrize("cls", [Stacker, TemperatureScaler])
def test_canary_meta_model_scoring_its_own_rows_is_caught(monkeypatch, cls):
    module, name = (tab.api, "Stacker") if cls is Stacker else (tab.calibration, "TemperatureScaler")

    class Leaky(cls):
        """Scores the rows it was fitted on along with the ones it was asked for."""

        def fit(self, p, *a, **k):
            super().fit(p, *a, **k)
            self.predict_proba(p) if cls is Stacker else self.transform(p)
            return self

    with pytest.raises(AssertionError, match="it was fitted on"):
        check_cross_fitting(monkeypatch, module, name, Leaky)
