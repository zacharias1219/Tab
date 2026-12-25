"""US-8: one awkward column must not silence the leak scan, and a copied row is a copied row
whatever type the two tables use."""

import time

import numpy as np
import pandas as pd
import pytest

from tab import Tab
from tab.leak import detect_leaks


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 300))
    return pd.DataFrame({"copy": y * 2 + 3, "x": rng.normal(size=300)}), y


@pytest.mark.parametrize("bad", [np.inf, -np.inf, 1e300])
def test_one_extreme_cell_does_not_hide_a_target_copy(table, bad):
    X, y = table
    X.loc[7, "x"] = bad
    assert detect_leaks(X, y).flagged_columns() == ["copy"]
    assert any(f["column"] == "copy" for f in Tab(max_trials=1).fit(X, y).report_.leak_flags)


def test_a_column_that_cannot_be_scanned_is_named(table):
    X, y = table
    X["lists"] = [[i] for i in range(300)]
    r = detect_leaks(X, y)
    assert r.flagged_columns() == ["copy"]
    bad = next(f for f in r.flags if f["column"] == "lists")
    assert bad["type"] == "not_scanned" and bad["error"]


@pytest.mark.parametrize("dtype", ["float64", "Int64", "str"])
def test_overlap_is_found_across_types(dtype):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 10_000, size=(400, 3)), columns=list("abc"))
    y = pd.Series(rng.integers(0, 2, 400))
    r = detect_leaks(X, y, X_test=X.iloc[:100].astype(dtype))
    assert r.overlap["observed_rate"] == 1.0 and r.overlap["flagged"]


def test_scan_stops_at_its_deadline_and_says_so(table):
    X, y = table
    r = detect_leaks(X, y, deadline=time.perf_counter() - 1)
    assert [f["type"] for f in r.flags if f["column"] is not None] == ["not_scanned", "not_scanned"]
