"""US-2: what the in-fold preprocessing keeps."""

import numpy as np
import pandas as pd
import pytest

from tab.preprocess import Preprocessor


@pytest.mark.parametrize("mode", ["onehot", "ordinal"])
def test_a_rare_flag_is_kept(mode):
    v = np.zeros(20_000)
    v[:18] = 1.0
    p = Preprocessor(mode=mode).fit(pd.DataFrame({"f": v}))
    t = p.transform(pd.DataFrame({"f": [0.0, 1.0]}))
    assert t[0, 0] != t[1, 0]


def test_wide_one_hot_tables_use_single_precision():
    X = pd.DataFrame({"c": pd.Categorical(list("abcd") * 10)})
    assert Preprocessor(mode="onehot").fit(X).transform(X).dtype == np.float32


def test_text_codes_do_not_depend_on_the_column_type():
    raw = ["a", "b", "a", None, "c", "a"]
    X = pd.DataFrame({"c": raw})
    p = Preprocessor(mode="ordinal").fit(X)
    want = p.transform(X)
    for t in ("category", "string"):
        np.testing.assert_array_equal(p.transform(X.astype(t)), want)
