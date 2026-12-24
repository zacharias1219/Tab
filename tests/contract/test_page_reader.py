"""US-14, reader view: what a recruiter or researcher sees on the page must be true and legible."""

import re

import pytest

from report.build import build_page


def _comparison(baseline, diff, lo, hi, verdict, wins=0, ties=0, losses=0):
    return {
        "baseline": baseline, "n_datasets": 2, "mean_diff": diff, "ci_low": lo, "ci_high": hi, "verdict": verdict,
        "wins": wins, "ties": ties, "losses": losses, "secondary": {},
    }


def _row(system, dataset, skill, secs, vs=None):
    r = {
        "system": system, "dataset": dataset, "n_folds": 5, "mean_skill": skill, "mean_log_loss": 0.5, "mean_auc": None,
        "median_actual_s": secs, "max_peak_rss_gb": 0.2, "failures": [],
    }
    if vs:
        r["vs_primary"] = {"primary": "tab", "mean_diff": 0.0, "ci_low": -0.1, "ci_high": 0.1, "verdict": vs}
    return r


@pytest.fixture
def doc(valid_results):
    d = valid_results
    d["analyses"]["cost"] = [{"system": "tab", "median_actual_s": 58.2, "max_peak_rss_gb": 0.4}]
    d["analyses"]["per_dataset"] = [
        _row("tab", "alpha", 0.36, 50.0), _row("flaml", "alpha", 0.31, 60.0, "win"), _row("flaml", "beta", 0.29, 60.0, "tie"),
        _row("tab", "beta", 0.28, 51.0),
    ]
    d["headline"]["comparisons"] = [_comparison("flaml", 0.01, -0.02, 0.04, "tie", wins=1, ties=1)]
    return d


def _html(doc, tmp_path):
    return (build_page(doc, tmp_path) / "index.html").read_text(encoding="utf-8")


def _section(html, sid):
    return re.search(rf'<section id="{sid}">(.*?)</section>', html, re.S).group(1)


def test_y_axis_labels_are_distinct(doc, tmp_path):
    ticks = re.findall(r"class='tick y' text-anchor='end'>([^<]+)<", _html(doc, tmp_path))
    assert len(ticks) >= 3
    assert len(set(ticks)) == len(ticks), ticks


def test_single_fold_runs_do_not_claim_no_losses(doc, tmp_path):
    for r in doc["analyses"]["per_dataset"]:
        if "vs_primary" in r:
            r["vs_primary"]["verdict"] = "insufficient"
    losses = _section(_html(doc, tmp_path), "losses")
    assert "No per-dataset losses" not in losses
    assert "one fold" in losses


def test_smoke_page_says_the_benchmark_has_not_run(doc, tmp_path):
    doc["config"]["mode"] = "smoke"
    assert "not the benchmark" in _html(doc, tmp_path)
    doc["config"]["mode"] = "skeleton"
    assert "not the benchmark" in _html(doc, tmp_path)


def test_headline_draws_every_interval(doc, tmp_path):
    doc["headline"]["comparisons"].append(_comparison("logreg", 0.1, 0.05, 0.15, "win", wins=2))
    head = _section(_html(doc, tmp_path), "headline")
    assert head.count("class='ci'") == 2


def test_skill_matrix_has_one_row_per_dataset(doc, tmp_path):
    bench = _section(_html(doc, tmp_path), "benchmark")
    matrix = re.search(r"<table class='matrix'>(.*?)</table>", bench, re.S).group(1)
    assert matrix.count("<tr>") == 3  # header, alpha, beta
    assert "<strong>0.360</strong>" in matrix  # best system on alpha


def test_repro_block_has_a_real_clone_url(doc, tmp_path):
    repro = _section(_html(doc, tmp_path), "repro")
    assert "git clone https://github.com/zacharias1219/Tab" in repro
    assert "this repo" not in repro


STUDIES = {
    "controller_study": {
        "statement": "Controller saved 40.0% compute.", "verdict": "partial", "margin": 0.004,
        "rows": [{"dataset": "gamma", "compute_saved": 0.4, "score_change": -0.001, "stop_reasons": ["plateau", "ceiling"]}],
    },
    "leak_study": {
        "statement": "Pooled simple-set recall 0.95.",
        "recall": [{"type": "T1", "severity": "exact", "n": 20, "recall": 0.95, "ci_low": 0.76, "ci_high": 0.99, "simple_set": True}],
        "manual_review": [{"dataset": "delta", "flags": [{"column": "duration", "type": "target_copy", "score": 0.97}]}],
    },
    "time_study": {
        "statement": "Random folds overstate skill.",
        "synthetic_drift": {"skill_random": [0.5, 0.5], "skill_forward": [0.1, 0.2],
                            "optimism_gap": {"estimate": 0.35, "ci_low": 0.3, "ci_high": 0.4}},
    },
    "stacking_ablation": {"statement": "Stacking helps.", "comparison": _comparison("tab_nostack", 0.002, 0.001, 0.003, "win", 1, 1)},
}


def test_studies_are_tables_not_json_dumps(doc, tmp_path):
    doc["analyses"].update(STUDIES)
    html = _html(doc, tmp_path)
    for text in ("gamma", "40.0%", "duration", "delta", "exact", "Synthetic drift", "0.350", "Stacking helps."):
        assert text in html, text
    assert "{&quot;" not in html and "&quot;: " not in html  # no JSON dump reaches the reader


def test_study_values_are_escaped(doc, tmp_path):
    study = {**STUDIES["leak_study"], "manual_review": [
        {"dataset": "delta", "flags": [{"column": "<script>x</script>", "type": "t", "score": 1.0}]}]}
    doc["analyses"]["leak_study"] = study
    assert "<script>x" not in _html(doc, tmp_path)


def test_run_errors_are_escaped(doc, tmp_path):
    doc["runs"][0].update(status="error", error="<img src=x onerror=alert(1)>", scores=None, proba_sha256=None)
    assert "<img src=x" not in _html(doc, tmp_path)

def test_headline_opens_with_a_plain_verdict(doc, tmp_path):
    doc["headline"]["is_claim"] = True
    doc["headline"]["comparisons"] = [
        _comparison("flaml", -0.02, -0.03, -0.01, "loss"), _comparison("autogluon", 0.0, -0.1, 0.1, "tie"),
        _comparison("hgb_default", 0.03, 0.01, 0.05, "win"), _comparison("logreg", 0.1, 0.05, 0.15, "win"),
    ]
    head = _section(_html(doc, tmp_path), "headline")
    assert "Tab beats default gradient boosting and logistic regression, ties AutoGluon and loses to FLAML." in head


def test_plain_verdict_is_hedged_without_a_claim(doc, tmp_path):
    doc["headline"]["is_claim"] = False
    assert "Too few datasets for a claim" in _section(_html(doc, tmp_path), "headline")
