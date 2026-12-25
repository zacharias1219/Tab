"""A result can be trusted only if what it says is what was run: setup fingerprints, `verify`, redo."""

import json

import pytest

from bench import assemble as asm
from bench import datasets, params, paths, runner
from bench.systems import _common
from bench.verify import verify

TUNED = {"controller_window": 12, "controller_delta": 0.002, "leak_threshold": 0.8, "calibrate": False,
         "non_inferiority_margin": 0.004}


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SPLITS", tmp_path / "splits")
    monkeypatch.setattr(paths, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(paths, "TUNED", tmp_path / "tuned_params.json")
    return tmp_path


def _run(world, system="logreg", budget=20.0, fold=0, **kw):
    ds = datasets.load("fixture_binary")
    sp = datasets.write_split(ds, fold, paths.SPLITS, paths.LABELS)
    return runner.run_one(system, ds.name, None, fold, 0, budget, 1, sp, world / "runs", **kw)


def _assemble(world, systems=("prior", "logreg"), mode="skeleton"):
    for s in systems:
        _run(world, s)
    return asm.assemble(world / "runs", world / "results.json", mode, 20.0, list(systems), ["fixture_binary"], [0])


def test_runs_made_before_tuning_are_not_reused_after_it(world):
    _run(world, "tab", budget=6.0)
    _run(world, "logreg", budget=6.0)
    paths.TUNED.write_text(json.dumps(TUNED))
    assert not params.load().provisional
    with pytest.raises(runner.SettingsMismatch, match="code or tuned parameters"):
        _run(world, "tab", budget=6.0)
    _run(world, "logreg", budget=6.0)  # a baseline does not depend on Tab's parameters


def test_verify_accepts_an_untouched_result(world):
    _assemble(world)
    assert verify(world / "results.json", world / "runs") == []


def _set_wall(d):
    d["runs"][0]["actual_wall_s"] = 0.01


def _set_status(d):
    d["runs"][0].update(status="error", error="x", scores=None)


def _set_statement(d):
    d["headline"]["statement"] = "tab beats everything"


def _set_mean(d):
    d["analyses"]["per_dataset"][0]["mean_skill"] = 0.9


def _drop_run(d):
    d["runs"].pop()


@pytest.mark.parametrize("tamper", [_set_wall, _set_status, _set_statement, _set_mean, _drop_run])
def test_verify_catches_any_edit(world, tamper):
    _assemble(world)
    doc = json.loads((world / "results.json").read_text())
    tamper(doc)
    (world / "results.json").write_text(json.dumps(doc))
    assert verify(world / "results.json", world / "runs")


def test_verify_rebuilds_missing_labels(world):
    import shutil

    _assemble(world)
    shutil.rmtree(paths.LABELS)
    shutil.rmtree(paths.SPLITS)
    assert verify(world / "results.json", world / "runs") == []


def test_redoing_a_run_keeps_the_old_one_and_says_why(world):
    first = _run(world, "prior")
    runner.redo(world / "runs", "prior", "fixture_binary", 0, 0, reason="laptop slept")
    second = _run(world, "prior")
    assert second["run_id"] == first["run_id"]
    kept = list((world / "runs" / "_redone").rglob("record.json"))
    assert len(kept) == 1 and json.loads(kept[0].read_text()) == first
    doc = _assemble(world)
    assert doc["analyses"]["redone_runs"] == [{"run_id": first["run_id"], "reason": "laptop slept",
                                              "status": "ok", "actual_wall_s": first["actual_wall_s"]}]
    with pytest.raises(ValueError, match="reason"):
        runner.redo(world / "runs", "prior", "fixture_binary", 0, 0, reason=" ")


def test_results_carry_what_the_page_needs(world):
    doc = _assemble(world)
    assert doc["analyses"]["dataset_sizes"] == [
        {"dataset": "fixture_binary", "n_train": 160, "n_features": 5, "n_classes": 2}]
    seconds = {r["system"]: r["actual_wall_s"] for r in doc["runs"]}
    for row in doc["analyses"]["per_dataset"]:
        assert row["mean_actual_s"] == pytest.approx(seconds[row["system"]])


def test_a_provisional_or_partial_benchmark_is_not_a_claim(world, monkeypatch):
    monkeypatch.setattr(datasets, "check_frozen", lambda: False)
    reasons = _assemble(world, mode="full")["headline"]["not_a_claim_because"]
    text = " ".join(reasons)
    for expected in ("1 of 20 datasets", "flaml", "autogluon", "provisional", "not frozen"):
        assert expected in text, expected


def test_floors_run_to_completion_but_automl_systems_are_stopped():
    """PREREG section 3."""
    assert runner.kill_after_s("tab", 60) == runner.kill_after_s("flaml", 60) == 90
    assert runner.kill_after_s("logreg", 60) == runner.kill_after_s("hgb_default", 60) >= 3600


def test_the_plain_logistic_floor_uses_the_library_default():
    """PREREG section 3: "default LogisticRegression"."""
    from sklearn.linear_model import LogisticRegression

    from bench.systems import logreg

    assert logreg.make_model(seed=0).max_iter == LogisticRegression().max_iter


@pytest.mark.parametrize("name", ["tab", "flaml", "autogluon"])
def test_every_system_gets_the_same_time_to_fit(name):
    """No wrapper may reserve its own margin: that would hand its rivals more search time."""
    src = (paths.ROOT / "bench" / "systems" / f"{name}.py").read_text()
    assert "remaining_s()" in src and "margin" not in src
    assert _common.Context


def test_versions_record_every_shared_native_library():
    assert {"xgboost", "lightgbm", "catboost", "torch"} <= set(asm.VERSIONED)


def test_a_benchmark_run_leaves_its_leaderboard(world):
    """US-4: when a run finishes, leaderboard.json lists each model."""
    _run(world, "tab", budget=6.0)
    lb = json.loads((world / "runs" / "tab" / "fixture_binary" / "f0_s0" / "leaderboard.json").read_text())
    assert {e["family"] for e in lb["entries"]} >= {"logistic", "hist_gb"}


def test_pairing_uses_the_fold_number_not_the_position():
    def rec(system, fold, skill):
        return {"system": system, "dataset": "d", "fold": fold, "status": "ok", "actual_wall_s": 1.0, "budget_ratio": 0.1,
                "peak_rss_gb_tree": 0.1, "within_nfr1": True, "run_id": f"{system}{fold}",
                "scores": {"skill": skill, "auc": None, "log_loss": 1 - skill}}

    skill = {0: 0.1, 1: 0.5, 2: 0.9}
    runs = [rec("tab", f, skill[f]) for f in (1, 2)] + [rec("flaml", f, skill[f]) for f in (0, 1)]
    _, head = asm.analyses(runs)
    assert head["comparisons"][0]["mean_diff"] == pytest.approx(0.0)


def test_study_summaries_name_failed_runs():
    from bench import ablation, controller_study

    def rec(system, d, status="ok"):
        ok = status == "ok"
        return {"run_id": f"{system}__{d}__f0__s0", "system": system, "dataset": d, "fold": 0, "status": status,
                "error": None if ok else "boom", "actual_wall_s": 5.0, "stop_reason": None, "peak_rss_gb_tree": 0.1,
                "scores": {"skill": 0.5, "auc": None, "log_loss": 0.5} if ok else None}

    runs = [rec("tab_fixed", "a"), rec("tab", "a", "error"), rec("tab_fixed", "b"), rec("tab", "b")]
    out = controller_study.summarize(runs, margin=0.01)
    assert out["failures"] == [{"run_id": "tab__a__f0__s0", "status": "error", "error": "boom"}]
    assert "1 of 4 runs failed" in out["statement"]
    runs = [rec("tab", "a"), rec("tab_nostack", "a", "timeout")]
    assert "1 of 2 runs failed" in ablation.summarize(runs)["statement"]


def test_results_never_hold_nan(world):
    _run(world, "prior")
    rec_file = world / "runs" / "prior" / "fixture_binary" / "f0_s0" / "record.json"
    rec = json.loads(rec_file.read_text())
    rec["scores"]["ece"] = float("nan")
    rec_file.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="finite"):
        asm.assemble(world / "runs", world / "r.json", "skeleton", 20.0, ["prior"], ["fixture_binary"], [0])



def test_a_study_is_recomputed_when_its_runs_change(world):
    from bench.cli import _study_inputs
    from bench.grid import GridSpec

    args = (world / "runs", params.load(), GridSpec(20.0, 1))
    before = _study_inputs("stacking_ablation", *args), _study_inputs("leak_study", *args)
    _run(world, "prior")
    assert _study_inputs("stacking_ablation", *args) != before[0]
    assert _study_inputs("leak_study", *args) == before[1]
