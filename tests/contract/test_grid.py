"""Grid, resume and study plumbing: finished work is never lost, mixed up or measured under different rules."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench import ablation, controller_study, datasets, grid, params, paths, runner


@pytest.fixture
def spec():
    return grid.GridSpec(budget_s=20.0, cpus=1, mem_limit_gb=4.0)


def _one(tmp_path, budget=20.0, cpus=1):
    ds = datasets.load("fixture_binary")
    sp = datasets.write_split(ds, 0, tmp_path / "s", tmp_path / "l")
    return runner.run_one("prior", ds.name, None, 0, 0, budget, cpus, sp, tmp_path / "runs")


@pytest.mark.parametrize("change", [{"budget": 60.0}, {"cpus": 2}])
def test_resume_refuses_a_record_made_under_other_settings(tmp_path, change):
    _one(tmp_path)
    with pytest.raises(runner.SettingsMismatch, match="--runs"):
        _one(tmp_path, **change)


def test_every_mode_has_its_own_runs_folder():
    roots = {paths.runs_for(m) for m in ("skeleton", "smoke", "full", "controller", "time", "dev")}
    assert len(roots) == 6
    assert all(paths.RUNS in r.parents for r in roots)


def test_grid_reports_a_broken_dataset_and_finishes_the_rest(tmp_path, spec):
    def load(name):
        if name == "broken":
            raise OSError("download failed")
        return datasets.load(name)

    with pytest.raises(grid.GridError, match="broken.*download failed"):
        grid.run_grid(["prior"], ["broken", "fixture_binary"], [0], spec, tmp_path / "runs", load=load)
    assert (tmp_path / "runs" / "prior" / "fixture_binary" / "f0_s0" / "record.json").exists()


@pytest.mark.parametrize("study", ["ablation", "controller"])
def test_studies_use_the_memory_guard(tmp_path, monkeypatch, study):
    seen = []

    def fake_grid(systems, dsets, folds, spec, runs_root, **kw):
        seen.append(spec)
        raise RuntimeError("stop here")

    monkeypatch.setattr(grid, "run_grid", fake_grid)
    with pytest.raises(RuntimeError, match="stop here"):
        if study == "ablation":
            ablation.run(["fixture_binary"], [0], grid.GridSpec(60.0, 1, mem_limit_gb=5.0), tmp_path)
        else:
            controller_study.run(["fixture_binary"], [0], grid.GridSpec(300.0, 1, mem_limit_gb=5.0), tmp_path)
    assert seen[0].mem_limit_gb == 5.0


TUNED = {"controller_window": 12, "controller_delta": 0.002, "leak_threshold": 0.8, "calibrate": False,
         "non_inferiority_margin": 0.004}


def test_tuned_params_have_one_reader(tmp_path):
    p = tmp_path / "tuned_params.json"
    assert params.load(p).provisional
    p.write_text(json.dumps(TUNED))
    t = params.load(p)
    assert (t.window, t.delta, t.leak_threshold, t.calibrate, t.margin) == (12, 0.002, 0.8, False, 0.004)
    assert not t.provisional


def test_tuned_params_file_with_a_missing_key_is_an_error(tmp_path):
    p = tmp_path / "tuned_params.json"
    p.write_text(json.dumps({k: v for k, v in TUNED.items() if k != "leak_threshold"}))
    with pytest.raises(ValueError, match="leak_threshold"):
        params.load(p)


def test_nothing_else_names_the_tuned_file():
    root = Path(paths.ROOT)
    named = [f for d in ("bench", "tab", "evalkit") for f in (root / d).rglob("*.py")
             if '"tuned_params.json"' in f.read_text(encoding="utf-8")]
    assert [f.name for f in named] == ["paths.py"]


def test_studies_are_saved_as_they_finish(tmp_path):
    calls = []

    def good():
        calls.append("good")
        return {"statement": "done", "x": np.float64(1.5)}

    def bad():
        calls.append("bad")
        raise RuntimeError("boom")

    out, failed = grid.run_studies({"good": good, "bad": bad}, tmp_path, fingerprint="a")
    assert out["good"]["x"] == 1.5 and "boom" in failed["bad"]
    grid.run_studies({"good": good, "bad": bad}, tmp_path, fingerprint="a")
    assert calls == ["good", "bad", "bad"]  # the finished study is not recomputed
    grid.run_studies({"good": good}, tmp_path, fingerprint="b")
    assert calls[-1] == "good"  # different inputs: recomputed


def test_optimism_gap_interval_counts_noise_on_both_sides():
    from evalkit.stats import bootstrap_diff_ci

    a, b = np.array([0.5, 0.5, 0.5, 0.5]), np.array([0.0, 0.2, 0.4, 0.6])
    m, lo, hi = bootstrap_diff_ci(a, b)
    assert m == pytest.approx(0.2)
    assert lo < 0.05 and hi > 0.35  # b alone varies by +/- 0.3 around its mean
    assert bootstrap_diff_ci(a, b) == (m, lo, hi)  # fixed seed


def test_time_study_goes_through_the_runner(tmp_path):
    from bench import time_study

    out = time_study.run(grid.GridSpec(6.0, 1, mem_limit_gb=4.0), tmp_path / "runs", include_electricity=False, n=400)
    syn = out["synthetic_drift"]
    assert len(syn["skill_random"]) == len(syn["skill_forward"]) == 5
    assert syn["optimism_gap"]["estimate"] > 0.2  # the drift is planted, so random folds must look better
    recs = sorted((tmp_path / "runs").rglob("record.json"))
    assert len(recs) == 10
    assert {json.loads(r.read_text())["system"] for r in recs} == {"tab", "tab_time"}
