"""PREREG section 10: the guardrails are computed as registered."""

import pytest

from bench import assemble as asm


def _rec(system, dataset, fold=0, skill=0.5, ratio=0.9, status="ok", rss=1.0):
    ok = status == "ok"
    return {
        "run_id": f"{system}__{dataset}__f{fold}__s0", "system": system, "dataset": dataset, "fold": fold,
        "status": status, "error": None if ok else "boom", "actual_wall_s": 60.0 * ratio, "budget_ratio": ratio,
        "within_nfr1": ratio <= 1.10, "peak_rss_gb_tree": rss,
        "scores": {"skill": skill, "auc": None, "log_loss": 1 - skill} if ok else None,
    }


@pytest.mark.parametrize("overruns, passes", [(5, True), (6, False)])
def test_time_guardrail_needs_95_percent_of_runs(overruns, passes):
    runs = [_rec("tab", f"d{i}", ratio=1.2 if i < overruns else 1.0) for i in range(100)]
    nfr1 = asm.analyses(runs)[0]["nfr1"]
    assert nfr1["passes"] is passes
    assert len(nfr1["overruns"]) == overruns


@pytest.mark.parametrize("gain, passes", [(0.05, True), (0.0, False), (-0.05, False)])
def test_floor_check_needs_an_interval_above_zero(gain, passes):
    runs = []
    for i in range(12):
        runs += [_rec("hgb_default", f"d{i}", skill=0.4), _rec("tab", f"d{i}", skill=0.4 + gain + 0.01 * (-1) ** i)]
    floor = asm.analyses(runs)[0]["floor_check"]
    assert floor["passes"] is passes
    assert ("did not pay" in floor["statement"]) is not passes


def test_a_failed_run_counts_as_the_class_prior():
    runs = [_rec("tab", "a", status="timeout"), _rec("tab", "a", fold=1, skill=0.6)]
    row = asm.analyses(runs)[0]["per_dataset"][0]
    assert row["mean_skill"] == pytest.approx(0.3)
    assert row["failures"] == ["timeout"]


def test_memory_guardrail_names_the_worst_run():
    runs = [_rec("tab", "small"), _rec("tab", "big", rss=9.0), _rec("flaml", "big", rss=12.0)]
    mem = asm.analyses(runs)[0]["memory"]
    assert (mem["dataset"], mem["passes"]) == ("big", False)
