"""Tab under the harness: time mode with the controller on (the default system)."""

from bench import params
from bench.systems._common import run_system
from tab import Tab, __version__


def make_fit_predict(
    controller_on: bool = True, stacking: bool = True, time_col: str | None = None
):
    def fit_predict(train, y, test, ctx):
        t = params.load()
        m = Tab(
            ceiling_s=ctx.remaining_s(),
            seed=ctx.seed,
            n_jobs=ctx.cpus,
            controller=t.controller(controller_on),
            stacking=stacking,
            calibrate=t.calibrate,
            leak_threshold=t.leak_threshold,
            time_col=time_col,
        )
        m.fit(train, y)
        m.write_leaderboard(ctx.out / "leaderboard.json")
        p = m.predict_proba(test)
        r = m.report_
        log = {
            "stop_reason": r.stop_reason,
            "n_trials": r.n_trials,
            "extra": {
                "chosen": r.chosen,
                "refit_mode": r.refit_mode,
                "calibrated": r.calibrated,
                "ece_before": r.ece_before,
                "ece_after": r.ece_after,
                "fit_wall_s": r.actual_wall_s,
                "n_failed_trials": r.n_failed_trials,
                "leak_flags": r.leak_flags,
                "provisional_params": t.provisional,
                "history": r.history,
            },
        }
        return p, [str(c) for c in m.classes_], log

    return fit_predict


if __name__ == "__main__":
    run_system("tab", __version__, make_fit_predict(True, True))
