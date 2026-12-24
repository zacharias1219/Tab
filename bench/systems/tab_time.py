"""Tab told which column is time, so its inner folds are forward-chaining (time-aware study)."""

from bench.datasets import TIME_COL
from bench.systems._common import run_system
from bench.systems.tab import make_fit_predict
from tab import __version__

if __name__ == "__main__":
    run_system("tab_time", __version__, make_fit_predict(time_col=TIME_COL))
