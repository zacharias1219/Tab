# Draft of amendment 1 (not in force)

This is a proposal. `PREREG.md` is protected, so nothing here counts until you append the text below to
its "Amendments" section and commit it. Do that **before the first benchmark result**: afterwards it
would have to be labelled as a change made with results in sight. Delete this file once you have decided.

No benchmark has been run and no dataset from the frozen list has been scored. The points below settle
contradictions and gaps found when the code was reviewed against the registration.

---

### Amendment 1, 2026-12-25 (before any result)

1. **Floors and the kill rule (section 3).** The section says that the floors "run to completion" and
   also "Kill at 1.5 x ceiling" for every system. The first is meant: `prior`, `logreg` and `hgb_default`
   run to completion, with a 3,600 s cap that only catches a hung process. Tab, FLAML and AutoGluon are
   killed at 1.5 x the ceiling. Reason: killing a slow floor would score it 0 and flatter Tab.
2. **Equal search time (section 3).** Every system gets the same reserve for predicting and writing
   files: 0.5 s plus 3% of the ceiling, taken off the time it may spend fitting.
3. **How the development pool sets the parameters (section 5).** `bench/tune_dev.py` replays Tab runs
   with the controller off and picks, from W in {4, 6, 8, 12, 16} and delta in {0.0001, 0.0005, 0.001,
   0.002, 0.005}, the pair that saves the most compute while the best inner log loss rises by at most
   0.2% on average (ties go to the larger W). The leak threshold is the lowest of {0.5, 0.6, 0.7, 0.8,
   0.85, 0.9, 0.95} that flags at most 2% of the original development columns. Calibration stays on if
   mean cross-fitted ECE does not get worse.
4. **Time-aware study (section 8).** Tab never uses the time column as a feature, in either arm, so the
   gap comes from the split alone. The interval resamples both arms, because the forward-chaining
   scores vary too.
5. **When a headline is a claim (section 1).** Only with all 20 datasets, all 5 folds, FLAML, AutoGluon
   and both floors, tuned parameters, and the frozen list. Otherwise the page lists what is missing.
6. **Repeating a run (section 4).** A run may be repeated only for a cause outside the system, such as the
   machine sleeping. `bench.cli redo` keeps the first run, and the results list it with the reason.
7. **Reading the per-dataset verdicts (section 1).** With 5 folds, the registered percentile bootstrap
   calls a difference where there is none in about 1 of 6 datasets (simulated: 16.7%). The method stays;
   the page states this next to the verdicts. The headline over 20 datasets errs in about 7%.
