"""`make verify`: does results.json say what the runs on disk say? (threat model: result tampering)

Three checks. Every run in the file equals its record, its predictions still have the recorded hash,
and scoring them again gives the recorded scores. Then the analyses, the headline and the studies
that follow from runs are computed again and compared with the file."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from bench import ablation, controller_study, datasets, params, paths, runner
from bench import assemble as asm
from bench.grid import to_jsonable
from evalkit.schema import validate


def differences(want: Any, got: Any, where: str) -> list[str]:
    """Readable list of the places where two JSON values differ. Floats may differ by rounding."""
    if isinstance(want, dict) and isinstance(got, dict):
        out = [f"{where}/{k}: only on one side" for k in sorted(want.keys() ^ got.keys())]
        for k in sorted(want.keys() & got.keys()):
            out += differences(want[k], got[k], f"{where}/{k}")
        return out
    if isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            return [f"{where}: {len(got)} entries, expected {len(want)}"]
        return [p for i in range(len(want)) for p in differences(want[i], got[i], f"{where}/{i}")]
    number = (int, float)
    if isinstance(want, number) and isinstance(got, number) and not isinstance(want, bool):
        same = math.isclose(want, got, rel_tol=1e-9, abs_tol=1e-12)
    else:
        same = want == got
    return [] if same else [f"{where}: {got!r}, expected {want!r}"]


def _split(dataset: str, fold: int) -> datasets.SplitPaths:
    """The split a run was scored on; rebuilt from the dataset if the cache is gone."""
    sp = datasets.SplitPaths(
        dataset,
        fold,
        paths.safe_join(paths.SPLITS, dataset, f"f{fold}"),
        paths.safe_join(paths.LABELS, dataset, f"f{fold}"),
        0,
    )
    if (sp.split_dir / "train.parquet").exists() and (sp.label_dir / "test_y.json").exists():
        return sp
    return datasets.write_split(datasets.load(dataset), fold, paths.SPLITS, paths.LABELS)


def _rescore(rec: dict[str, Any], runs_root: Path) -> list[str]:
    """Problems with the saved predictions behind one record."""
    if rec["status"] != "ok":
        return []
    rd = runner.run_dir(runs_root, rec["system"], rec["dataset"], rec["fold"], rec["seed"])
    if not (rd / "proba.npy").exists():
        return [f"{rec['run_id']}: proba.npy missing"]
    if runner.file_sha(rd / "proba.npy") != rec["proba_sha256"]:
        return [f"{rec['run_id']}: proba.npy hash mismatch"]
    meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    try:
        scores = runner.score_run(rd, meta["classes"], _split(rec["dataset"], rec["fold"]))
    except Exception as e:
        return [f"{rec['run_id']}: cannot be scored again: {type(e).__name__}: {e}"]
    return differences(scores, rec["scores"], f"{rec['run_id']}: scores")


def _records(root: Path) -> list[dict[str, Any]]:
    files = sorted(Path(root).glob("*/*/f*_s*/record.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def _studies(doc: dict[str, Any], runs_root: Path) -> list[str]:
    """Score every study run again, and recompute the studies that are summaries of runs."""
    problems: list[str] = []
    main = {(r["system"], r["dataset"]) for r in doc["runs"]}
    study_arms = [r for r in _records(runs_root) if (r["system"], r["dataset"]) not in main]
    problems += [p for r in study_arms for p in _rescore(r, runs_root)]
    controller_root = paths.sibling(runs_root, "controller")
    controller_runs = _records(controller_root)
    problems += [p for r in controller_runs for p in _rescore(r, controller_root)]
    time_root = paths.sibling(runs_root, "time")
    problems += [p for r in _records(time_root) for p in _rescore(r, time_root)]

    recomputed = {
        "stacking_ablation": lambda: ablation.summarize(
            [r for r in _records(runs_root) if r["system"] in {"tab", "tab_nostack"}]
        ),
        "controller_study": lambda: controller_study.summarize(
            controller_runs, margin=params.load().margin
        ),
    }
    for name, compute in recomputed.items():
        if name in doc["analyses"]:
            want = json.loads(json.dumps(compute(), default=to_jsonable))
            problems += differences(want, doc["analyses"][name], name)
    return problems


def verify(results_path: Path, runs_root: Path | None = None) -> list[str]:
    doc = json.loads(Path(results_path).read_text(encoding="utf-8"))
    validate(doc, "results")
    cfg = doc["config"]
    runs_root = Path(runs_root or paths.runs_for(cfg["mode"]))
    seed = doc["runs"][0]["seed"]
    try:
        records = asm.collect(
            runs_root, cfg["systems"], cfg["datasets"], cfg["folds"], seed, allow_missing=False
        )
    except ValueError as e:
        return [str(e)]
    problems = differences(records, doc["runs"], "runs")
    problems += [p for r in records for p in _rescore(r, runs_root)]

    analyses, headline = asm.analyses(records, blockers=asm.claim_blockers(cfg))
    analyses = json.loads(json.dumps(analyses, default=to_jsonable))
    claimed = {k: v for k, v in doc["analyses"].items() if k in analyses}
    problems += differences(analyses, claimed, "analyses")
    problems += differences(headline, doc["headline"], "headline")
    again = [r for r in runner.redone(runs_root) if r["run_id"] in {x["run_id"] for x in records}]
    problems += differences(again, doc["analyses"].get("redone_runs", []), "redone_runs")
    return problems + _studies(doc, runs_root)
