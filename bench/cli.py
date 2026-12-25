"""One entry point for every pipeline (Makefile targets are thin wrappers; works on native Windows).

python -m bench.cli skeleton            walking skeleton (fixture or --dataset credit-g)
python -m bench.cli repro               US-13 smoke repro, checked against ci/smoke_reference.json
python -m bench.cli repro-full          frozen tier 1 x 5 folds, every system, plus studies
python -m bench.cli verify              recompute every score from runs/ and compare
python -m bench.cli freeze              lock bench/selected_datasets.json (HF-2)
python -m bench.cli page --results F    build the static page
python -m bench.cli redo ...            set one finished run aside, with a published reason
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from bench import assemble as asm
from bench import datasets, params, paths, runner
from bench.grid import GridSpec, log, run_grid, run_studies
from report.build import build_page

SMOKE_DATASETS = ["fixture_binary", "fixture_multiclass"]
SMOKE_SYSTEMS = ["prior", "logreg", "tab"]
SMOKE_BUDGET = 20.0
SMOKE_REFERENCE = paths.ROOT / "ci" / "smoke_reference.json"
FULL_SYSTEMS = ["tab", "flaml", "autogluon", "hgb_default", "logreg", "prior"]
FULL_BUDGET = 60.0


def check_reference(doc: dict, ref_path: Path = SMOKE_REFERENCE) -> list[str]:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    problems = []
    for r in doc["runs"]:
        key = f"{r['system']}/{r['dataset']}"
        if key not in ref["skill_intervals"]:
            problems.append(f"{key}: no reference interval")
            continue
        lo, hi = ref["skill_intervals"][key]
        if r["status"] != "ok":
            problems.append(f"{key}: status {r['status']} ({r['error']})")
        elif not lo <= r["scores"]["skill"] <= hi:
            problems.append(
                f"{key}: skill {r['scores']['skill']:.4f} outside reference [{lo}, {hi}]"
            )
    return problems


def cmd_skeleton(a) -> int:
    runs_root = Path(a.runs or paths.runs_for("skeleton"))
    dset = a.dataset
    run_grid(["prior", "logreg"], [dset], [0], GridSpec(a.budget, a.cpus), runs_root)
    out = paths.RESULTS / "skeleton" / "results.json"
    doc = asm.assemble(
        runs_root, out, "skeleton", a.budget, ["prior", "logreg"], [dset], [0], cpus=a.cpus
    )
    build_page(doc, paths.ROOT / "report" / "site" / "skeleton")
    log(f"skeleton ok: {out}")
    return 0


def cmd_repro(a) -> int:
    t0 = time.perf_counter()
    runs_root = Path(a.runs or paths.runs_for("smoke"))
    run_grid(SMOKE_SYSTEMS, SMOKE_DATASETS, [0], GridSpec(SMOKE_BUDGET, a.cpus), runs_root)
    out = paths.RESULTS / "smoke" / "results.json"
    doc = asm.assemble(
        runs_root, out, "smoke", SMOKE_BUDGET, SMOKE_SYSTEMS, SMOKE_DATASETS, [0], cpus=a.cpus
    )
    build_page(doc, paths.ROOT / "report" / "site" / "smoke")
    problems = check_reference(doc)
    took = time.perf_counter() - t0
    log(f"smoke repro took {took:.0f} s (NFR-7 limit 900 s)")
    if took > 900:
        problems.append(f"NFR-7: smoke repro took {took:.0f} s > 900 s")
    for p in problems:
        log(f"FAIL {p}")
    if problems:
        return 1
    log("smoke repro PASSED: every score inside its committed reference interval")
    return 0


def _study_inputs(study: str, runs_root: Path, tuned: params.Tuned, spec: GridSpec) -> str:
    """Changes whenever anything the study was computed from changes, its run records included."""
    root = {
        "stacking_ablation": runs_root,
        "controller_study": paths.sibling(runs_root, "controller"),
        "time_study": paths.sibling(runs_root, "time"),
    }.get(study)
    h = hashlib.sha256(f"{asm.dataset_list_sha()} {tuned} {spec}".encode())
    h.update(runner.setup_sha("tab", runner.SYSTEMS["tab"]).encode())
    for f in sorted(root.glob("*/*/*/record.json")) if root else []:
        h.update(f.relative_to(root).as_posix().encode() + f.read_bytes())
    return h.hexdigest()


def cmd_redo(a) -> int:
    root = Path(a.runs or paths.runs_for("full"))
    kept = runner.redo(root, a.system, a.dataset, a.fold, 0, a.reason)
    log(f"set aside as {kept}; the next repro-full measures it again and publishes the reason")
    return 0


def cmd_full(a) -> int:
    from bench import ablation, controller_study, leak_study, time_study

    if not datasets.check_frozen():
        log(
            "refusing: bench/selected_datasets.json is not frozen (run `python -m bench.cli freeze` after pasting the list)"
        )
        return 2
    tuned = params.load()
    if tuned.provisional and not a.provisional:
        log(
            "refusing: prereg/tuned_params.json missing. Run `python -m bench.tune_dev` and commit it first, or pass --provisional"
        )
        return 2
    sel = datasets.selected_list()
    tier1 = [e["name"] for e in sel["tier1"]]
    tier2 = [e["name"] for e in sel["tier2"]]
    folds = sel.get("folds", [0, 1, 2, 3, 4])
    systems = a.systems.split(",") if a.systems else FULL_SYSTEMS
    runs_root = Path(a.runs or paths.runs_for("full"))
    spec = GridSpec(FULL_BUDGET, a.cpus, mem_limit_gb=a.mem_limit_gb)
    long = replace(spec, budget_s=controller_study.BUDGET)

    # Fail in the first minutes, not after ten hours: every dataset is downloaded and parsed up front.
    log("checking that every dataset loads")
    needed = tier1 if a.skip_studies else [*tier1, *tier2, "electricity"]
    broken = datasets.preload(needed)
    if broken:
        for b in broken:
            log(f"FAIL {b}")
        return 1

    run_grid(systems, tier1, folds, spec, runs_root)
    studies: dict = {}
    if not a.skip_studies:
        studies, failed = run_studies(
            {
                "leak_study": lambda: leak_study.run(tier1, threshold=tuned.leak_threshold),
                "stacking_ablation": lambda: ablation.run(tier1, folds, spec, runs_root),
                "controller_study": lambda: controller_study.run(
                    tier2, folds, long, paths.sibling(runs_root, "controller")
                ),
                "time_study": lambda: time_study.run(spec, paths.sibling(runs_root, "time")),
            },
            paths.sibling(runs_root, "studies"),
            fingerprint=lambda study: _study_inputs(study, runs_root, tuned, spec),
        )
        if failed:
            log("not assembled: " + "; ".join(f"{k}: {v}" for k, v in failed.items()))
            log("every finished run and study is saved; fix the cause and rerun the same command")
            return 1
    out = paths.RESULTS / "full" / "results.json"
    doc = asm.assemble(
        runs_root, out, "full", FULL_BUDGET, systems, tier1, folds, cpus=a.cpus, studies=studies
    )
    if not a.skip_studies:
        build_page(doc, paths.ROOT / "report" / "site" / "full")
    log(f"full benchmark assembled: {out}")
    return 0


def cmd_verify(a) -> int:
    from bench.verify import verify

    problems = verify(Path(a.results), Path(a.runs) if a.runs else None)
    for p in problems:
        log(f"FAIL {p}")
    log("verify PASSED" if not problems else f"verify FAILED ({len(problems)} problems)")
    return 1 if problems else 0


def cmd_freeze(a) -> int:
    if paths.SELECTED_SHA.exists():
        log("already frozen; changing the list after freeze violates HF-2")
        return 2
    sel = datasets.selected_list(paths.SELECTED)
    problems = datasets.selection_problems(sel)
    if problems:
        for p in problems:
            log(f"refusing: {p}")
        return 2
    sel["status"] = "frozen"
    # newline="\n": the hash must be of the bytes Git commits, also when frozen on Windows
    paths.SELECTED.write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8", newline="\n")
    sha = datasets.file_sha256(paths.SELECTED)
    paths.SELECTED_SHA.write_text(sha + "\n", encoding="utf-8", newline="\n")
    log(f"frozen: {sha} — commit both files now")
    return 0


def cmd_page(a) -> int:
    doc = json.loads(Path(a.results).read_text(encoding="utf-8"))
    build_page(doc, Path(a.out))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bench.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("skeleton", "repro", "repro-full", "verify", "freeze", "page", "redo"):
        p = sub.add_parser(name)
        p.add_argument("--runs", help="folder for run records (default: runs/<mode>)")
        p.add_argument("--cpus", type=int, default=1)
        if name == "skeleton":
            p.add_argument("--dataset", default="fixture_binary")
            p.add_argument("--budget", type=float, default=20.0)
        if name == "repro-full":
            p.add_argument("--systems", default="")
            p.add_argument("--provisional", action="store_true")
            p.add_argument("--skip-studies", action="store_true")
            p.add_argument("--mem-limit-gb", type=float, default=12.0)
        if name == "redo":
            p.add_argument("--system", required=True)
            p.add_argument("--dataset", required=True)
            p.add_argument("--fold", type=int, required=True)
            p.add_argument("--reason", required=True, help="published with the results")
        if name in ("verify", "page"):
            p.add_argument("--results", required=True)
        if name == "page":
            p.add_argument("--out", default=str(paths.ROOT / "report" / "site"))
    a = ap.parse_args(argv)
    fn = {
        "skeleton": cmd_skeleton,
        "repro": cmd_repro,
        "repro-full": cmd_full,
        "verify": cmd_verify,
        "freeze": cmd_freeze,
        "page": cmd_page,
        "redo": cmd_redo,
    }[a.cmd]
    return fn(a)


if __name__ == "__main__":
    sys.exit(main())
