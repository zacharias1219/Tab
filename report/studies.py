"""One readable block per study. The raw numbers stay in results.json, linked from the page header."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from report.markup import Raw, details, esc, interval, num, pct, signed, table


def _controller(v: dict[str, Any]) -> str:
    rows = [
        [
            r["dataset"],
            pct(r["compute_saved"]),
            signed(r["score_change"], 4),
            ", ".join(str(s or "none") for s in r.get("stop_reasons", [])),
        ]
        for r in v.get("rows", [])
    ]
    return table(["dataset", "compute saved", "skill change", "stop reason per fold"], rows)


def _leak(v: dict[str, Any]) -> str:
    recall = [
        [
            r["type"],
            r["severity"],
            r["n"],
            r["recall"],
            f"{num(r['ci_low'], 2)} to {num(r['ci_high'], 2)}",
            "yes" if r.get("simple_set") else "",
        ]
        for r in v.get("recall", [])
    ]
    out = str(table(["type", "variant", "cases", "recall", "95% interval", "simple set"], recall))
    review = [
        [m["dataset"], f.get("column") or "(rows)", f["type"], f["score"]]
        for m in v.get("manual_review", [])
        for f in m["flags"]
    ]
    if review:
        out += details(
            f"{len(review)} flags on the unmodified datasets, for manual review",
            table(["dataset", "column", "type", "score"], review),
        )
    return out


def _time(v: dict[str, Any]) -> str:
    rows = []
    for key, label in (("synthetic_drift", "Synthetic drift"), ("electricity", "electricity")):
        s = v.get(key)
        if s:
            rows.append(
                [
                    label,
                    sum(s["skill_random"]) / len(s["skill_random"]),
                    sum(s["skill_forward"]) / len(s["skill_forward"]),
                    signed(s["optimism_gap"]["estimate"]),
                    interval(s["optimism_gap"]),
                ]
            )
    return table(["data", "random folds", "forward chaining", "optimism gap", "95% interval"], rows)


def _stacking(v: dict[str, Any]) -> str:
    c = v["comparison"]
    return table(
        ["datasets", "mean skill difference", "95% interval", "better / tied / worse"],
        [
            [
                c["n_datasets"],
                signed(c["mean_diff"], 4),
                interval(c, 4),
                f"{c['wins']} / {c['ties']} / {c['losses']}",
            ]
        ],
    )


def _memory(v: dict[str, Any]) -> str:
    return (
        f"<p>Peak {num(v['max_peak_rss_gb'], 2)} GB on {esc(v['dataset'])}, limit {num(float(v['limit_gb']), 0)} GB: "
        f"{'pass' if v['passes'] else 'FAIL'}.</p>"
    )


BLOCKS: list[tuple[str, str, Callable[[dict[str, Any]], str] | None]] = [
    ("controller_study", "Does stopping early save compute?", _controller),
    ("leak_study", "How often does the leak detector catch a planted leak?", _leak),
    ("time_study", "How much do random folds flatter time-ordered data?", _time),
    ("stacking_ablation", "Does stacking help?", _stacking),
    ("floor_check", "Did tuning pay?", None),
    ("memory", "Memory (NFR-3)", _memory),
]


def study_blocks(analyses: dict[str, Any]) -> Raw:
    out = []
    for key, title, body in BLOCKS:
        v = analyses.get(key)
        if not v:
            continue
        out.append(f"<h3>{esc(title)}</h3>")
        if v.get("statement"):
            out.append(f"<p>{esc(v['statement'])}</p>")
        if body:
            out.append(body(v))
    return Raw("".join(out))
