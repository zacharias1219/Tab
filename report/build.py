"""Build the static results page from results.json (ADR-005, US-14).

Fails with MissingSectionData if any publish-standard section has no data. No network, no JS
framework: one HTML file plus a copy of the validated results.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from evalkit.schema import validate
from report.charts import diagram, forest, label, scatter
from report.markup import Raw, details, esc, interval, md, num, signed, table
from report.studies import study_blocks

HERE = Path(__file__).resolve().parent
CONTENT = HERE / "content"
REPO_URL = "https://github.com/zacharias1219/Tab"

REQUIRED_SECTIONS = [
    "headline",
    "architecture",
    "tradeoffs",
    "benchmark",
    "losses",
    "failure-cases",
    "cost",
    "when-not-to-use",
    "repro",
]
FULL_MODE_STUDIES = ["leak_study", "controller_study", "time_study", "stacking_ablation"]
NAV = [
    ("headline", "Headline"),
    ("benchmark", "Benchmark"),
    ("losses", "Losses"),
    ("cost", "Cost and studies"),
    ("when-not-to-use", "When not to use"),
    ("repro", "Reproduce"),
]


class MissingSectionData(ValueError):
    pass


def _content(name: str) -> str:
    p = CONTENT / f"{name}.md"
    if not p.exists() or not p.read_text(encoding="utf-8").strip():
        raise MissingSectionData(f"section content {p.name} is missing or empty")
    return md(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------
def check_sections(doc: dict[str, Any]) -> None:
    if not doc["headline"].get("statement"):
        raise MissingSectionData("headline: no statement")
    if not doc["runs"]:
        raise MissingSectionData("benchmark: no runs")
    an = doc["analyses"]
    if not an.get("per_dataset"):
        raise MissingSectionData("losses: analyses.per_dataset is empty")
    if not an.get("cost"):
        raise MissingSectionData("cost: analyses.cost is empty")
    for name in ("architecture", "tradeoffs", "failure_modes", "when_not_to_use", "repro"):
        _content(name)
    if doc["config"]["mode"] == "full":
        for s in FULL_MODE_STUDIES:
            if not an.get(s):
                raise MissingSectionData(f"full mode needs analyses.{s}")


def _skill_matrix(per: list[dict[str, Any]], primary: str) -> Raw:
    """Mean skill, one row per dataset and one column per system, best in bold."""
    systems = sorted({r["system"] for r in per}, key=lambda s: (s != primary, s))
    skill = {(r["dataset"], r["system"]): r.get("mean_skill") for r in per}
    rows: list[list[Any]] = []
    for d in sorted({r["dataset"] for r in per}):
        vals = [skill.get((d, s)) for s in systems]
        best = max((round(v, 3) for v in vals if v is not None), default=None)
        rows.append(
            [d]
            + [
                Raw(f"<strong>{num(v)}</strong>") if v is not None and round(v, 3) == best else v
                for v in vals
            ]
        )
    return table(["dataset", *(label(s) for s in systems)], rows, "matrix")


def _losses(per: list[dict[str, Any]], primary: str) -> str:
    vs = [(r, r["vs_primary"]) for r in per if r.get("vs_primary")]
    if not vs:
        return "<p>No other system was compared in this run.</p>"
    if all(v["verdict"] == "insufficient" for _, v in vs):
        return (
            "<p>This run has one fold per dataset, which cannot carry a per-dataset verdict, so the headline "
            "counts every dataset as tied. The skill table above shows the raw differences.</p>"
        )
    order = {"loss": 0, "tie": 1}
    rows = sorted(
        ((r, v) for r, v in vs if v["verdict"] in order),
        key=lambda rv: (order[rv[1]["verdict"]], rv[1]["mean_diff"]),
    )
    if not rows:
        return f"<p>None: {esc(label(primary))} is better on every dataset and against every system in this run.</p>"
    n_loss = sum(v["verdict"] == "loss" for _, v in rows)
    return (
        f"<p>{n_loss} losses and {len(rows) - n_loss} ties out of {len(vs)} comparisons, worst first.</p>"
        + table(
            ["dataset", "against", "verdict", "mean skill difference", "95% interval"],
            [
                [
                    r["dataset"],
                    label(r["system"]),
                    v["verdict"],
                    signed(v["mean_diff"]),
                    interval(v),
                ]
                for r, v in rows
            ],
        )
    )


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _verdict_sentence(head: dict[str, Any]) -> str:
    """The statement in plain words. It restates evalkit's verdicts and decides nothing itself (HF-4)."""
    parts = []
    for verdict, verb in (("win", "beats"), ("tie", "ties"), ("loss", "loses to")):
        names = [label(c["baseline"]) for c in head["comparisons"] if c["verdict"] == verdict]
        if names:
            parts.append(f"{verb} {_join(names)}")
    if not parts:
        return ""
    who = label(head["system"])
    if head["is_claim"]:
        return f"{who} {_join(parts)}."
    return f"Too few datasets for a claim. In this run {who} {_join(parts)}."


def _notices(cfg: dict[str, Any]) -> str:
    out = ""
    if cfg["mode"] != "full":
        out += (
            f"<p class='notice'><strong>This is a {esc(cfg['mode'])} run, not the benchmark.</strong> It uses "
            f"{len(cfg['datasets'])} small dataset(s) to prove the pipeline works end to end. "
            "The pre-registered benchmark has not been published yet.</p>"
        )
    if cfg.get("provisional_params"):
        out += (
            "<p class='notice'>Tuned parameters are provisional (prereg/tuned_params.json is not committed yet), "
            "so these numbers are not pre-registered results.</p>"
        )
    return out


def render(doc: dict[str, Any]) -> str:
    an, head, hw, cfg = doc["analyses"], doc["headline"], doc["hardware"], doc["config"]
    per = sorted(an["per_dataset"], key=lambda r: (r["dataset"], r["system"]))
    primary = head["system"]
    badge = (
        "<span class='badge claim'>claim</span>"
        if head["is_claim"]
        else "<span class='badge'>not yet a claim</span>"
    )
    comparisons = table(
        [
            "baseline",
            "datasets",
            "mean skill difference",
            "95% interval",
            "verdict",
            "better / tied / worse",
            "AUC difference (secondary)",
        ],
        [
            [
                label(c["baseline"]),
                c["n_datasets"],
                signed(c["mean_diff"]),
                interval(c),
                c["verdict"],
                f"{c['wins']} / {c['ties']} / {c['losses']}",
                signed((c.get("secondary") or {}).get("auc_mean_diff")),
            ]
            for c in head["comparisons"]
        ],
    )
    every_value = table(
        [
            "dataset",
            "system",
            "folds",
            "skill",
            "log loss",
            "AUC",
            "median s",
            "peak GB",
            "failures",
        ],
        [
            [
                r["dataset"],
                label(r["system"]),
                r.get("n_folds"),
                r.get("mean_skill"),
                r.get("mean_log_loss"),
                r.get("mean_auc"),
                r.get("median_actual_s"),
                r.get("max_peak_rss_gb"),
                ", ".join(r.get("failures") or []) or "–",
            ]
            for r in per
        ],
    )
    failed = [
        [r["run_id"], r["status"], (r["error"] or "")[:160], r["actual_wall_s"]]
        for r in doc["runs"]
        if r["status"] != "ok"
    ]
    cost = table(
        [
            "system",
            "runs",
            "median s",
            "p95 s",
            "median s / ceiling",
            "max peak GB (tree)",
            "failed",
        ],
        [
            [
                c.get(k)
                for k in (
                    "system",
                    "n_runs",
                    "median_actual_s",
                    "p95_actual_s",
                    "median_budget_ratio",
                    "max_peak_rss_gb",
                    "n_failed",
                )
            ]
            for c in an["cost"]
        ],
    )
    nfr1 = an["nfr1"]
    verdict = "n/a" if nfr1["passes"] is None else "pass" if nfr1["passes"] else "FAIL"
    over = "".join(
        f"<li>{esc(o['run_id'])}: {o['budget_ratio']:.2f} × ceiling</li>" for o in nfr1["overruns"]
    )
    versions = ", ".join(f"{k} {v}" for k, v in doc["versions"].items())
    nav = "".join(f"<a href='#{sid}'>{label}</a>" for sid, label in NAV)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tab Results</title>
<meta name="description" content="Tab: a small tabular AutoML system measured honestly, losses included.">
<style>{CSS}</style></head>
<body><main>
<header><h1>Tab results</h1>
<p class="tagline">A small AutoML system for tables, measured honestly: every number here can be regenerated, and the losses are shown.</p>
<p class="meta">Built {esc(doc["created_utc"])} from commit <code>{esc(doc["git_sha"][:12])}</code>.
<a href="results.json">Raw results</a> · <a href="{REPO_URL}">Source code</a> · <a href="{REPO_URL}/blob/main/prereg/PREREG.md">Pre-registration</a></p>
{_notices(cfg)}<nav aria-label="Sections">{nav}</nav></header>

<section id="headline"><h2>Headline {badge}</h2>
<p class="lede">{esc(_verdict_sentence(head))}</p>
{forest(head["comparisons"], primary)}
<p class="muted">{esc(head["statement"])}</p>
<p class="muted">Skill score is 1 − (model log loss ÷ log loss of always predicting the class frequencies): 0 is no better than guessing, 1 is perfect. AUC is context only and cannot change a verdict.</p>
{comparisons if head["comparisons"] else "<p class='muted'>No baselines compared in this run.</p>"}
</section>

<section id="architecture"><h2>Problem and architecture</h2>{diagram()}{_content("architecture")}</section>

<section id="tradeoffs"><h2>Design tradeoffs</h2>{_content("tradeoffs")}</section>

<section id="benchmark"><h2>Benchmark</h2>
<p>Every system runs as its own process with the same ceiling (<strong>{cfg["budget_s"]:g} s</strong>), the same CPU count
({esc(cfg.get("n_cpus", "–"))}) and the same folds ({esc(", ".join(str(f) for f in cfg["folds"]))}), on {len(cfg["datasets"])} dataset(s).
The runner measures time and memory, and evalkit scores the saved probabilities. Failed runs stay in the table and count as skill 0.</p>
{scatter(per)}
<h3>Mean skill by dataset (best in bold)</h3>
{_skill_matrix(per, primary)}
{details("Every value: log loss, AUC, seconds, memory, failures", every_value)}
<p class="muted">Hardware: {esc(hw["cpu_model"])}, {esc(hw["n_logical_cpus"])} logical CPUs, {esc(hw["ram_gb"])} GB RAM, {esc(hw["os"])}, Python {esc(hw["python"])}.
Versions: {esc(versions)}. Dataset list sha256 <code>{esc(doc["dataset_list_sha256"][:16])}…</code></p>
</section>

<section id="losses"><h2>Where Tab loses or ties</h2>{_losses(per, primary)}</section>

<section id="failure-cases"><h2>Failure cases</h2>{_content("failure_modes")}
<h3>Runs that failed in this benchmark</h3>
{table(["run", "status", "error", "actual s"], failed) if failed else "<p>None: every run produced valid predictions.</p>"}
</section>

<section id="cost"><h2>Cost and latency</h2>
<p>{esc(label(nfr1["system"]))} finished within 1.10 × the ceiling on {nfr1["n_within"]} of {nfr1["n_runs"]} runs (target 95%): {verdict}.</p>{f"<ul>{over}</ul>" if over else ""}
{cost}
{study_blocks(an)}
</section>

<section id="when-not-to-use"><h2>When not to use Tab</h2>{_content("when_not_to_use")}</section>

<section id="repro"><h2>Reproduce it</h2>{_content("repro")}</section>
</main></body></html>
"""


CSS = """
:root{color-scheme:light;--bg:#fcfcfb;--surface:#ffffff;--text:#0b0b0b;--text-2:#52514e;--muted:#6f6e69;--line:#e4e3df;
--accent:#2a78d6;--warn:#8a5a00;--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--neutral:#8a8984;--code:#f3f2ef}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#141413;--surface:#1a1a19;--text:#f0efec;
--text-2:#c3c2b7;--muted:#9d9c94;--line:#33332f;--accent:#3987e5;--warn:#e0b04a;--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--neutral:#8f8e86;--code:#232321}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#141413;--surface:#1a1a19;--text:#f0efec;--text-2:#c3c2b7;--muted:#9d9c94;--line:#33332f;
--accent:#3987e5;--warn:#e0b04a;--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--neutral:#8f8e86;--code:#232321}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 16px 64px}h1{font-size:2rem;margin:.2em 0}h2{font-size:1.35rem;margin:0 0 .6em}
h3{font-size:1.05rem;margin:1.4em 0 .4em}section{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:20px;margin:18px 0}
.tagline{font-size:1.1rem;color:var(--text-2);margin:.2em 0 .6em}.meta,.muted{color:var(--muted);font-size:.9rem}
.lede{font-size:1.25rem;font-weight:600;line-height:1.4;margin:.2em 0 .8em}.notice{border:1px solid var(--warn);border-radius:8px;padding:10px 14px;margin:10px 0}
nav{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:.92rem;margin:14px 0 0}section{scroll-margin-top:12px}
a{color:var(--accent)}code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.88em}
pre{background:var(--code);padding:12px;border-radius:8px;overflow-x:auto}pre code{padding:0;background:none}
.badge{display:inline-block;font-size:.75rem;font-weight:600;border:1px solid var(--line);border-radius:999px;padding:2px 10px;margin-left:8px;color:var(--text-2);vertical-align:middle}
.badge.claim{border-color:var(--accent);color:var(--accent)}
.table-wrap{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--text-2);font-weight:600}
figure{margin:16px 0}figcaption{color:var(--text-2);font-size:.9rem;margin-bottom:6px}svg{width:100%;height:auto;display:block}
.grid{stroke:var(--line);stroke-width:1}.grid.zero{stroke:var(--muted)}.tick,.axis-label{fill:var(--muted);font-size:11px}
.pt{stroke:var(--surface);stroke-width:2}.hit{fill:transparent;cursor:default}.hit:hover{fill:var(--text);fill-opacity:.08}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.85rem;color:var(--text-2);margin:4px 0 8px}.lg{display:inline-flex;align-items:center;gap:6px}.lg svg{width:14px;height:14px}
.plot{overflow-x:auto}.plot svg{min-width:620px}
.ci{stroke:var(--series-1);stroke-width:2;stroke-linecap:round}.row-label{fill:var(--text);font-size:13px}.row-value{fill:var(--text-2);font-size:12px;font-variant-numeric:tabular-nums}
.flow{list-style:none;display:grid;grid-template-columns:repeat(5,1fr);gap:28px;margin:4px 0 20px;padding:0}
.flow li{position:relative;border:1px solid var(--line);border-radius:8px;background:var(--bg);padding:12px;font-size:.85rem;line-height:1.4}
.flow strong{display:block;font-size:.95rem;margin-bottom:2px}.flow span{color:var(--text-2)}
.flow li:not(:last-child)::after{content:"→";position:absolute;right:-22px;top:calc(50% - .7em);color:var(--muted);font-size:1rem}
@media (max-width:760px){.flow{grid-template-columns:1fr;gap:26px}.flow li:not(:last-child)::after{content:"↓";right:auto;left:50%;top:auto;bottom:-25px}
section{padding:16px 14px}h1{font-size:1.7rem}}
ul{padding-left:1.2em}li{margin:.25em 0}.matrix td:not(:first-child),.matrix th:not(:first-child){text-align:right}
details{margin:12px 0}details summary{cursor:pointer;color:var(--text-2)}
"""


def build_page(doc: dict[str, Any], out_dir: Path) -> Path:
    validate(doc, "results")
    check_sections(doc)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(render(doc), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the static results page")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "site")
    a = ap.parse_args(argv)
    doc = json.loads(a.results.read_text(encoding="utf-8"))
    if a.out.exists():
        shutil.rmtree(a.out)
    build_page(doc, a.out)
    print(f"page written to {a.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
