"""Dataset loading and split writing (ARCHITECTURE section 5 step 1).

Sources: bundled fixtures (CI, no network) and OpenML tasks (cached, sha256-checked).
A split directory holds train.parquet (features + __y) and test_X.parquet only. Test labels go to
a separate label directory that is never passed to a system.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from bench import paths

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TARGET = "__y"
TIME_COL = "__time"  # name the time-aware study gives the time column
OPENML_API = "https://www.openml.org/api/v1/json"
SECTIONS = ("tier1", "tier2", "dev_pool", "extra")  # where `load` looks a name up, in this order
N_TIER1, N_TIER2, N_ELIGIBLE = 20, 8, 54  # PREREG sections 4 and 5: 20 + 8 drawn, 34 left over
FOLDS = [0, 1, 2, 3, 4]
RETRY_WAITS_S = (2.0, 5.0)  # between the three download tries
TIME_STUDY = "electricity"  # PREREG section 8


@dataclass
class Dataset:
    name: str
    task_id: int | None
    X: pd.DataFrame
    y: pd.Series
    classes: list[str]
    folds: list[tuple[np.ndarray, np.ndarray]]
    source: str


@dataclass
class SplitPaths:
    dataset: str
    fold: int
    split_dir: Path
    label_dir: Path
    n_test: int


# --------------------------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen(selected: Path = paths.SELECTED, sha_file: Path = paths.SELECTED_SHA) -> bool:
    """HF-2: the frozen list must hash to the committed value. Returns False if not frozen yet."""
    if not Path(sha_file).exists():
        return False
    want = Path(sha_file).read_text(encoding="utf-8").split()[0]
    got = file_sha256(Path(selected))
    if want != got:
        raise ValueError(f"HF-2: {selected} changed after freeze (sha256 {got} != {want})")
    return True


def selected_list(selected: Path = paths.SELECTED) -> dict[str, Any]:
    return json.loads(Path(selected).read_text(encoding="utf-8"))


def _is_id(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _repeated(values: list[Any]) -> list[Any]:
    return [v for v, n in Counter(values).items() if n > 1]


def _entry_problems(section: str, entries: list[Any]) -> list[str]:
    out = []
    for i, e in enumerate(entries, 1):
        if not (
            isinstance(e, dict) and isinstance(e.get("name"), str) and _is_id(e.get("task_id"))
        ):
            out.append(f"{section} entry {i} needs a name and a whole-number task_id, got {e!r}")
            continue
        try:
            paths.check_name(e["name"], "dataset name")
        except ValueError as err:
            out.append(f"{section} entry {i}: {err}")
        if e["name"].lower().startswith("fixture_"):
            out.append(f"{section} entry {i}: {e['name']!r} is the name of a bundled test table")
    return out


def selection_problems(sel: dict[str, Any]) -> list[str]:
    """Every reason why this dataset list must not be frozen (PREREG sections 4, 5 and 8)."""
    out = []
    lists = {k: sel.get(k) or [] for k in (*SECTIONS, "eligible")}
    for key, value in lists.items():
        if not isinstance(value, list):
            return [f"{key} must be a list"]
    eligible = lists["eligible"]
    for key, noun, want in (
        ("tier1", "tasks", N_TIER1),
        ("tier2", "tasks", N_TIER2),
        ("eligible", "task ids", N_ELIGIBLE),
    ):
        if len(lists[key]) != want:
            out.append(f"{key} lists {len(lists[key])} {noun}, need {want}")
    out += [f"eligible has {v!r}, which is not a whole number" for v in eligible if not _is_id(v)]
    ids = {v for v in eligible if _is_id(v)}
    out += [f"eligible repeats {t}" for t in _repeated([v for v in eligible if _is_id(v)])]
    if sel.get("folds") != FOLDS:
        out.append(f"folds must be {FOLDS}, got {sel.get('folds')}")

    bad_entries = [p for key in SECTIONS for p in _entry_problems(key, lists[key])]
    if bad_entries:
        return out + bad_entries  # the checks below need well-formed entries

    t1, t2 = ([e["task_id"] for e in lists[key]] for key in ("tier1", "tier2"))
    for key, tasks in (("tier1", t1), ("tier2", t2)):
        out += [f"{key} repeats task {t}" for t in _repeated(tasks)]
        out += [f"{key} task {t} is not in eligible" for t in dict.fromkeys(tasks) if t not in ids]
    out += [f"task {t} is in both tier1 and tier2" for t in sorted(set(t1) & set(t2))]
    # run records are kept in one folder per name, and Windows ignores case in folder names
    drawn: dict[str, str] = {}
    for e in lists["tier1"] + lists["tier2"]:
        if e["name"].lower() in drawn:
            out.append(f"the name {drawn[e['name'].lower()]!r} is used twice in tier1 and tier2")
        drawn.setdefault(e["name"].lower(), e["name"])
    tasks_of: dict[str, set[int]] = {}
    for key in SECTIONS:
        for e in lists[key]:
            tasks_of.setdefault(e["name"], set()).add(e["task_id"])
    for name, tids in tasks_of.items():
        if len(tids) > 1:
            out.append(f"the name {name!r} stands for tasks {' and '.join(map(str, sorted(tids)))}")
    if TIME_STUDY not in tasks_of:
        out.append(f"no entry named {TIME_STUDY!r} (the time-aware study loads it)")
    return out


def record_or_check_sha(manifest: Path, key: str, f: Path) -> str:
    manifest = Path(manifest)
    data = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    h = file_sha256(f)
    if key in data and data[key] != h:
        raise ValueError(
            f"cached file {f} sha256 {h} differs from first download {data[key]} (data drift)"
        )
    data[key] = h
    with _finished_or_absent(manifest) as part:
        part.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return h


# --------------------------------------------------------------------------------------------
def _stratified_folds(
    y: pd.Series, n: int = 5, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in cv.split(np.zeros(len(y)), y.astype(str))]


def load_fixture(name: str) -> Dataset:
    csv = FIXTURES / f"{name}.csv"
    dtypes = json.loads((FIXTURES / f"{name}.dtypes.json").read_text(encoding="utf-8"))
    df = pd.read_csv(csv, keep_default_na=True)
    for c, t in dtypes.items():
        if t == "category":
            df[c] = df[c].astype("category")
        elif t == "boolean":
            df[c] = df[c].astype("boolean")
        else:
            df[c] = df[c].astype(t)
    y = df.pop(TARGET).astype(str)
    return Dataset(name, None, df, y, sorted(y.unique()), _stratified_folds(y), "fixture")


def parse_split_arff(
    text: str, n_folds: int = 5, repeat: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Parse an OpenML task split ARFF (type,rowid,repeat,fold) into (train, test) index arrays."""
    in_data = False
    rows: dict[int, dict[str, list[int]]] = {f: {"TRAIN": [], "TEST": []} for f in range(n_folds)}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if line.upper().startswith("@DATA"):
            in_data = True
            continue
        if not in_data:
            continue
        typ, rowid, rep, fold = [p.strip().strip("'\"") for p in line.split(",")[:4]]
        if int(float(rep)) != repeat:
            continue
        f = int(float(fold))
        if f in rows:
            rows[f][typ.upper()].append(int(float(rowid)))
    return [
        (np.array(sorted(rows[f]["TRAIN"])), np.array(sorted(rows[f]["TEST"])))
        for f in range(n_folds)
    ]


def check_folds(folds: list[tuple[np.ndarray, np.ndarray]], n_rows: int) -> None:
    """A complete cross-validation split: each row is tested once and trains every other fold."""
    every_row = np.arange(n_rows)
    for i, (train, test) in enumerate(folds):
        if not len(train) or not len(test):
            raise ValueError(f"fold {i} has {len(train)} training and {len(test)} test rows")
        if not np.array_equal(np.sort(np.concatenate([train, test])), every_row):
            raise ValueError(f"fold {i} does not use each of the {n_rows} rows exactly once")
    if not np.array_equal(np.sort(np.concatenate([test for _, test in folds])), every_row):
        raise ValueError(f"the test folds do not cover each of the {n_rows} rows exactly once")


def _damaged(f: Path, why: Exception) -> ValueError:
    return ValueError(
        f"cached file is damaged or incomplete ({type(why).__name__}: {why}); delete {f} and run again"
    )


@contextmanager
def _finished_or_absent(dest: Path) -> Iterator[Path]:
    """Write to the yielded temporary file; it gets its real name only once it is complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        yield part
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def _https(url: str) -> str:
    """OpenML still hands out some http:// addresses for files that it serves over https."""
    u = urlsplit(url)
    host = u.hostname or ""
    if u.scheme == "http" and (host == "openml.org" or host.endswith(".openml.org")):
        return u._replace(scheme="https", netloc=host).geturl()
    if u.scheme != "https":
        raise ValueError(f"only https downloads are allowed, got {url}")
    return url


def _worth_retrying(e: Exception) -> bool:
    return not isinstance(e, urllib.error.HTTPError) or e.code == 429 or e.code >= 500


def _fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    url = _https(url)
    for wait in (*RETRY_WAITS_S, None):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - https only, see _https
                content = r.read()
            break
        except (OSError, HTTPException) as e:
            if not _worth_retrying(e):
                raise
            if wait is None:
                tries = len(RETRY_WAITS_S) + 1
                raise OSError(f"cannot download {url} after {tries} tries: {e}") from e
            time.sleep(wait)
    with _finished_or_absent(dest) as part:
        part.write_bytes(content)
    return dest


def _task_source(tjson: Path) -> tuple[int, str, str]:
    """(dataset id, target column, split file address) of a downloaded task description."""
    try:
        task = json.loads(tjson.read_text(encoding="utf-8"))["task"]
        inputs = {i["name"]: i for i in task["input"]}
        source = inputs["source_data"]["data_set"]
        procedure = inputs["estimation_procedure"]["estimation_procedure"]
        return int(source["data_set_id"]), source["target_feature"], procedure["data_splits_url"]
    except (KeyError, TypeError, ValueError) as e:
        raise _damaged(tjson, e) from e


def load_openml_task(
    task_id: int, name: str | None = None, cache: Path = paths.OPENML_CACHE, n_folds: int = 5
) -> Dataset:
    """Load an OpenML task: dataset via sklearn.fetch_openml (cached), splits from the task's ARFF.
    Every downloaded file is checked, then sha256-recorded, and compared with that record afterwards."""
    from sklearn.datasets import fetch_openml

    tdir = Path(cache) / f"task_{task_id}"
    manifest = Path(cache) / "manifest.json"
    tjson = _fetch(f"{OPENML_API}/task/{task_id}", tdir / "task.json")
    did, target, splits_url = _task_source(tjson)
    record_or_check_sha(manifest, f"task_{task_id}/task.json", tjson)
    sfile = _fetch(splits_url, tdir / "splits.arff")
    data_home = Path(cache) / "sklearn"
    bunch = fetch_openml(data_id=did, as_frame=True, data_home=str(data_home), parser="pandas")
    X = bunch.frame
    y = X.pop(target)
    if y.isna().any():
        raise ValueError(
            f"task {task_id}: {int(y.isna().sum())} of {len(y)} rows have no label (table in {data_home})"
        )
    y = y.astype(str)
    try:
        folds = parse_split_arff(sfile.read_text(encoding="utf-8"), n_folds=max(n_folds, 10))
        check_folds(folds, len(y))
    except ValueError as e:
        raise _damaged(sfile, e) from e
    record_or_check_sha(manifest, f"task_{task_id}/splits.arff", sfile)
    pq = tdir / "data.parquet"
    if not pq.exists():
        with _finished_or_absent(pq) as part:
            X.assign(**{TARGET: y}).to_parquet(part, index=False)
    record_or_check_sha(manifest, f"task_{task_id}/data.parquet", pq)
    return Dataset(
        name or bunch.details.get("name", f"task{task_id}"),
        task_id,
        X,
        y,
        sorted(y.unique()),
        folds[:n_folds],
        "openml",
    )


def load(name: str) -> Dataset:
    if name.startswith("fixture_"):
        return load_fixture(name)
    if name.startswith("openml:"):
        return load_openml_task(int(name.split(":", 1)[1]))
    sel = selected_list()
    for section in SECTIONS:
        for entry in sel.get(section, []):
            if entry.get("name") == name:
                return load_openml_task(int(entry["task_id"]), name)
    raise ValueError(f"unknown dataset {name!r}: not a fixture and not in {paths.SELECTED.name}")


def preload(names: list[str]) -> list[str]:
    """Load every dataset once (which downloads and checks it). Returns one message per failure."""
    broken = []
    for name in dict.fromkeys(names):
        try:
            load(name)
        except Exception as e:
            broken.append(f"{name}: {type(e).__name__}: {e}")
    return broken


# --------------------------------------------------------------------------------------------
def write_split(
    ds: Dataset, fold: int, splits_root: Path = paths.SPLITS, labels_root: Path = paths.LABELS
) -> SplitPaths:
    paths.check_name(ds.name, "dataset")
    tr, te = ds.folds[fold]
    sdir = paths.safe_join(Path(splits_root), ds.name, f"f{fold}")
    ldir = paths.safe_join(Path(labels_root), ds.name, f"f{fold}")
    sdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    train = ds.X.iloc[tr].reset_index(drop=True).copy()
    train[TARGET] = ds.y.iloc[tr].to_numpy()
    train.to_parquet(sdir / "train.parquet", index=False)
    ds.X.iloc[te].reset_index(drop=True).to_parquet(sdir / "test_X.parquet", index=False)
    (ldir / "test_y.json").write_text(
        json.dumps(ds.y.iloc[te].astype(str).tolist()), encoding="utf-8"
    )
    (ldir / "classes.json").write_text(
        json.dumps(
            {"classes": ds.classes, "dataset": ds.name, "fold": fold, "task_id": ds.task_id}
        ),
        encoding="utf-8",
    )
    return SplitPaths(ds.name, fold, sdir, ldir, len(te))


def read_labels(sp: SplitPaths) -> np.ndarray:
    return np.array(
        json.loads((Path(sp.label_dir) / "test_y.json").read_text(encoding="utf-8")), dtype=object
    )


def read_classes(sp: SplitPaths) -> list[str]:
    return list(
        json.loads((Path(sp.label_dir) / "classes.json").read_text(encoding="utf-8"))["classes"]
    )
