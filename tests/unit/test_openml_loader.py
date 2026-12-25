"""Loading an OpenML task: only a complete table with a complete ten-fold split gets through.

The network is the only thing faked: `urlopen` serves task.json and the split file, `fetch_openml` the table.
"""

import io
import json
import re
import types
import urllib.error
from http.client import IncompleteRead
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench import datasets

N = 40


def _split_rows(n=N, folds=10):
    return [
        f"{'TEST' if row % folds == f else 'TRAIN'},{row},0,{f}" for f in range(folds) for row in range(n)
    ]


def _arff(rows):
    return "\n".join(["@RELATION splits", "@ATTRIBUTE type {TRAIN,TEST}", "@DATA", *rows]) + "\n"


class FakeOpenML:
    def __init__(self):
        self.split_url = "https://api.openml.org/api_splits/get/7/Task_7_splits.arff"
        self.split = _arff(_split_rows())
        self.y = ["a", "b"] * (N // 2)
        self.failures = []  # raised by the next requests, one each
        self.requested = []

    def urlopen(self, url, timeout=None):
        url = getattr(url, "full_url", url)
        self.requested.append(url)
        if self.failures:
            fail = self.failures.pop(0)
            if fail is not None:
                raise fail
        if "/task/" in url:
            source = {"data_set": {"data_set_id": "70", "target_feature": "label"}}
            procedure = {"estimation_procedure": {"data_splits_url": self.split_url}}
            task = {
                "input": [
                    {"name": "source_data", **source},
                    {"name": "estimation_procedure", **procedure},
                ]
            }
            return io.BytesIO(json.dumps({"task": task}).encode())
        return io.BytesIO(self.split.encode())

    def fetch_openml(self, data_id, **kw):
        frame = pd.DataFrame({"x": np.arange(len(self.y), dtype=float), "label": self.y})
        return types.SimpleNamespace(frame=frame, details={"name": "tiny"})


@pytest.fixture
def openml(monkeypatch):
    import urllib.request

    import sklearn.datasets

    fake = FakeOpenML()
    fake.slept = []
    monkeypatch.setattr(urllib.request, "urlopen", fake.urlopen)
    monkeypatch.setattr(sklearn.datasets, "fetch_openml", fake.fetch_openml)
    monkeypatch.setattr("time.sleep", fake.slept.append)
    return fake


def test_a_complete_task_loads(openml, tmp_path):
    ds = datasets.load_openml_task(7, "tiny", tmp_path)
    assert ds.classes == ["a", "b"] and len(ds.X) == N
    assert [len(te) for _, te in ds.folds] == [4] * 5
    assert ds.folds[2][1].tolist() == [2, 12, 22, 32]


def _cut_in_half(rows):
    return rows[: len(rows) // 2]


def _cut_all(rows):
    return []


def _cut_last_training_rows(rows):
    return [*rows[:-4], *[r for r in rows[-4:] if r.startswith("TEST")]]


def _cut_inside_a_line(rows):
    return [*rows[:-1], rows[-1][:8]]


def _row_tested_twice(rows):
    return [*rows, "TEST,0,0,1"]


def _row_in_train_and_test(rows):
    return [*rows, "TRAIN,0,0,0"]


def _row_beyond_the_table(rows):
    return [*rows, f"TEST,{N},0,0"]


@pytest.mark.parametrize(
    "damage",
    [
        _cut_in_half,
        _cut_all,
        _cut_last_training_rows,
        _cut_inside_a_line,
        _row_tested_twice,
        _row_in_train_and_test,
        _row_beyond_the_table,
    ],
)
def test_a_damaged_split_is_refused_and_can_be_replaced(openml, tmp_path, damage):
    good = openml.split
    openml.split = _arff(damage(_split_rows()))
    split_file = tmp_path / "task_7" / "splits.arff"
    with pytest.raises(ValueError, match=f"delete {re.escape(str(split_file))}"):
        datasets.load_openml_task(7, "tiny", tmp_path)

    split_file.unlink()  # doing what the message says is enough
    openml.split = good
    assert len(datasets.load_openml_task(7, "tiny", tmp_path).folds) == 5


def test_a_table_of_another_size_is_refused(openml, tmp_path):
    openml.y = openml.y[:-2]
    with pytest.raises(ValueError, match="38 rows"):
        datasets.load_openml_task(7, "tiny", tmp_path)


def test_missing_labels_are_refused_instead_of_becoming_a_class(openml, tmp_path):
    openml.y[3] = None
    with pytest.raises(ValueError, match="1 of 40 rows have no label"):
        datasets.load_openml_task(7, "tiny", tmp_path)


def test_a_damaged_task_description_names_the_file(openml, tmp_path):
    f = tmp_path / "task_7" / "task.json"
    f.parent.mkdir(parents=True)
    f.write_text('{"task": {"inp')
    with pytest.raises(ValueError, match=f"delete {re.escape(str(f))}"):
        datasets.load_openml_task(7, "tiny", tmp_path)
    f.unlink()
    datasets.load_openml_task(7, "tiny", tmp_path)


def _http(code):
    return urllib.error.HTTPError("https://x", code, "server says no", {}, None)


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("slow"), ConnectionResetError(), IncompleteRead(b"ab"), _http(503), _http(429)],
    ids=lambda e: type(e).__name__,
)
def test_a_passing_network_failure_is_retried(openml, tmp_path, failure):
    openml.failures = [failure, failure]
    datasets.load_openml_task(7, "tiny", tmp_path)
    assert len(openml.requested) == 4  # three tries for the first file, one for the second
    assert len(openml.slept) == 2 and 0 < openml.slept[0] < openml.slept[1] <= 10


def test_after_three_tries_the_failure_is_reported_and_nothing_is_kept(openml, tmp_path):
    openml.failures = [None] + [TimeoutError("slow")] * 3
    with pytest.raises(OSError, match="Task_7_splits.arff.*3 tries.*slow"):
        datasets.load_openml_task(7, "tiny", tmp_path)
    assert [f.name for f in (tmp_path / "task_7").iterdir()] == ["task.json"]
    datasets.load_openml_task(7, "tiny", tmp_path)


def test_a_missing_page_is_not_retried(openml, tmp_path):
    openml.failures = [_http(404)]
    with pytest.raises(OSError, match="404"):
        datasets.load_openml_task(7, "tiny", tmp_path)
    assert len(openml.requested) == 1 and openml.slept == []


class _Interrupted(BaseException):
    """Like KeyboardInterrupt, which pytest itself would act on."""


@pytest.mark.parametrize("writer", ["download", "table"])
def test_an_interrupted_write_leaves_no_file_that_looks_finished(openml, tmp_path, monkeypatch, writer):
    def half(self, *args, **kw):
        raise _Interrupted

    def half_parquet(self, path, **kw):
        Path(path).write_bytes(b"PAR1")
        raise _Interrupted

    with monkeypatch.context() as m:
        if writer == "download":
            m.setattr("os.replace", half)
        else:
            m.setattr(pd.DataFrame, "to_parquet", half_parquet)
        with pytest.raises(_Interrupted):
            datasets.load_openml_task(7, "tiny", tmp_path)
    assert not (tmp_path / "task_7" / "data.parquet").exists()
    assert not list((tmp_path / "task_7").glob("*.part"))
    datasets.load_openml_task(7, "tiny", tmp_path)
    pd.read_parquet(tmp_path / "task_7" / "data.parquet")


@pytest.mark.parametrize("host", ["www.openml.org", "openml.org", "api.openml.org"])
def test_plain_http_openml_addresses_are_upgraded(openml, tmp_path, host):
    openml.split_url = f"http://{host}/api_splits/get/7/Task_7_splits.arff"
    datasets.load_openml_task(7, "tiny", tmp_path)
    assert openml.requested[-1] == f"https://{host}/api_splits/get/7/Task_7_splits.arff"


@pytest.mark.parametrize(
    "url",
    ["http://example.org/s.arff", "http://evilopenml.org/s.arff", "file:///etc/passwd", "ftp://openml.org/s"],
)
def test_other_addresses_are_refused(openml, tmp_path, url):
    openml.split_url = url
    with pytest.raises(ValueError, match="https"):
        datasets.load_openml_task(7, "tiny", tmp_path)
    assert len(openml.requested) == 1
