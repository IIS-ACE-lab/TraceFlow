"""The rows each run trained on, beside its snapshot (owner 2026-11-03): recorded once, read back use-and-warn."""

import logging
from pathlib import Path

import h5py
import numpy as np
import pytest

from utils import split_record as sr
from utils.cross_validation import FoldPlan, save_fold_indices
from utils.seal import travels


def _cfg(root: Path, name: str = "alpha") -> dict:
    return {"model_name": name, "env": "dev", "project": {"name": "P", "root": str(root / "projects" / "P")},
            "paths": {"params_out": "artifacts/{{env}}/generated_models/{{model_name}}/config/{{model_name}}_params.yaml"}}


DATA = {"profiling_range": [0, 100]}


@pytest.fixture(autouse=True)
def _workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path))


def _folds(fold_of: np.ndarray) -> list:
    n = int(fold_of.max()) + 1
    return [FoldPlan(fold_index=i, n_folds=n, train_indices=np.flatnonzero(fold_of != i), validation_indices=np.flatnonzero(fold_of == i))
            for i in range(n)]


def test_rows_are_kept_as_a_bitmap_and_come_back_exactly():
    rows = np.array([0, 3, 4, 50, 99])
    assert np.array_equal(sr.decode_rows(sr.encode_rows(rows, 100)), rows)
    for bad in ([3, 3], [5, 4], [100]):
        with pytest.raises(sr.SplitRecordError):
            sr.encode_rows(np.array(bad), 100)


def test_the_record_sits_beside_the_snapshot(tmp_path):
    path = sr.record_path(_cfg(tmp_path))
    assert path == tmp_path / "projects/P/artifacts/dev/generated_models/alpha/config/alpha_rows.npz"
    assert sr.record_path({"paths": {}}) is None


def test_an_unseeded_split_is_drawn_once_and_read_back(tmp_path):
    cfg = _cfg(tmp_path)
    draws = iter([np.arange(0, 100, 2), np.arange(1, 100, 2)])          # two draws, two different cuts
    first = sr.profiling_rows(cfg, DATA, lambda: next(draws), reproducible=False, write=True)
    again = sr.profiling_rows(cfg, DATA, lambda: next(draws), reproducible=False, write=True)
    assert np.array_equal(first, np.arange(0, 100, 2)) and np.array_equal(again, first)
    assert sr.has_profiling_rows(cfg)


def test_a_check_never_records(tmp_path):
    cfg = _cfg(tmp_path)
    sr.profiling_rows(cfg, DATA, lambda: np.arange(10), reproducible=False, write=False)
    assert not sr.has_profiling_rows(cfg)


def test_a_seeded_split_drawn_differently_now_keeps_the_recorded_rows_and_warns(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    sr.profiling_rows(cfg, DATA, lambda: np.arange(10), reproducible=True, write=True)
    with caplog.at_level(logging.WARNING):
        rows = sr.profiling_rows(cfg, DATA, lambda: np.arange(1, 11), reproducible=True, write=True)
    assert np.array_equal(rows, np.arange(10))
    assert any("using the recorded rows" in r.getMessage() for r in caplog.records)


def test_a_record_outside_the_configured_range_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    sr.profiling_rows(cfg, {"profiling_range": [0, 100]}, lambda: np.array([90, 95]), reproducible=True, write=True)
    with pytest.raises(sr.SplitRecordError, match="leave data.profiling_range"):
        sr.profiling_rows(cfg, {"profiling_range": [0, 50]}, lambda: np.array([1]), reproducible=True, write=True)


def test_folds_are_recorded_then_read_back_use_and_warn(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    planned = _folds(np.arange(20) % 4)
    assert sr.cv_folds(cfg, planned, 20, FoldPlan) == planned                 # none recorded: these, recorded
    other = _folds((np.arange(20) + 1) % 4)
    with caplog.at_level(logging.WARNING):
        used = sr.cv_folds(cfg, other, 20, FoldPlan)
    assert all(np.array_equal(a.validation_indices, b.validation_indices) for a, b in zip(used, planned))
    assert all(np.array_equal(f.train_indices, np.setdiff1d(np.arange(20), f.validation_indices)) for f in used)
    assert any("using the recorded folds" in r.getMessage() for r in caplog.records)
    with pytest.raises(sr.SplitRecordError, match="plans"):
        sr.cv_folds(cfg, _folds(np.arange(24) % 4), 24, FoldPlan)


def test_rows_and_folds_share_one_record(tmp_path):
    cfg = _cfg(tmp_path)
    sr.profiling_rows(cfg, DATA, lambda: np.arange(20), reproducible=True, write=True)
    sr.cv_folds(cfg, _folds(np.arange(20) % 4), 20, FoldPlan)
    arrays = sr.read(sr.record_path(cfg))
    assert {"profiling_rows", "cv_fold_of"} <= set(arrays) and np.array_equal(sr.decode_rows(arrays), np.arange(20))


def test_the_record_travels_with_the_snapshot():
    assert travels(Path("run/config/alpha_rows.npz"), b"")
    assert not travels(Path("run/metrics/alpha_rows.npz"), b"")
    assert not travels(Path("run/config/fold_indices.npz"), b"")


def test_export_writes_a_run_record_from_its_own_files(tmp_path):
    run = tmp_path / "projects/P/artifacts/dev/generated_models/alpha"
    (run / "data").mkdir(parents=True)
    rows = np.sort(np.random.default_rng(0).choice(100, 20, replace=False))
    for name in ("ascad.h5", "train.h5"):
        with h5py.File(run / "data" / name, "w") as handle:
            handle.create_dataset("Profiling_traces/source_indices", data=rows)
    planned = _folds(np.arange(20) % 4)
    spec = type("Spec", (), {"n_folds": 4, "partition": 42, "strategy": "k_fold", "shuffle": True})()
    save_fold_indices(run / "cross_validation" / "fold_indices.npz", spec=spec, folds=planned, n_samples=20)
    path = sr.export_run(run, {"data": DATA})
    arrays = sr.read(path)
    assert np.array_equal(sr.decode_rows(arrays), rows) and str(arrays["source"][0]) == "exported"
    assert np.array_equal(arrays["cv_fold_of"], np.arange(20) % 4)
    assert sr.export_run(run, {"data": DATA}) is None                          # once only
