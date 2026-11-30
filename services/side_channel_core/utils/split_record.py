# services/side_channel_core/utils/split_record.py
"""
The rows a run trained on, kept beside its params_out snapshot (owner 2026-11-03):
<run>/config/<run>_rows.npz.

    profiling rows   the database's Profiling_traces rows the run trains on (data.profiling_range,
                     or the training part of its profiling_split), a bitmap over [0, range end)
    folds            with cross-validation: the held-out fold of each profiling trace (a fold
                     trains on every other trace; scikit-learn's KFold gives both sorted)

A run writes the record when it first draws them. A rerun reads it back, use-and-warn: the record
is what the run trained on. A seeded or fixed split, and a fold partition, are drawn again and
compared, and a difference (a library that shuffles differently now) is logged as a WARNING while
the recorded rows are used. An unseeded split (Zaid et al.'s, profiling_split.random_state null)
cannot be drawn again: without a record it draws new rows, as before, and says so.

The record is not configuration: it never joins the run's hash. It travels with the snapshot, so
its seal is accepted under any valid key (utils/seal.py, travels).

    python -m utils.split_record export --project <PROJECT> [--env dev]

writes the record of every run that has none from the run's own files: the Profiling_traces
source_indices of its data/ split file and, under cross-validation, its
cross_validation/fold_indices.npz (source: exported).

Author: Shraddha Mishra
"""
from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np

from utils.logger import get_logger
from utils.path_utils import resolve_path
from utils.seal import check as check_seal, seal_zip_file

logger = get_logger("SplitRecord")

SCHEMA_VERSION = 1
SUFFIX = "_rows.npz"
SPLIT_FILES = ("train.h5", "val.h5", "test.h5")      # utils/data_split.py: the parent file is the other one


class SplitRecordError(ValueError):
    """A record that does not fit the run it is read for."""


def record_path(cfg: Mapping[str, Any]) -> Optional[Path]:
    """<run>/config/<run>_rows.npz beside the run's params_out snapshot; None without a run name."""
    name = str(cfg.get("model_name") or "").strip()
    template = (cfg.get("paths") or {}).get("params_out") if isinstance(cfg.get("paths"), Mapping) else None
    if not name or not template:
        return None
    return Path(resolve_path(template, cfg)).parent / f"{name}{SUFFIX}"


def read(path: Path) -> Dict[str, np.ndarray]:
    """The record's arrays, after its seal check."""
    check_seal(path)
    with np.load(str(path), allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    if int(arrays.get("schema_version", [0])[0]) != SCHEMA_VERSION:
        raise SplitRecordError(f"{path}: schema_version {arrays.get('schema_version')} is not {SCHEMA_VERSION}")
    return arrays


def _load(cfg: Mapping[str, Any]) -> tuple[Optional[Path], Dict[str, np.ndarray]]:
    path = record_path(cfg)
    return path, (read(path) if path is not None and path.is_file() else {})


def _write(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Merge into the record and write it atomically, sealed (utils/seal.py)."""
    merged = dict(read(path)) if path.is_file() else {}
    merged.update({key: np.asarray(value) for key, value in arrays.items()})
    merged["schema_version"] = np.asarray([SCHEMA_VERSION], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.stem}.{uuid.uuid4().hex}.npz"
    try:
        np.savez_compressed(str(temporary), **merged)
        seal_zip_file(temporary, scope_path=path)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def encode_rows(rows: np.ndarray, end: int) -> Dict[str, np.ndarray]:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size and (np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= end):
        raise SplitRecordError(f"profiling rows must be distinct, ascending and inside [0, {end})")
    bits = np.zeros(int(end), dtype=bool)
    bits[rows] = True
    return {"profiling_rows": np.packbits(bits), "profiling_end": np.asarray([int(end)], dtype=np.int64),
            "profiling_count": np.asarray([rows.size], dtype=np.int64)}


def decode_rows(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    end = int(arrays["profiling_end"][0])
    rows = np.flatnonzero(np.unpackbits(arrays["profiling_rows"], count=end)).astype(np.int64)
    if rows.size != int(arrays["profiling_count"][0]):
        raise SplitRecordError(f"the record holds {rows.size} profiling rows, not its stated {int(arrays['profiling_count'][0])}")
    return rows


def _source(arrays: Mapping[str, np.ndarray]) -> str:
    return str(arrays["source"][0]) if "source" in arrays else "drawn"


def profiling_rows(cfg: Mapping[str, Any], data_cfg: Mapping[str, Any], draw: Callable[[], np.ndarray], *,
                   reproducible: bool, write: bool) -> np.ndarray:
    """The rows the run trains on: its record's (use-and-warn), else draw(). write: record a fresh draw (only
    where the split files are built from it)."""
    path, arrays = _load(cfg)
    start, end = (int(v) for v in data_cfg["profiling_range"])
    if "profiling_rows" in arrays:
        rows = decode_rows(arrays)
        if rows.size and (rows[0] < start or rows[-1] >= end):
            raise SplitRecordError(f"{path}: recorded profiling rows leave data.profiling_range [{start}, {end})")
        if reproducible:
            drawn = np.asarray(draw(), dtype=np.int64)
            if not np.array_equal(drawn, rows):
                logger.warning("%s: the split draws other profiling rows now than the run trained on (%d of %d differ); "
                               "using the recorded rows", path, int(np.setxor1d(drawn, rows).size), rows.size)
        return rows
    rows = np.asarray(draw(), dtype=np.int64)
    if write and path is not None:
        _write(path, {**encode_rows(rows, end), "source": np.asarray(["drawn"])})
        if not reproducible:
            logger.info("%s: unseeded profiling split drew %d new rows; recorded for its reruns", path, rows.size)
    return rows


def has_profiling_rows(cfg: Mapping[str, Any]) -> bool:
    return "profiling_rows" in _load(cfg)[1]


def encode_folds(folds: Sequence[Any], n_samples: int) -> Dict[str, np.ndarray]:
    fold_of = np.full(int(n_samples), -1, dtype=np.int16)
    for fold in folds:
        held_out = np.asarray(fold.validation_indices, dtype=np.int64)
        if np.any(fold_of[held_out] >= 0):
            raise SplitRecordError("held-out folds overlap")
        fold_of[held_out] = fold.fold_index
    if np.any(fold_of < 0):
        raise SplitRecordError("held-out folds do not cover every profiling trace")
    return {"cv_fold_of": fold_of.astype(np.uint8), "cv_n_folds": np.asarray([len(folds)], dtype=np.int64)}


def cv_folds(cfg: Mapping[str, Any], folds: Sequence[Any], n_samples: int, make_fold: Callable[..., Any]) -> list:
    """The run's folds: its record's (use-and-warn) when it has one, else the folds drawn now, recorded."""
    path, arrays = _load(cfg)
    if "cv_fold_of" in arrays:
        fold_of = arrays["cv_fold_of"].astype(np.int64)
        n_folds = int(arrays["cv_n_folds"][0])
        if fold_of.size != int(n_samples) or n_folds != len(folds):
            raise SplitRecordError(f"{path}: the record holds {n_folds} folds over {fold_of.size} traces; "
                                   f"the run plans {len(folds)} over {n_samples}")
        recorded = [make_fold(fold_index=i, n_folds=n_folds, train_indices=np.flatnonzero(fold_of != i).astype(np.int64),
                              validation_indices=np.flatnonzero(fold_of == i).astype(np.int64)) for i in range(n_folds)]
        differ = sum(not np.array_equal(np.asarray(a.validation_indices), b.validation_indices) for a, b in zip(folds, recorded))
        if differ:
            logger.warning("%s: the fold partition draws %d of %d folds differently now than the run trained on; "
                           "using the recorded folds", path, differ, n_folds)
        return recorded
    if path is not None:
        _write(path, encode_folds(folds, n_samples))
    return list(folds)


# =============================================================================
# Export: the record of runs made before it existed
# =============================================================================
def _profiling_source_indices(run: Path) -> np.ndarray:
    import h5py

    data = run / "data"
    parents = [p for p in sorted(data.glob("*.h5")) if p.name not in SPLIT_FILES]
    if len(parents) != 1:
        raise SplitRecordError(f"{data}: expected one parent split file beside {SPLIT_FILES}, found {[p.name for p in parents]}")
    check_seal(parents[0])
    with h5py.File(parents[0], "r") as handle:
        return np.asarray(handle["Profiling_traces"]["source_indices"][:], dtype=np.int64)


def export_run(run: Path, snapshot: Mapping[str, Any]) -> Optional[Path]:
    """Write the record of one run from its own files; None when it has one already."""
    name = run.name
    path = run / "config" / f"{name}{SUFFIX}"
    if path.is_file():
        return None
    data_cfg = snapshot["data"]
    end = int(data_cfg["profiling_range"][1])
    arrays = {**encode_rows(_profiling_source_indices(run), end), "source": np.asarray(["exported"])}
    fold_file = run / "cross_validation" / "fold_indices.npz"
    if fold_file.is_file():
        from utils.cross_validation import load_fold_indices

        folds = load_fold_indices(fold_file)
        arrays.update(encode_folds(folds, int(sum(np.asarray(f.validation_indices).size for f in folds))))
    _write(path, arrays)
    return path


def export_project(project: str, env: Optional[str] = None) -> Dict[str, int]:
    """Export every run of the project that has no record yet."""
    import yaml

    from utils.config_loader import get_project_config

    root = Path(get_project_config(project, validate_data=False)["project"]["root"])
    counts: Dict[str, Any] = {"written": 0, "had one": 0, "no data/": 0, "refused": []}
    envs = [env] if env else [p.name for p in sorted((root / "artifacts").iterdir()) if (p / "generated_models").is_dir()]
    for e in envs:
        for run in sorted((root / "artifacts" / e / "generated_models").iterdir()):
            snapshot_file = run / "config" / f"{run.name}_params.yaml"
            if not snapshot_file.is_file():
                continue
            if not (run / "data").is_dir():
                counts["no data/"] += 1
                continue
            try:                                   # a run whose files fail their seal is named, the others go on
                check_seal(snapshot_file)
                snapshot = yaml.load(snapshot_file.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
                counts["written" if export_run(run, snapshot) else "had one"] += 1
            except Exception as exc:
                counts["refused"].append(f"{run.name}: {exc}")
    return counts


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="The rows each run trained on, beside its snapshot")
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="write the record of every run that has none, from its own files")
    exp.add_argument("--project", required=True)
    exp.add_argument("--env", default=None)
    args = parser.parse_args(argv)
    counts = export_project(args.project, args.env)
    refused = counts.pop("refused")
    print(f"split_record export {args.project}: {counts}, refused {len(refused)}")
    for line in refused:
        print(f"  refused {line}")
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
