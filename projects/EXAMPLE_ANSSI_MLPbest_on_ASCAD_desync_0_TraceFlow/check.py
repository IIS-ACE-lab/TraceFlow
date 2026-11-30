#!/usr/bin/env python3
"""Compare this example's run with the release's own (bit-identical, or how far apart) and with ANSSI's model.

Location : projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/check.py

    python projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/check.py [--env dev]

(the sca environment's python, or any with numpy and PyYAML). The run is found by what it is, not by its name
(a fresh clone gives a run a new name): a DONE run of artifacts/run_registry.json with model_id ASCAD_MLPbest whose
training snapshot names the data entry ascad. Its cross_validation/aggregate/fold_rank_curves.npz (the rank of
the correct key after n traces, for every fold, and their mean) is compared with expected/fold_rank_curves.npz,
the same file from the run made for the release, and its test curve (the refit attacked as ANSSI's
ASCAD_test_models.py attacks a model: once, in file order, on the first 1,000 attack traces) with
expected/test_mean_attack_rank_curve.npy:

    every array equal, value for value      "bit-identical"                                  exit 0
    otherwise                               the largest absolute difference per fold and     exit 1
                                            of the fold mean (a tolerance report)
    no DONE run, or expected/ still empty   says so                                          exit 2

It also prints, beside it, the test of ANSSI's released model under the same attack, from the sibling example
EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released (run mlp_best_desync0_released), when that project has run.

The files are read as they are; `make verify ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow`
checks their artifact seals.

Author: Shraddha Mishra
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
MODEL_ID = "ASCAD_MLPbest"
DATA_ENTRY = "ascad"
CURVES = "fold_rank_curves.npz"
EXPECTED = HERE / "expected" / CURVES
EXPECTED_TEST = HERE / "expected" / "test_mean_attack_rank_curve.npy"
RELEASED = HERE.parent / "EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released"
RELEASED_RUN = "mlp_best_desync0_released"


def done_runs(env: str) -> list[dict]:
    """The DONE runs of MODEL_ID on DATA_ENTRY in this ENV, each {name, hash, finished_at, snapshot}."""
    registry_path = HERE / "artifacts" / "run_registry.json"
    if not registry_path.is_file():
        return []
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    runs = []
    for model_hash, entry in registry.items():
        if str(model_hash).startswith("_") or not isinstance(entry, dict):
            continue                                     # the seal and other bookkeeping keys
        if (str(entry.get("status", "")).upper() != "DONE" or entry.get("env") != env
                or entry.get("model_id") != MODEL_ID or not entry.get("model_name")):
            continue
        name = entry["model_name"]
        snapshot_path = HERE / "artifacts" / env / "generated_models" / name / "config" / f"{name}_params.yaml"
        if not snapshot_path.is_file():
            continue
        snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8")) or {}
        data = snapshot.get("data") or {}
        if (data.get("name") if isinstance(data, dict) else None) != DATA_ENTRY:
            continue
        runs.append({"name": name, "hash": model_hash, "finished_at": str(entry.get("finished_at") or ""),
                     "snapshot": snapshot})
    return sorted(runs, key=lambda r: r["finished_at"])


def curves_path(run: dict, env: str) -> Path:
    """The run's fold_rank_curves.npz, under its snapshot's paths.cross_validation."""
    folder = (run["snapshot"].get("paths") or {}).get("cross_validation") \
        or f"artifacts/{env}/generated_models/{run['name']}/cross_validation"
    return HERE / folder / "aggregate" / CURVES


def test_curve_path(project: Path, run_name: str, env: str):
    """The run's latest test mean_attack_rank_curve array ([traces, rank] rows), or None."""
    folder = project / "artifacts" / env / "generated_models" / run_name / "metrics" / "attack_metrics" / "arrays" \
        / "test" / "mean_attack_rank_curve"
    files = sorted(folder.glob("ep*.npy"))
    return files[-1] if files else None


def stable_rank_one(curve: np.ndarray):
    """The trace count from which the key stays at rank 1 to the end of the curve, or None."""
    ranks = curve[:, 1]
    above = np.flatnonzero(ranks > 1.0)
    if above.size == ranks.size:
        return None
    return int(curve[0, 0]) if above.size == 0 else (int(curve[above[-1] + 1, 0]) if above[-1] + 1 < len(curve) else None)


def describe_test(label: str, curve: np.ndarray) -> str:
    stable = stable_rank_one(curve)
    return (f"{label}: rank {curve[-1, 1]:.0f} after {int(curve[-1, 0]):,} traces; "
            f"rank 1 from {stable:,} traces on" if stable else f"{label}: rank {curve[-1, 1]:.0f} after "
            f"{int(curve[-1, 0]):,} traces; never stays at rank 1")


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}


def summary(curves: dict) -> str:
    mean = curves["mean_ranks"]
    traces = curves["trace_counts"]
    at_one = np.flatnonzero(mean <= 1.0)
    reached = f"{int(traces[at_one[0]]):,} traces" if at_one.size else "not within the curve"
    return (f"{len(curves['fold_numbers'])} folds, {len(traces):,} traces each; fold-mean rank "
            f"{mean[0]:.2f} after 1 trace, {mean[-1]:.2f} after {int(traces[-1]):,}; first at rank 1: {reached}")


def compare(run_curves: dict, expected: dict) -> int:
    if run_curves.keys() != expected.keys():
        print(f"  the files hold different arrays: run {sorted(run_curves)}, expected {sorted(expected)}")
        return 1
    if all(run_curves[k].shape == expected[k].shape and run_curves[k].dtype == expected[k].dtype
           and np.array_equal(run_curves[k], expected[k]) for k in expected):
        print("  bit-identical: every fold's rank curve and the fold mean equal the release's, value for value")
        return 0
    for key in ("trace_counts", "fold_numbers"):
        if not np.array_equal(run_curves[key], expected[key]):
            print(f"  {key} differ ({run_curves[key].shape} vs {expected[key].shape}): not the same protocol")
            return 1
    print("  not bit-identical; largest absolute difference of the correct key's rank (tolerance report):")
    folds, theirs = run_curves["fold_ranks"], expected["fold_ranks"]
    for index, fold in enumerate(expected["fold_numbers"]):
        diff = np.abs(folds[index] - theirs[index])
        where = int(expected["trace_counts"][int(np.argmax(diff))])
        print(f"    fold {int(fold):2d}: max |diff| {diff.max():8.3f}   at {where:,} traces   "
              f"(equal at {np.count_nonzero(diff == 0):,} of {diff.size:,} trace counts)")
    diff = np.abs(run_curves["mean_ranks"] - expected["mean_ranks"])
    print(f"    fold mean: max |diff| {diff.max():.3f}; final rank {run_curves['mean_ranks'][-1]:.2f} "
          f"(release {expected['mean_ranks'][-1]:.2f})")
    print(f"  this run: {summary(run_curves)}")
    print(f"  release:  {summary(expected)}")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--env", default="dev", help="the ENV the run was made with (default dev)")
    env = parser.parse_args().env

    runs = done_runs(env)
    if not runs:
        print(f"No DONE run of {MODEL_ID} on the data entry {DATA_ENTRY} (ENV={env}) in {HERE.name}/artifacts/.")
        print(f"  Train it: make experiment ENV={env} PROJECT={HERE.name} QUEUE=mlpbest_d0")
        return 2
    run = runs[-1]
    if len(runs) > 1:
        print(f"{len(runs)} DONE runs match; the latest is checked: {', '.join(r['name'] for r in runs)}")
    print(f"Run {run['name']} (model hash {run['hash']}, finished {run['finished_at'] or 'unknown'})")
    path = curves_path(run, env)
    if not path.is_file():
        print(f"  {path.relative_to(HERE)} is missing: the run has no cross-validation aggregate")
        return 2
    run_curves = load(path)
    print(f"  {summary(run_curves)}")

    graph_job = next((j for j in (yaml.safe_load((HERE / "config" / "graph_config.yaml").read_text()) or {})
                      .get("jobs") or [] if isinstance(j, dict) and j.get("id") == 1), {})
    listed = [str(m) for m in graph_job.get("models") or []]
    if listed and not set(listed) & {run["name"], run["hash"]}:
        print(f"  note: graph job 1 lists {listed}, not this run: put {run['name']} there (config/graph_config.yaml)")

    test_path = test_curve_path(HERE, run["name"], env)
    test_curve = np.load(test_path, allow_pickle=False) if test_path else None
    print("Test (one attack, file order, first 1,000 attack traces, as ANSSI tests a model):")
    print("  " + (describe_test("TraceFlow's retrained MLPbest", test_curve) if test_curve is not None
                  else "TraceFlow's retrained MLPbest: no test curve (the run has no refit test)"))
    released_path = test_curve_path(RELEASED, RELEASED_RUN, env)
    print("  " + (describe_test("ANSSI's released MLPbest     ", np.load(released_path, allow_pickle=False))
                  if released_path else f"ANSSI's released MLPbest: not run yet ({RELEASED.name}: make import)"))

    if not EXPECTED.is_file():
        print(f"expected/ is empty: no {CURVES} from the release's run to compare with yet. It is filled from the")
        print("  runs made for the release (README.md, 'Expected results'); until then there is nothing to compare.")
        return 2
    print(f"Compared with expected/{CURVES}:")
    status = compare(run_curves, load(EXPECTED))
    if EXPECTED_TEST.is_file() and test_curve is not None:
        expected_test = np.load(EXPECTED_TEST, allow_pickle=False)
        same = expected_test.shape == test_curve.shape and np.array_equal(expected_test, test_curve)
        diff = float(np.abs(expected_test - test_curve).max()) if expected_test.shape == test_curve.shape else float("nan")
        print(f"Compared with expected/{EXPECTED_TEST.name}: " + ("bit-identical" if same else f"max |diff| {diff:.3f}"))
        status = status or (0 if same else 1)
    return status


if __name__ == "__main__":
    sys.exit(main())
