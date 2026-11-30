# services/side_channel_core/tests/unit/test_portable_paths.py
"""Run artifacts name files relative to the repository root (utils/path_utils.portable_path), never with an
absolute path: a run folder moves to any machine and shows no folder or user name of the one it ran on.

The helper (host path, container /app path, already relative, outside the repository), the checkpoint manifest
(utils/checkpoint_policy.py), a key-recovery report and its validation history (src/sca/key_recovery.py) and the
run logs (utils/logger.RotatingFileHandler): what is written holds no absolute path, and the readers still take an
older run's absolute (host or container) path as well as the new relative one.

Run from the repository root:
    PYTHONPATH="$PWD:$PWD/services/side_channel_core:$PWD/services/side_channel_core/src" \\
        CUDA_VISIBLE_DEVICES="" conda run -n sca python -m pytest \\
        services/side_channel_core/tests/unit/test_portable_paths.py -q
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from utils.path_utils import OUTSIDE_REPOSITORY, portable_path, portable_paths, portable_text, resolve_portable


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Path:
    """tmp_path as the repository root, with its own signing key."""
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("TRACEFLOW_SEAL_DIR", str(tmp_path / "seal"))
    return tmp_path


def _absolute(text: str, repo: Path) -> list[str]:
    """The absolute folders a written text still names."""
    return [marker for marker in (str(repo), "/app/", "/home/", "/tmp/") if marker in text]


# ── the helper ───────────────────────────────────────────────────────────────────────────────────────────
def test_portable_path_host_container_relative_and_outside(repo):
    run = repo / "projects" / "P" / "artifacts" / "dev" / "generated_models" / "r a"     # a run name with a space
    assert portable_path(run / "model" / "r_trained.pt") == "projects/P/artifacts/dev/generated_models/r a/model/r_trained.pt"
    assert portable_path("/app/projects/P/model/x.pt") == "projects/P/model/x.pt"        # the container's checkout
    assert portable_path("projects/P/model/x.pt") == "projects/P/model/x.pt"            # already relative: kept
    assert portable_path(repo) == "." and portable_path("/app") == "."
    assert portable_path("/srv/data/ASCAD.h5") == f"{OUTSIDE_REPOSITORY}/ASCAD.h5"      # elsewhere: its name only
    assert portable_path(str(repo) + "-copy/x.h5") == f"{OUTSIDE_REPOSITORY}/x.h5"      # a sibling is not inside


def test_resolve_portable_reads_new_and_old_paths(repo):
    (repo / "projects" / "P").mkdir(parents=True)
    assert resolve_portable("projects/P/x.pt") == repo / "projects" / "P" / "x.pt"      # new: under this root
    assert resolve_portable(str(repo / "projects" / "P" / "x.pt")) == repo / "projects" / "P" / "x.pt"   # old host
    assert resolve_portable("/app/projects/P/x.pt") == repo / "projects" / "P" / "x.pt"  # old container path
    assert resolve_portable(".") == repo
    assert resolve_portable(f"{OUTSIDE_REPOSITORY}/x.h5") == Path(f"{OUTSIDE_REPOSITORY}/x.h5")   # no file here


def test_portable_text_and_records(repo):
    line = (f'cmd=/opt/conda/envs/sca/bin/python run "root": "{repo}/projects/P", saved: {repo}/projects/P/a.json '
            "(/app/services/x.py) see https://app.clear.ml, rank @150 /5000, 3 s/step, ok/fail")
    out = portable_text(line)
    assert out == (f'cmd={OUTSIDE_REPOSITORY}/python run "root": "projects/P", saved: projects/P/a.json '
                   "(services/x.py) see https://app.clear.ml, rank @150 /5000, 3 s/step, ok/fail")
    assert portable_text(out) == out                                                    # idempotent
    record = {"database": f"{repo}/services/data/ASCAD.h5", "p": Path("/app/projects/P/x"), "n": 3,
              "rows": [[1, 2.0]], "reason": f"missing: {repo}/projects/P/m.pt"}
    assert portable_paths(record) == {"database": "services/data/ASCAD.h5", "p": "projects/P/x", "n": 3,
                                      "rows": [[1, 2.0]], "reason": "missing: projects/P/m.pt"}


# ── the checkpoint manifest ──────────────────────────────────────────────────────────────────────────────
def _manifest_cfg(repo: Path) -> dict:
    return {"project": {"root": str(repo / "projects" / "P")}, "env": "dev", "model_name": "z",
            "evaluation": {"validation": {"checkpointing": False}, "test": {"load_model": "final_epoch"}},
            "paths": {"checkpoints": "artifacts/{{env}}/generated_models/{{model_name}}/checkpoints",
                      "model_out": "artifacts/{{env}}/generated_models/{{model_name}}/model"}}


def test_checkpoint_manifest_is_relative_and_old_absolute_manifests_still_resolve(repo):
    from utils.checkpoint_policy import checkpoint_paths, resolve_test_checkpoint, write_checkpoint_manifest
    from utils.seal import seal_text

    cfg = _manifest_cfg(repo)
    paths = checkpoint_paths(cfg, model_name="z")
    paths.final_epoch.parent.mkdir(parents=True)
    paths.final_epoch.write_bytes(b"weights")
    write_checkpoint_manifest(cfg=cfg, model_name="z", model_hash="abcd1234", validation_checkpointing=False,
                              monitor_metric=None, monitor_mode=None, best_epoch=None, best_score=None,
                              epoch_checkpoint=None, best_validation_checkpoint=None, final_epoch=1,
                              final_checkpoint=paths.final_epoch, epochs_configured=1, execution={"type": "standard"})
    text = paths.manifest.read_text(encoding="utf-8")
    assert not _absolute(text, repo)
    assert json.loads(text)["final"]["checkpoint"] == "projects/P/artifacts/dev/generated_models/z/model/z_trained.pt"
    assert resolve_test_checkpoint(cfg, model_name="z").checkpoint_path == paths.final_epoch.resolve()

    # an older run's manifest: the container's absolute path, then this host's
    for old in ("/app/projects/P/artifacts/dev/generated_models/z/model/z_trained.pt", str(paths.final_epoch)):
        payload = json.loads(text)
        payload.pop("_tfseal", None)
        payload["final"]["checkpoint"] = old
        paths.manifest.write_text(seal_text(paths.manifest, json.dumps(payload, indent=2)), encoding="utf-8")
        assert resolve_test_checkpoint(cfg, model_name="z").checkpoint_path == paths.final_epoch.resolve()


# ── a key-recovery report and the validation history ─────────────────────────────────────────────────────
def test_key_recovery_report_and_history_are_relative(repo):
    from sca import key_recovery as kr
    from utils.seal import check, load_json, read_jsonl

    run = repo / "projects" / "P" / "artifacts" / "dev" / "generated_models" / "z"
    report = {"process": "test", "epoch": 1,
              "model": {"source_checkpoint": str(run / "model" / "z_trained.pt"),
                        "checkpoint_manifest": Path("/app/projects/P/artifacts/dev/generated_models/z/model/m.json")},
              "trained_settings": {"source": str(run / "config" / "z_params.yaml"),
                                   "data": {"database": str(repo / "services" / "data" / "ASCAD.h5")}}}
    test_json = kr._atomic_write_json(run / "metrics" / "key_recovery" / "test.json", report)
    history = run / "metrics" / "key_recovery" / "validation_history.jsonl"
    for epoch in (1, 2):
        kr._append_jsonl(history, {**report, "process": "validation", "epoch": epoch})

    for path in (test_json, history):
        assert not _absolute(path.read_text(encoding="utf-8"), repo)
        assert check(path).state == "ok"                                                # sealed as written
    written = load_json(test_json)
    assert written["model"]["source_checkpoint"] == "projects/P/artifacts/dev/generated_models/z/model/z_trained.pt"
    assert written["model"]["checkpoint_manifest"] == "projects/P/artifacts/dev/generated_models/z/model/m.json"
    assert written["trained_settings"]["data"]["database"] == "services/data/ASCAD.h5"
    assert [row["epoch"] for row in read_jsonl(history)] == [1, 2]
    assert resolve_portable(written["model"]["source_checkpoint"]) == run / "model" / "z_trained.pt"


# ── the run logs ─────────────────────────────────────────────────────────────────────────────────────────
def test_run_log_records_hold_no_absolute_path(repo):
    from utils.logger import RotatingFileHandler

    log = repo / "projects" / "P" / "artifacts" / "dev" / "generated_models" / "z" / "logs" / "Training.log"
    log.parent.mkdir(parents=True)
    handler = RotatingFileHandler(log, maxBytes=1 << 20, backupCount=1)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger = logging.getLogger("test_portable_paths")
    logger.addHandler(handler)
    try:
        logger.warning("saved %s (database %s, container %s)", log.parent.parent / "device.yaml",
                       "/srv/datasets/ASCAD.h5", "/app/projects/P/x.pt")
        try:
            raise FileNotFoundError(str(log.parent / "missing.pt"))
        except FileNotFoundError:
            logger.exception("failed")
    finally:
        logger.removeHandler(handler)
        handler.close()
    text = log.read_text(encoding="utf-8")
    assert not _absolute(text, repo)
    assert "saved projects/P/artifacts/dev/generated_models/z/device.yaml" in text
    assert f"database {OUTSIDE_REPOSITORY}/ASCAD.h5, container projects/P/x.pt" in text
    assert "projects/P/artifacts/dev/generated_models/z/logs/missing.pt" in text        # the traceback too
