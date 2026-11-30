# services/side_channel_core/tests/unit/test_set_aside_sealed_run.py
"""A run folder sealed by another key (a shipped example run) is moved aside before this machine writes a run
into it: re-running it with FORCE=1 failed with TamperedArtifactError on the shipped signed histories (2026-11-27)."""

import yaml

from utils import artifact_utils as au
from utils import seal


def _run(tmp_path, key):
    run = tmp_path / "P" / "artifacts" / "dev" / "generated_models" / "runA"
    (run / "config").mkdir(parents=True)
    (run / "metrics").mkdir()
    if key:
        (run / "device.yaml").write_text(yaml.safe_dump(
            {"run_device": {"kind": "cpu", "artifact_seal": {"version": 1, "key": key, "since": 0}}}))
    else:
        (run / "device.yaml").write_text(yaml.safe_dump({"run_device": {"kind": "cpu"}}))
    (run / "config" / "runA_params.yaml").write_text("model_name: runA\n")
    (run / "metrics" / "history.jsonl").write_text('{"epoch": 1}\n')
    return run


def test_a_run_sealed_by_another_key_is_moved_aside_with_its_files_and_the_snapshot_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "own_key_id", lambda: "b" * 16)
    run = _run(tmp_path, "a" * 16)
    moved = au.set_aside_if_sealed_by_another_key(run, "runA")
    assert moved == tmp_path / "P" / "artifacts" / "dev" / "set_aside" / ("a" * 16) / "generated_models" / "runA"
    assert (moved / "metrics" / "history.jsonl").read_text() == '{"epoch": 1}\n'         # unchanged
    assert seal.run_folder_of(moved / "metrics" / "history.jsonl") == moved              # still a run folder
    assert sorted(p.relative_to(run).as_posix() for p in run.rglob("*")) == ["config", "config/runA_params.yaml"]

    # the same run shipped again and moved again: a second place, the first kept
    run2 = _run(tmp_path / "again", "a" * 16)
    (run2.parent.parent / "set_aside" / ("a" * 16) / "generated_models" / "runA").mkdir(parents=True)
    moved2 = au.set_aside_if_sealed_by_another_key(run2, "runA")
    assert moved2.parent.parent.name == "a" * 16 + "-1"


def test_a_run_of_this_machines_key_or_without_a_key_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "own_key_id", lambda: "a" * 16)
    run = _run(tmp_path, "a" * 16)
    assert au.set_aside_if_sealed_by_another_key(run, "runA") is None
    assert (run / "metrics" / "history.jsonl").is_file()

    unsealed = _run(tmp_path / "old", None)                       # written before seals: no declared key
    assert au.set_aside_if_sealed_by_another_key(unsealed, "runA") is None
    assert (unsealed / "metrics" / "history.jsonl").is_file()

    monkeypatch.setattr(seal, "own_key_id", lambda: None)         # no key on this machine: unsealed runs
    other = _run(tmp_path / "nokey", "c" * 16)
    assert au.set_aside_if_sealed_by_another_key(other, "runA") is None


def test_a_folder_without_device_yaml_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "own_key_id", lambda: "b" * 16)
    run = tmp_path / "P" / "artifacts" / "dev" / "generated_models" / "fresh"
    run.mkdir(parents=True)
    assert au.set_aside_if_sealed_by_another_key(run, "fresh") is None
