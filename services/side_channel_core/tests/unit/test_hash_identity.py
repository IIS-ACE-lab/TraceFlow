"""Hash rule 2 and the runs made before it (owner 2026-11-03): editing master.yaml changes no run's hash."""

import copy
from pathlib import Path

import pytest

from services.side_channel_core.utils import hash_identity as hi
from services.side_channel_core.utils.model_naming import HASH_IDENTITY, make_experiment_hash, project_identity
from utils.data_reproducibility import write_params_snapshot
from utils.path_utils import resolve_path


def _cfg(root: Path, name: str = "P") -> dict:
    """A resolved run config of project `name` in a checkout at `root`."""
    scc = root / "services" / "side_channel_core"
    return {
        "env": "dev",
        "seed": 42,
        "device": "cpu",
        "project": {
            "name": name,
            "root": str(root / "projects" / "P"),
            "scripts": {"train": str(scc / "src/sca/train.py"), "test": str(scc / "src/sca/test.py")},
            "distributed_override": {"use": False, "num_gpus": 1},
            "extra_configs": {"graph": "config/graph_config.yaml"},
        },
        "data": {"name": "ascad", "database": str(root / "services/side_channel_core/data/ASCAD.h5"), "profiling_range": [0, 100]},
        "model": {"model_id": "m", "layers": [{"type": "Dense", "units": 10}]},
        "trainer": {"epochs": 1, "learning_rate": 1e-3},
        "sca": {"variant": "fixed_key", "attack_byte": 2, "leakage_model": "ID"},
        "metrics_to_log": ["guessing_entropy"],
        "paths": {"params_out": "artifacts/{{env}}/generated_models/{{model_name}}/config/{{model_name}}_params.yaml"},
    }


@pytest.fixture(autouse=True)
def _workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path))
    hi._INDEX.clear()


def _rule2(cfg: dict) -> dict:
    return {**cfg, HASH_IDENTITY: {"rule": 2}}


def test_rule_2_leaves_out_the_name_scripts_and_extra_configs_but_not_the_gpu_count(tmp_path):
    base = make_experiment_hash(_rule2(_cfg(tmp_path)))
    for edit in (lambda p: p.update(name="Q"),
                 lambda p: p["scripts"].update(train="src/sca/other.py"),
                 lambda p: p["extra_configs"].update(test="config/test_config.yaml")):
        cfg = _cfg(tmp_path)
        edit(cfg["project"])
        assert make_experiment_hash(_rule2(cfg)) == base
    cfg = _cfg(tmp_path)
    cfg["project"]["distributed_override"]["num_gpus"] = 2
    assert make_experiment_hash(_rule2(cfg)) != base
    assert make_experiment_hash(_cfg(tmp_path)) != base                 # rule 1 and rule 2 never share a hash


def test_rule_1_is_the_hash_every_earlier_run_has(tmp_path):
    cfg = _cfg(tmp_path)
    plain = make_experiment_hash(cfg)
    frozen = {**cfg, HASH_IDENTITY: {"rule": 1, "project": project_identity(cfg["project"])}}
    assert make_experiment_hash(frozen) == plain
    renamed = copy.deepcopy(frozen)
    renamed["project"]["name"] = "Q"                                    # the live block changed, the frozen one did not
    assert make_experiment_hash(renamed) == plain


def test_rule_2_keeps_the_gpu_count_it_was_planned_with(tmp_path):
    cfg = _cfg(tmp_path)
    h = hi.resolve_run_hash(cfg, tmp_path / "projects/P", {}, {})
    assert cfg[HASH_IDENTITY] == {"rule": 2, "distributed_override": {"use": False, "num_gpus": 1}}
    cfg["project"]["distributed_override"] = {"use": True, "num_gpus": 4}   # master.yaml edited after the run
    assert make_experiment_hash(cfg) == h


def test_an_unknown_rule_is_refused(tmp_path):
    with pytest.raises(ValueError, match="rule: 1 | 2"):
        make_experiment_hash({**_cfg(tmp_path), HASH_IDENTITY: {"rule": 3}})


def test_a_new_run_is_hashed_under_rule_2(tmp_path):
    cfg = _cfg(tmp_path)
    assert hi.resolve_run_hash(cfg, tmp_path / "projects/P", {}, {}) == make_experiment_hash(_rule2(_cfg(tmp_path)))
    assert cfg[HASH_IDENTITY]["rule"] == 2


def test_a_run_made_before_rule_2_keeps_its_hash(tmp_path):
    h1 = make_experiment_hash(_cfg(tmp_path))
    cfg = _cfg(tmp_path)
    assert hi.resolve_run_hash(cfg, tmp_path / "projects/P", {h1: {"status": "DONE", "model_name": "alpha"}}, {}) == h1
    assert cfg[HASH_IDENTITY] == {"rule": 1, "project": project_identity(_cfg(tmp_path)["project"])}
    assert make_experiment_hash(cfg) == h1


def test_a_renamed_project_finds_its_earlier_runs_through_their_snapshots(tmp_path):
    made = _cfg(tmp_path, name="P")                                    # trained before rule 2, as project P
    h1 = make_experiment_hash(made)
    made.update(model_hash=h1, model_name="alpha")
    write_params_snapshot(made, resolve_path(made["paths"]["params_out"], made))
    registry = {h1: {"status": "DONE", "model_name": "alpha", "env": "dev"}}

    cfg = _cfg(tmp_path, name="P_He")                                  # the same experiment, the project renamed
    assert make_experiment_hash(cfg) != h1
    assert hi.resolve_run_hash(cfg, tmp_path / "projects/P", registry, {h1: "alpha"}) == h1
    assert cfg[HASH_IDENTITY]["project"]["name"] == "P"
    assert make_experiment_hash(cfg) == h1

    other = _cfg(tmp_path, name="P_He")
    other["seed"] = 7                                                   # another experiment: a new rule-2 run
    assert hi.resolve_run_hash(other, tmp_path / "projects/P", registry, {h1: "alpha"}) != h1
    assert other[HASH_IDENTITY]["rule"] == 2


def test_a_decided_identity_is_not_looked_up_again(tmp_path):
    cfg = {**_cfg(tmp_path), HASH_IDENTITY: {"rule": 1, "project": project_identity(_cfg(tmp_path, name="Z")["project"])}}
    assert hi.resolve_run_hash(cfg, tmp_path / "projects/P", {}, {}) == make_experiment_hash(_cfg(tmp_path, name="Z"))
