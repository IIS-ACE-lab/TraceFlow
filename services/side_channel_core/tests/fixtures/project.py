# services/side_channel_core/tests/fixtures/project.py
"""
A repository-shaped temporary root holding the fixture projects (tests/fixtures/projects/<name>), so a test
reads a project without the checkout's projects/ or the projects its master.yaml registers.

    <root>/services/...                      linked to the checkout's services/, except
    <root>/services/side_channel_core/config a copy whose master.yaml registers the fixture projects alone
    <root>/projects/<name>/                  copied from tests/fixtures/projects/<name>

The code under test is pointed at it by SCC_CONFIG_DIR, PROJECTS_ROOT and WORKSPACE_ROOT (utils/config_loader.py,
utils/config_freeze.py, utils/path_utils.py). A data entry's database resolves through the linked
services/side_channel_core/data, so a test that needs one still finds it, or skips when it is not downloaded.

    install(monkeypatch, tmp_path)            pytest: build, set the variables, patch the module constants
    python -m services.side_channel_core.tests.fixtures.project <root> [<name> ...]
                                              build and print the variables as JSON (the panel's node tests)
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

import yaml

FIXTURES = Path(__file__).resolve().parent
REPO = FIXTURES.parents[3]
SCC = REPO / "services" / "side_channel_core"
DEFAULT = ("ASCAD_FIXTURE",)
# modules that bind master.yaml's folder and the projects folder when they are imported
_BOUND = ("utils.config_loader", "services.side_channel_core.utils.config_loader",
          "sca.test_request", "services.side_channel_core.src.sca.test_request")


def build(root: Path, projects=DEFAULT) -> dict[str, str]:
    """Lay out <root> (see the module docstring); the environment that points the code at it."""
    root = Path(root)
    services, scc = root / "services", root / "services" / "side_channel_core"
    scc.mkdir(parents=True)
    for child in (REPO / "services").iterdir():
        if child.name != "side_channel_core":
            (services / child.name).symlink_to(child)
    for child in SCC.iterdir():
        if child.name != "config":
            (scc / child.name).symlink_to(child)
    shutil.copytree(SCC / "config", scc / "config", ignore=shutil.ignore_patterns("__pycache__"))
    master_path = scc / "config" / "master.yaml"
    master = yaml.safe_load(master_path.read_text(encoding="utf-8")) or {}
    entries = yaml.safe_load((FIXTURES / "master_entries.yaml").read_text(encoding="utf-8"))
    master["project"] = [entries[name] for name in projects]
    master["default_project"] = projects[0]
    master_path.write_text(yaml.safe_dump(master, sort_keys=False), encoding="utf-8")
    for name in projects:
        shutil.copytree(FIXTURES / "projects" / name, root / "projects" / entries[name]["root"].strip("/"))
    return {"SCC_CONFIG_DIR": str(scc / "config"), "PROJECTS_ROOT": str(root / "projects"),
            "WORKSPACE_ROOT": str(root), "TRACEFLOW_SEAL_DIR": str(root / "seal")}


def install(monkeypatch, root: Path, projects=DEFAULT) -> Path:
    """build() under <root>, its environment set and the module constants bound to it patched (monkeypatch
    undoes both). Returns <root>."""
    for name in _BOUND:                 # imported first, so a module imported now keeps the checkout's values
        try:
            importlib.import_module(name)
        except ImportError:
            pass
    env = build(root, projects)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    for module in list(sys.modules.values()):
        for attr in ("SCC_CONFIG_DIR", "PROJECTS_ROOT"):
            if isinstance(getattr(module, attr, None), Path):
                monkeypatch.setattr(module, attr, Path(env[attr]))
    return Path(root)


def project_root(root: Path, name: str = DEFAULT[0]) -> Path:
    return Path(root) / "projects" / name


def _planned(monkeypatch, project, name, model_id, dataset, attack_byte, env, edit) -> dict:
    """The first sweep combination of the project's params.yaml for MODEL_ID and DATASET, named and hashed as
    the planner does (utils/sweep_engine._scc_identity), its paths resolved as training resolves them."""
    import copy

    from services.side_channel_core.utils.config_loader import get_project_config
    from utils import sweep_engine
    from utils.path_utils import resolve_paths_dict

    cfg = get_project_config(project, validate_data=False)
    base = copy.deepcopy(cfg)
    base["model_id"] = model_id
    base["data"] = {"name": dataset, **cfg["data"][dataset]}
    base["sca"]["attack_byte"] = [attack_byte]
    if edit is not None:
        edit(base)
    monkeypatch.setattr(sweep_engine, "generate_unique_model_name", lambda used: name)    # funny-words not needed
    sweep = next(sweep_engine.generate_param_combinations(base))
    run_cfg, model_name, model_hash = sweep_engine._scc_identity(sweep, base, Path(cfg["project"]["root"]), model_id, env)
    run_cfg["model_hash"], run_cfg["model_name"] = model_hash, model_name
    run_cfg["paths_abs"] = resolve_paths_dict(run_cfg["paths"], run_cfg, inject=True, mkdir=False)
    return run_cfg


def _register(run_cfg: dict, **fields) -> None:
    """The run's run_registry.json entry (DONE), with fields."""
    from utils import sweep_engine

    root = Path(run_cfg["project"]["root"])
    registry = sweep_engine.load_registry(root, heal=False)
    registry[run_cfg["model_hash"]] = {
        "model_name": run_cfg["model_name"], "model_id": run_cfg["model_id"], "status": "DONE", "env": run_cfg["env"],
        "path": f"{root.name}/artifacts/{run_cfg['env']}/generated_models/{run_cfg['model_name']}", **fields}
    sweep_engine.save_registry(registry, root)


def done_run(monkeypatch, *, project: str = DEFAULT[0], name: str = "fixture_run", model_id: str = "ASCAD_MLPbest",
             dataset: str = "ascad", attack_byte: int = 2, env: str = "dev", edit=None) -> tuple[dict, str]:
    """A DONE run of an installed fixture project as the planner makes it (_planned): its params_out snapshot
    (data_reproducibility.write_params_snapshot) and its run_registry.json entry. Nothing is trained: no weights,
    no metrics. edit(base_cfg) may change the file's config before it is planned. (run_cfg, model_hash)."""
    from utils.data_reproducibility import write_params_snapshot

    run_cfg = _planned(monkeypatch, project, name, model_id, dataset, attack_byte, env, edit)
    write_params_snapshot(run_cfg, Path(run_cfg["paths_abs"]["params_out"]))
    _register(run_cfg)
    return run_cfg, run_cfg["model_hash"]


def ascad_database(path: Path, n_profiling: int = 64, n_attack: int = 60, length: int = 700, seed: int = 0) -> Path:
    """A small synthetic database in the ASCAD format (Profiling_traces / Attack_traces: traces, labels =
    Sbox[p[2] ^ k[2]], metadata) with random traces: it carries no leakage, only the file's structure."""
    import h5py
    import numpy as np

    from sca.leakage_models import build_label_table

    rng = np.random.default_rng(seed)
    meta_type = np.dtype([("plaintext", np.uint8, (16,)), ("ciphertext", np.uint8, (16,)), ("key", np.uint8, (16,)),
                          ("masks", np.uint8, (18,)), ("desync", np.uint32)])
    key = rng.integers(0, 256, 16, dtype=np.uint8)
    with h5py.File(path, "w") as handle:
        for group, n in (("Profiling_traces", n_profiling), ("Attack_traces", n_attack)):
            meta = np.zeros(n, dtype=meta_type)
            meta["plaintext"] = rng.integers(0, 256, (n, 16), dtype=np.uint8)
            meta["ciphertext"] = rng.integers(0, 256, (n, 16), dtype=np.uint8)
            meta["key"] = key                                     # one fixed key (ASCAD fixed-key)
            meta["masks"] = rng.integers(0, 256, (n, 18), dtype=np.uint8)
            g = handle.create_group(group)
            g["traces"] = rng.integers(-128, 128, (n, length), dtype=np.int8)
            g["labels"] = build_label_table("ID")[meta["plaintext"][:, 2], meta["key"][:, 2]].astype(np.uint8)
            g["metadata"] = meta
    return Path(path)


def trained_run(monkeypatch, database: Path, *, project: str = DEFAULT[0], name: str = "fixture_trained",
                model_id: str = "ASCAD_MLPbest", env: str = "dev", n_profiling: int = 64, n_attack: int = 60) -> tuple[dict, str]:
    """A finished, untrained run of an installed fixture project on a synthetic database (ascad_database): planned
    as _planned (PyTorch, on the CPU, without cross-validation, on the database's traces), its snapshot and data
    splits written by data_reproducibility.prepare_artifacts_data, its initial weights published as the final
    checkpoint with its manifest (epoch_utils._save_model_atomically, checkpoint_policy.write_checkpoint_manifest),
    named in model_name_map.json and run_map.jsonl, registered DONE with a validation key-recovery outcome and its
    report. (run_cfg, model_hash)"""
    import torch

    from core.model import build_model
    from services.side_channel_core.utils.model_naming import _load_mapping, _save_mapping
    from utils.checkpoint_policy import checkpoint_paths, write_checkpoint_manifest
    from utils.data_reproducibility import prepare_artifacts_data
    from utils.epoch_utils import _save_model_atomically
    from utils.path_utils import resolve_path
    from utils.run_map import upsert_run_map_entry
    from utils.seal import seal_json_obj

    def edit(base):
        base["deep_learning"]["framework"] = "pytorch"
        base["device"] = "cpu"
        base["cross_validation"]["enabled"] = False
        base["data"].update(database=str(database), profiling_range=[0, n_profiling], attack_range=[0, n_attack],
                            validation_range=[0, n_attack // 3], test_range=[n_attack // 3, n_attack])

    run_cfg = _planned(monkeypatch, project, name, model_id, "ascad", 2, env, edit)
    root, model_name, model_hash = Path(run_cfg["project"]["root"]), run_cfg["model_name"], run_cfg["model_hash"]
    prepare_artifacts_data(run_cfg)
    torch.manual_seed(int(run_cfg["seed"]))
    model = build_model(run_cfg, run_cfg["model_id"])
    paths = checkpoint_paths(run_cfg, model_name=model_name)
    _save_model_atomically(model=model, path=paths.final_epoch)
    epochs = int(run_cfg["trainer"]["epochs"])
    write_checkpoint_manifest(
        cfg=run_cfg, model_name=model_name, model_hash=model_hash, validation_checkpointing=False, monitor_metric=None,
        monitor_mode=None, best_epoch=None, best_score=None, epoch_checkpoint=None, best_validation_checkpoint=None,
        final_epoch=epochs, final_checkpoint=paths.final_epoch, epochs_configured=epochs,
        execution={"type": "standard"})            # what a run without cross-validation publishes
    _save_mapping(root, {**_load_mapping(root), model_hash: model_name})
    upsert_run_map_entry(root, model_hash=model_hash, model_name=model_name, model_id=model_id,
                         sampled=run_cfg["sampled"], status="DONE", env=env)
    import h5py

    with h5py.File(database, "r") as handle:
        true_key = [int(b) for b in handle["Attack_traces"]["metadata"]["key"][0]]
    guessed = [*true_key[:2], (true_key[2] + 1) % 256, *true_key[3:]]          # byte 2 missed: not recovered
    _register(run_cfg, true_key=true_key, recovered_key=guessed, key_recovered=False, recovered_key_rank=7)
    report = Path(resolve_path(run_cfg["paths"]["key_recovery"], run_cfg, model_name=model_name)) / "validation_best.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    body = {"trace_population": {"used": n_attack // 3}, "target": {"keyspace_size": 256},
            "recovery": {"recovery_rank": 1}, "key": {"stable_recovery_required": True}}
    report.write_text(json.dumps(seal_json_obj(body, report)), encoding="utf-8")
    return run_cfg, model_hash


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1]), tuple(sys.argv[2:]) or DEFAULT)))
