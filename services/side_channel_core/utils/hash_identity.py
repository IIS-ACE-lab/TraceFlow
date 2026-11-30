# services/side_channel_core/utils/hash_identity.py
"""
The hash a planned run gets (owner 2026-11-03): editing master.yaml changes no run's hash.

A new run is hashed under rule 2 (model_naming.HASH_IDENTITY): the project's name, scripts and
extra_configs leave the hash. Every run made before keeps its rule-1 hash. A planned config is
therefore looked up three ways, in order, and takes the first hash the project already knows:

    rule 2                       a run made under rule 2
    rule 1, live project block   a run made before rule 2, its master.yaml entry unchanged since
    rule-1 index                 a run made before rule 2 under another project block (the project
                                 renamed, or its script paths changed): each such run's rule-2 hash,
                                 computed from its own snapshot

and is a new rule-2 run when none matches. The config keeps the identity it was found under, so
its snapshot reproduces its hash. The index reads snapshots without their seal check (it only
finds a hash; the run's snapshot is verified when it is loaded) and is kept in memory, never
written.

Author: Shraddha Mishra
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Tuple

import yaml

from services.side_channel_core.utils.logger import get_logger
from services.side_channel_core.utils.model_naming import HASH_IDENTITY, hash_rule, make_experiment_hash, project_identity

logger = get_logger("HashIdentity")

SNAPSHOT_DIGEST_KEY = "snapshot_sha256"      # utils/data_reproducibility.SNAPSHOT_DIGEST_KEY (that module imports this one's users)

_INDEX: Dict[Tuple[str, frozenset], Dict[str, Tuple[str, Dict[str, Any]]]] = {}


def rule2_hash(cfg: Mapping[str, Any], hasher: Callable[[Dict[str, Any]], str] = make_experiment_hash) -> str:
    """The config's hash under rule 2."""
    return hasher({**cfg, HASH_IDENTITY: {"rule": 2}})


def _snapshot_path(cfg: Mapping[str, Any], entry: Mapping[str, Any]) -> Path:
    """A registered run's params_out snapshot, as sweep_test_runner.load_run_snapshot finds it."""
    from services.side_channel_core.utils.path_utils import resolve_path

    lookup = dict(cfg)
    lookup["model_name"] = str(entry.get("model_name") or "")
    lookup["env"] = str(entry.get("env") or cfg.get("env") or "dev")
    return Path(resolve_path(cfg["paths"]["params_out"], lookup))


def rule1_index(cfg: Mapping[str, Any], project_root: Path, registry: Mapping[str, Any],
                hasher: Callable[[Dict[str, Any]], str] = make_experiment_hash) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    """{rule-2 hash: (stored hash, the project block it was made under)} of every registered rule-1 run
    with a snapshot. Built once per registry state."""
    key = (str(Path(project_root).resolve()), frozenset(h for h in registry if not str(h).startswith("_")))
    if key in _INDEX:
        return _INDEX[key]
    index: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for stored, entry in registry.items():
        if not isinstance(entry, dict) or not entry.get("model_name"):
            continue
        path = _snapshot_path(cfg, entry)
        if not path.is_file():
            continue
        try:
            snap = yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            if not isinstance(snap, dict) or hash_rule(snap) != 1 or SNAPSHOT_DIGEST_KEY not in snap:
                continue                          # rule 2 (found by its own hash) or pre-2026-09-29 (no reproducible hash)
            body = {k: v for k, v in snap.items() if k != SNAPSHOT_DIGEST_KEY}
            made_under = (snap.get(HASH_IDENTITY) or {}).get("project") or project_identity(snap["project"])
            index[rule2_hash(body, hasher)] = (str(stored), made_under)
        except Exception as exc:                   # an incomplete or foreign snapshot: not a match for anything
            logger.debug("rule-1 index: %s skipped (%s)", path, exc)
    _INDEX[key] = index
    return index


def resolve_run_hash(cfg: Dict[str, Any], project_root: Path, registry: Mapping[str, Any], mapping: Mapping[str, Any],
                     hasher: Callable[[Dict[str, Any]], str] = make_experiment_hash) -> str:
    """The planned config's hash (see the module docstring); writes its hash_identity into cfg. hasher: the
    caller's make_experiment_hash."""
    if cfg.get(HASH_IDENTITY) is not None:       # decided before: a snapshot, a re-planned run
        return hasher(cfg)
    known = {str(h) for h in registry} | {str(h) for h in mapping}
    h2 = rule2_hash(cfg, hasher)
    if h2 not in known:
        h1 = hasher(cfg)
        if h1 in known:
            cfg[HASH_IDENTITY] = {"rule": 1, "project": project_identity(cfg["project"])}
            return h1
        found = rule1_index(cfg, project_root, registry, hasher).get(h2)
        if found is not None:
            cfg[HASH_IDENTITY] = {"rule": 1, "project": found[1]}
            return found[0]
    cfg[HASH_IDENTITY] = {"rule": 2, **({"distributed_override": copy.deepcopy(cfg["project"]["distributed_override"])}
                                        if "distributed_override" in cfg["project"] else {})}
    return h2
