# TraceFlow — open work

Half-developed features and known loose ends, found while documenting the
repository (2026-09-21). Each entry says what exists, what is missing, and
where to pick up. Paths are relative to the repository root.

**Development status (2026-10-18): the research system is complete for the scope of development.**
TraceFlow trains, attacks, records, judges and draws for all six dataset types (verified end to end
on the CPU and in the GPU container, `services/doc/TUTORIAL.md` §8), refuses every configuration key
no code reads (`utils/config_schema.py`), and starts new projects from generic templates. The entries
below are future work beyond that scope (features the research does not need: AutoMLOps, CI/CD,
dashboards, Kubernetes, key enumeration, cross-device), documented decisions, or loose ends that
affect no run of the current projects. None blocks using TraceFlow. How to change the system:
`services/doc/10_to_the_developers.md`.

Status key: **blocked** = cannot run as wired · **stub** = files exist but are
empty or placeholders · **partial** = runs, but part of the feature is missing ·
**cleanup** = dead or drifted code, no feature work needed.

| # | Area | Status |
|---|---|---|
| 0 | [AutoSearch is not usable (top priority, audit 2026-10-23)](#0-autosearch-is-not-usable-top-priority) | blocked |
| 1 | [AutoMLOps (hypothesis-driven search)](#1-automlops-hypothesis-driven-search) | blocked |
| 2 | [AutoSearch via `make`](#2-autosearch-via-make) | partial |
| 3 | [CI/CD pipeline](#3-cicd-pipeline) | local checks only |
| 4 | [Visualization server, dashboards, CLI](#4-visualization-server-dashboards-cli) | stub |
| 5 | [Multi-host deployment](#5-multi-host-deployment) | not started |
| 6 | [Graph manager: raw export and legacy copy](#6-graph-manager-raw-export-and-legacy-copy) | resolved |
| 7 | [CLI `monitor-cmd` and `infer-cmd`](#7-cli-monitor-cmd-and-infer-cmd) | resolved (removed) |
| 8 | [Key enumeration](#8-key-enumeration) | partial (paused) |
| 9 | [Leakage models and cross-device testing](#9-leakage-models-and-cross-device-testing) | partial |
| 10 | [Image build targets](#10-image-build-targets) | resolved |
| 11 | [Unit tests](#11-unit-tests) | partial |
| 12 | [Config drift and dead keys](#12-config-drift-and-dead-keys) | cleanup |
| 13 | [Dead modules](#13-dead-modules) | cleanup |
| 14 | [Stale paths and comments](#14-stale-paths-and-comments) | resolved (paths) |
| 15 | [Host setup script](#15-host-setup-script) | partial |
| 16 | [Upstream ASCAD scripts](#16-upstream-ascad-scripts) | cleanup |
| 17 | [Reporting and lifecycle decisions (audit 2026-09-24)](#17-reporting-and-lifecycle-decisions-audit-2026-09-24) | partial |
| 18 | [Model specification (audit 2026-09-29)](#18-model-specification-audit-2026-09-29) | partial |
| 19 | [Cross-validation figures average unchecked fold directories](#19-cross-validation-figures-average-unchecked-fold-directories) | resolved |
| 20 | [Checkpoint save errors are swallowed](#20-checkpoint-save-errors-are-swallowed) | resolved |
| 21 | [Per-dataset sweep lists](#21-per-dataset-sweep-lists) | resolved |
| 22 | [Disjoint validation attacks under cross-validation](#22-disjoint-validation-attacks-under-cross-validation) | resolved |
| 23 | [Rank crossings on tied true keys](#23-rank-crossings-on-tied-true-keys) | partial |
| 24 | [SCA and DL design follow-ups (assessment 2026-09-29)](#24-sca-and-dl-design-follow-ups-assessment-2026-09-29) | partial |
| 25 | [Pooling types that the layer accepts but cannot build on 1-D traces](#25-pooling-types-that-the-layer-accepts-but-cannot-build-on-1-d-traces) | resolved |
| 26 | [Follow-ups of the dataset and configuration work (2026-10-18)](#26-follow-ups-of-the-dataset-and-configuration-work-2026-10-18) | partial |
| 27 | [Assessment follow-ups (2026-10-21)](#27-assessment-follow-ups-2026-10-21) | partial |

---

## 0. AutoSearch is not usable (top priority)

**Owner's ruling (2026-10-23):** the first thing to take up after the current
experiments; nothing else in this file ranks above it. Until then AutoSearch stays
disabled in every project (`auto_search.yaml` `enabled: false`) and no result may be
described as a Bayesian or an automated search.

**What the second audit round (2026-10-23) established, each reproduced:**
- `method: bo` walks the grid in order below 100k points: `optuna_lite` falls back to
  grid sampling, and `tell(state=DONE)` is rejected by the engine, so no trial result
  ever reaches the sampler (see [TraceFlow Optuna AutoSearch status] in the memory of
  2026-10-17 as well).
- The objective is read from a history file that cross-validated runs never write
  (`utils/scc_bridge_lite` reads `validation` rows; CV runs record
  `cross_validation` aggregates), so every trial is scored as failed and retrained.
- The search space has no data-entry dimension: every trial trains on the one
  `DATASET` of the command line; the per-entry attack byte is taken from
  `dataset_types.project_attack_byte`.
- The search space of every model is cross-multiplied with every other model's
  (`search_space` lists are joined, not scoped by `model_id`).

**Pick up at:** `services/mlops/core/optuna_lite.py` (`tell`, the sampler fallback),
`services/side_channel_core/utils/scc_bridge_lite.py` (the objective: read the
`cross_validation` aggregate of a CV run, the `validation` history otherwise),
`core/optuna_lite_entry.py` (scope `search_space` by `model_id`, add the data entry
as a dimension), then §2 below (`SEARCH=1` under `make`).

## 1. AutoMLOps (hypothesis-driven search)

**Exists:** `services/mlops/core/auto_mlops.py` with `context.py`,
`hypothesis_selector.py`, `auto_params_emitter.py`, `benchmark_runner.py`,
`metrics_reader.py`, `training_launcher.py`,
`adapters/disk_registry_backend.py`; the `HY=H1…H4` rules in the `Makefile`;
the `auto_mlops` block in `services/side_channel_core/config/master.yaml`
(marked "FEATURE UNDEVELOPED").

**Missing / blocking:**
- `services/mlops/utils/auto_config.py:239` — `MLOpsConfig()` without
  `core_cfg` imports `.utils.administration.federation_config_loader`,
  which is not in this repository.
- `services/mlops/utils/runner.py` needs `--project` or
  `AUTO_MLOPS_PROJECT` / `PROJECT_NAME`; `scripts/orchestrator_auto_mlops.sh`
  passes only `--master-yaml` and exports `PROJECT`.
- `services/mlops/utils/hashing.py` is a stub ("NEED TO DEVELOP CONTENTS").
- `config/meta_mlops.yaml` names `services/mlops/state/` paths that do not exist.

**Pick up at:** make `auto_config.py` build its config from
`utils/config_loader.get_project_config` (drop the  fallback), then pass
`--project "$PROJECT"` from `run_auto_mlops()` in
`services/side_channel_core/scripts/orchestrator_auto_mlops.sh`. Start with one
hypothesis (H1) end to end before wiring `hypothesis_selector.py`.

**Also blocked at import:** `services/mlops/core/auto_mlops.py` imports
`AutoConfig` from `services/mlops/utils/auto_config.py`, which defines no such
class (the module exposes loader functions only), so `import
services.mlops.core.auto_mlops` fails before any hypothesis logic runs.

## 2. AutoSearch via `make`

**Exists and runs:** `orchestrator_auto_mlops.sh` → `core/optuna_lite_entry` →
`core/optuna_lite` + `optuna_engine` → `utils/scc_bridge_lite` (train, test,
key-recovery summary) → `utils/zombie_reaper`.

**Missing:**
- `SEARCH=1` does nothing under `make orchestrate`: the `Makefile`
  `run-stack` target (`RUN_ENV_NAMES`, the variables `podman run` passes)
  forwards `MLOPS` but not `SEARCH`. Today AutoSearch is selected only through
  `master.yaml`.
- `projects/ICSP/config/auto_search.yaml`: `tracking.clearml.enabled` is read
  by no code (ClearML is configured by `visualization.clearml` in
  `master.yaml`); the comment `engine: # optuna | random` is wrong —
  `optuna_lite` accepts only `optuna`; random search is `method: rs`.
- `services/mlops/utils/brakes.py` is never imported although the
  `optuna_lite.py` docstring says signals are delegated to it.

**Pick up at:** add `SEARCH` next to `MLOPS` in the `run-stack` recipe's export and
`RUN_ENV_NAMES`; then fix the two `auto_search.yaml` comments.

## 3. CI/CD pipeline

**Local checks only.** The repository runs no CI service (no GitHub Actions). Before a merge,
`services/side_channel_core/scripts/run_cicd.sh` runs the checks on any machine
(`bash services/side_channel_core/scripts/run_cicd.sh [unicode|unit|panel]`): the hidden-Unicode check
(`services/side_channel_core/scripts/check_hidden_unicode.py`), the unit tests and the TraceFlow Monitor panel
tests, with no GPU, dataset or container. No test reads `projects/`:
the tests build their project from `services/side_channel_core/tests/fixtures/` in a temporary folder. The old
placeholder stages (`services/side_channel_core/ci_cd/`, `config/pipeline_config.yaml`) are no longer used.

**Not covered:** building the training image (`make build-image`) and GPU or dataset runs; the example projects
are checked by their own runs (`projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_*`).

## 4. Visualization server, dashboards, CLI

**Exists and runs:** only `services/visualization/clearml/clearml_tracker.py`,
`utils/ensure.py`, `utils/helpers.py` (imported by `train.py` / `test.py`).

**Stub:** every file in `services/visualization/{cli,ingest,mobile,reports,schemas,server,server/routes,server/security,web}/`
and `utils/{io,jsonl,paths,time}.py` is 0 bytes; no Make target. The
dashboard settings (`visualization.ui.*`, `graph_manager.ui`) were removed from
`master.yaml` on 2026-10-19: the TraceFlow Monitor is TraceFlow's UI.
`utils/get_clearml_scope.py` is not called; `clearml/clearml_smoke_test.py` is
a manual tool. `deployment/docker/nginx/clearml-global.conf` is not mounted.

**Pick up at:** a web dashboard, if one is wanted beside the TraceFlow Monitor
(declare its host/port in `master.yaml` and `config_schema.MASTER` again); build it in `server/` reading the
registries (`artifacts/run_registry.json`, `test_registry.json`) and the run
folders (as `services/model_judge/run_reader.py` does) and add a
`make dashboard` target.

## 5. Multi-host deployment

Training runs on one host: rootless podman, started by the `Makefile`'s `run-stack`. There is no
deployment to several hosts (a Helm chart, Kubernetes manifests).

**Pick up at:** only if multi-host training is planned. Write the chart or manifests from `run-stack`
(the same variables, the mounts as persistent volumes, the GPU as a resource).

## 6. Graph manager: raw export and legacy copy

- ~~`raw_exporter.py` is imported nowhere~~ Resolved 2026-10-20: with
  `export.save_raw_plot_data: true`, `plotters.save_figure` writes
  `raw_plot_data/<figure>.json` beside every figure (exactly what it draws:
  every line's x/y, every bar, legend, labels, limits, scales) and
  `GraphManager.execute` the job's `raw_plot_data/manifest.json`.

## 7. CLI `monitor-cmd` and `infer-cmd`

Resolved 2026-10-20: both commands are removed from `src/core/cli.py`. A run's
live metrics are `python -m core.monitor --run-dir <run>` (and the TraceFlow
Monitor's [Running] list). Inference without labels stays future work:
implement `src/sca/inference.py` (load a model from its snapshot as
`src/sca/test_request.py` does) and a command for it.

## 8. Key enumeration

**Status:** development paused by decision (the paper uses TraceFlow to
reproduce published results instead). Modes: `local_hamming`,
`neighbour_sweep`, `support_weighted`, `comparison`; `best_rank` retired;
fails fast with cross-validation.

**Known issue:** `support_weighted` can bury the AI's top-1 candidate below
enumerated ones (reported, not fixed).
**Pick up at:** `services/side_channel_core/src/sca/key_enumeration.py`
(candidate ordering) with `tests/unit/test_key_enumeration.py`.

## 9. Leakage models and cross-device testing

- `src/sca/leakage_models.py:699` — HD leakage model: "add HD only after
  defining the exact state transition required by the target".
- `src/sca/train.py:65` — cross-device / cross-key testing.
  **Pick up at:** `make test` re-tests a model on its own training
  parameters (`src/sca/test_request.py`). Cross-device / cross-key testing
  needs a separate request type that names the other database (and its
  `sca.variant` / key metadata), builds its attack set under the model's
  data contract (`utils/data_split.py`: `_ensure_complete_dataset`,
  `_write_split_file`), and records it apart from the model's own test so
  the run's test row and `metrics/key_recovery/test.json` keep the
  same-parameter result.

## 10. Image build targets

**Resolved 2026-10-23:** `build-image` passes `--target $(ENV)` (the Dockerfile stages
are named dev, staging, prod), compose binds `services/visualization`,
`services/graph_manager` and `services/model_judge` beside `side_channel_core` and
`mlops`, and the container runs as the host user (`user: "${USER_ID}:${GROUP_ID}"`),
not root. A dev image built before this date is the prod stage: `FORCE=1` rebuilds it
(the tag changes with the commit anyway). Since 2026-11-26 there is no compose file:
`make run-stack` starts the container with rootless `podman run` (the same mounts and
variables, `--userns=keep-id`), and no target calls `sudo`. The notes below record what was wrong.

The `Makefile` built without `--target`, so the last Dockerfile stage
(`prod`, `COPY . /app`, filtered by `.dockerignore`) is built for every ENV;
the `dev` and `staging` stages are unused. `services/visualization` is not
bind-mounted, so dev containers use the copy baked into the image. (Fixed
2026-10-18: the Dockerfile's `PYTHONPATH` and `SCC_MASTER_YAML` carry the `/app`
prefix compose uses; the image's clock is `master.yaml` `timezone`, set by
`utils/timestamps.py`; PyTorch and `requirements.txt` install in one pip resolution.)
(Both were fixed on 2026-10-23.)

## 11. Unit tests

`services/side_channel_core/tests/unit/`: `test_data_loader.py`,
`test_train.py`, `test_utils.py` are empty; `tests/integration/` is empty;
`tests/dummy_project/` was referenced by nothing and is removed. The `Makefile` `lint` target
passes `services.side_channel_core/src` (dot instead of slash) to pylint.
`test_model.py` covers the layer builder and the initialisers,
`test_final_models.py` the named architectures.
**Pick up at:** a test that builds every `model:` block of
`projects/<PROJECT>/config/params.yaml` under ID and HW (done by hand on
2026-09-29 for one project's `params.yaml` and `params2.yaml`, 0 failures); fix the `lint`
paths.

## 12. Config drift and dead keys

- Since 2026-10-18 a key no code reads fails with `ConfigError` (`utils/config_schema.py`), so
  `validation.rank_max_traces` is refused (a project may keep it only as a comment).
  One key no code reads is still allowed, because projects set it (the blueprint and the example projects too):
  `metrics_cfg.lm_enabled` (`metrics_cfg` joins the run hash whole: removing it from
  `projects/<PROJECT>/config/params.yaml` changes every hash of that project's runs).
  `validation.rank_seed` was removed 2026-10-20 from the project configs (`params.yaml`; a `params2.yaml` itself was deleted, unused),
  ICSP, the blueprint and the schema; not hashed (elephant_donuts' snapshot hashes to its recorded
  `ee59d8bd` with and without it), and run snapshots that hold it still load (the key check reads
  params.yaml, not snapshots). `key_recovery_reporting.top_k_candidates` is read (`src/sca/rank_curve.py`).
- (Fixed 2026-10-18: `config/blueprint/graph_config.yaml` is a generic `jobs` template.)
- `config/blueprint/model_config.yaml` loads into `cfg["extras"]["model_config"]`, read by nothing.
- `config/architectures/*` is read by nothing; `multi_resnet.yaml` is empty.
- `infra/environment/system_conda.txt` (moved from `config/`) lists the conda packages of the old Python 3.10 env; nothing reads it.
- A re-test adds a row to `metrics/attack_metrics/scalars/<model>_metrics_test_history.jsonl`
  instead of replacing it.

**Pick up at:** decide `metrics_cfg.lm_enabled` (keep, or drop it with a new hash for every run)
and remove `validation.rank_seed` from the project, the blueprint and `PARAMS` together.

## 13. Dead modules

Removed on 2026-09-25 (recoverable from git history): `utils/cli_flags.py`,
`utils/encryption.py`, `utils/terminal_config_theme_demo.py`,
`src/sca/metrics_graphs.py` in `services/side_channel_core/`; `core/{resume,materialize_model,optuna_runner_backup}.py`,
`adapters/side_channel_backend.py`, `contracts/trial_spec.py`,
`utils/{brakes,run_lock,exceptions,io,time}.py`, `schemas/{hypothesis,paths}.py`
in `services/mlops/`; the empty placeholder modules under
`services/visualization/{cli,ingest,reports,server/security}/` (their
`README.md` files describe the intended feature, see §4). Unused imports and
unreferenced functions were pruned in the same pass.

Still present and deliberately kept: every file under
`services/side_channel_core/scripts/` (the orchestrator shell family),
`utils/tree_view.py` (generates `Traceflow_tree.md`), `visualization/clearml/clearml_smoke_test.py` (manual
ClearML check), the AutoMLOps modules of §1.

## 14. Stale paths and comments

- ~~Absolute paths from older checkouts~~ Resolved 2026-10-20: no tracked file holds a
  home-directory path. The docs, the ClearML guide and `utils/tree_view.py` (the
  folder is relative to where it runs) use relative paths; `environment_dev.yaml` has no
  `prefix`.
- Header comments naming the wrong file: `mlops/contracts/trial_spec.py`,
  `visualization/clearml/clearml_smoke_test.py`, `clearml_tracker.py` (also
  shows an old flat config), `mlops/core/optuna_runner_backup.py`;
  (`readme_clear_ml_setup.md` uses relative paths since 2026-10-20.)
- `clearml_tracker.py` resolves a relative `clearml_env_file` against `/app`
  (container only).

## 15. Host setup script

`services/side_channel_core/infra/environment/setup_sca_env.sh`: `conda create -n sca -y`
replaces an existing environment without asking; the environment-file
overwrite prompt (`read -p`) blocks unattended runs. (Fixed 2026-10-12: the
host now installs the image's cu128 wheels, and the apt retry runs the second
`apt-get update` only when the first fails.)
**Pick up at:** check `conda env list` first and ask before recreating; take a
`--yes` flag for the prompt. Troubleshooting: `services/doc/01_setting_up_the_sca_environment.md`.

## 16. Upstream ASCAD scripts

`services/side_channel_core/data/ASCAD/ASCAD_generate.py` (lines 146, 167,
242, 341, 344) and `ASCAD_test_models.py` (328, 331) carry the original
ANSSI TODO/FIXME notes (parameter sanity checks, ciphertext entry, `eval()`).
These are upstream reference scripts; TraceFlow does not import them.

## 17. Reporting and lifecycle decisions (audit 2026-09-24)

Known behaviours that are deliberate today but that a reader of the numbers
should know about, and what to change if they are not wanted.

- **Key enumeration headline on test is a best-of-two.**
  `utils/key_enumeration_helper.py` `_apply_reported_rank` reports
  `min(model rank, enumeration position)` on the *test* split, chosen with the
  test key, so `key_rank_reported` / `key_recovery` can only be as good as the
  better of the two on test (optimistic). Fix: report only the
  validation-selected strategy's rank on test (`enumeration_position` when an
  algorithm was selected, `final_true_key_rank` when the model was), keep both
  raw numbers, and update `tests/unit/test_key_enumeration.py` (lines 68-85
  codify the current rule). Enumeration is off in the example projects; this only
  affects projects that enable it. **Pick up at:** `_apply_reported_rank`,
  `_enrich_report`; `src/sca/key_recovery.py` `key_recovery_outcome`.
- **Snapshot replay overwrites the original run's published results.**
  `scripts/orchestrator_rerun.sh` redirects the artifact paths of a replay but
  not `paths.key_recovery` or `paths.cross_validation`, so a
  `RERUN_EXPERIMENT` replay replaces the registered run's key-recovery
  reports and CV outputs with no record of the substitution. This is the
  current design. To change it: override those two paths to the rerun root
  (as the artifact paths already are) or give replays a suffixed
  `model_hash` in the registries.
- **Model judge may rank on the test set.** `model_judge.py` only warns when a
  ranking item uses `process: test`; the shipped `model_judge.yaml` files are
  smoke tests, not the paper's selection rule. Select on
  `cross_validation.*` (CV on) or `validation.*` (CV off) for any reported
  result.
- **Non-CV validation comes from the attack pool.** `utils/data_split.py`
  carves `val.h5` and `test.h5` from disjoint `Attack_traces` ranges, so
  without CV the checkpoint-selection traces share the attack key. Standard
  for ASCAD fixed-key; a `validation_source: profiling` option would be
  needed for cross-key datasets.
- **Experiment identity includes `perform_attack.*` and `evaluation.*`**
  since 2026-09-24 (`utils/model_naming.py`), because they decide which
  weights are tested and how the reported GE is computed. Every hash
  computed before that date differs from the hash the same `params.yaml`
  produces now; older registry entries are therefore not matched as "done".
  Since 2026-09-28 the hash also covers `metrics_cfg`,
  `validation.{rank_step, rank_eval_interval}`,
  `key_recovery_reporting.{recovery_rank, require_stable_recovery}` and
  `device`, which changed every hash once more. On 2026-09-29 the hash
  became layout-independent (SYS-05, below), a third change of every hash.
- **The code version is not recorded.** No git commit is stored in the
  experiment hash, the `params_out` snapshot or the registry rows, so a row
  written before a rank or training fix (e.g. 8863e3a, 109c7ed) cannot be told
  apart from one written after it, and `model_judge` ranks them together.
  Fix: store `git describe --always --dirty` in the snapshot and in every
  `run_registry.json` row, and refuse (or flag) comparisons across commits. Whether it also joins
  the hash is a separate decision (it would make every commit a new
  experiment). **Pick up at:** `utils/model_naming.py`, the `params_out`
  writer.
- **Unit tests** cover the rank arithmetic, stable crossings and scheduler
  rules (`tests/unit/test_inference.py`, `test_final_rank.py`), model
  construction (`test_model.py`, `test_final_models.py`) and targeted
  training-loop paths (`test_final_cv.py`: epoch errors, the refit is never
  attacked); the data split and an end-to-end training run are still
  untested (see §11).

### Added on 2026-09-29

Identity, snapshots and names:

- **Experiment identity is layout-independent (SYS-05).**
  `make_experiment_hash` no longer hashes `project.root`. `project.scripts`,
  the distributed scripts and `data.database` are hashed relative to the
  project or workspace root (`utils/model_naming.py`, `utils/path_utils.py`
  `to_portable_path`), so a host checkout anywhere, the container's `/app`
  and a reloaded `params_out` snapshot give one hash. Registry entries
  written before 2026-09-29 are therefore no longer matched by the planner.
  Their snapshots have no `snapshot_sha256`: `make test` accepts them with a
  WARNING, but retry/resume/`FORCE` refuses to re-train them under the old
  hash; re-run them as new experiments (`make delete_database ...
  CONFIRM=1`, then `make orchestrate`). An absolute `data.database` outside
  the checkout is still hashed as written.
- **`params_out` snapshots are verified (SYS-28).** They are written
  atomically and start with `snapshot_sha256`. Loaders refuse a truncated or
  edited snapshot, and `verify_snapshot_identity` recomputes `model_hash`
  from it with the live `master.yaml` project block. Editing a project's
  `scripts:` in `master.yaml` therefore changes every hash and blocks
  retries and tests of runs trained before the edit until it is reverted.
  That is deliberate: scripts are part of the identity. The live
  `params.yaml` is no longer copied into the run's `data/` (SYS-29).
- **A missing `model_name_map.json` renames established runs.** A damaged
  map raises (SYS-10), but a deleted one is still read as empty. The planner
  then gives registered hashes new names and repoints their registry
  entries. Fix: for hashes already in `run_registry.json`, take `model_name`
  from the registry (`utils/sweep_engine.py`,
  `utils/cli_helpers.py` `resolve_registered_run_cfg`).
  **Pick up at:** `sweep_engine.determine_run_identity`.
- **A deleted run's name can be issued again (SYS-08 follow-up).**
  `delete_database` drops the name from `model_name_map.json` and
  `done_model_names.yaml`, so a later run may receive it, and a graph job that
  lists the name then binds to the new run. The
  `series model_name=... model_hash=...` log line shows which run was bound;
  listing the hash pins it. Options: tombstones for deleted names in
  `model_name_map.json`, or names derived from the hash.
- **Graph jobs plot runs that are not DONE (SYS-08 follow-up).** The owner
  ruled that any hash in `run_registry.json` may be plotted, so a training
  status other than DONE is warned about, not refused. Decide whether paper
  figures should require DONE (e.g. a per-job flag), and consider writing
  each series' `model_hash` into a figure sidecar (`raw_exporter.py`, §6).
- **Enabled parent configs are still copied live.**
  `utils/data_reproducibility.py` `_copy_enabled_parent_yaml_files` copies an
  enabled `auto_search` / `auto_mlops` YAML from the project into
  `<run>/data/<parent>.yaml` on every (re)run, the pattern removed for
  `params.yaml`. The snapshot already embeds that payload. Decide whether to
  drop the copy or write it once.

Cross-validation and training:

- **A cross-validated run takes the T + 1 consecutive seeds from `seed`:
  the refit the first, the folds the next T in fold order**
  (`utils/cross_validation.py` `FOLD_SEED_RULE`, `fold_seed`), so no fold
  shares the refit's weight initialisation and data order. Runs of one
  configuration under several seeds (a `seed` list) share seeds unless their
  seeds are at least T + 1 apart; a check for it is planned.
  CV runs registered before 2026-09-29 gave fold 1 the refit's seed; they
  also predate the SYS-05 hash change, so they are not
  re-trained under their old hash. `model_hash` does not encode the
  fold-seed rule, so a later change of the rule would again be invisible in
  the hash: either rerun the CV experiments after such a change or add a
  CV-protocol version to the manifest and the hash.
- **OneCycleLR is rejected under cross-validation (DL-03).** The folds and
  the refit differ in steps per epoch, so one `total_steps` cannot fit both;
  `_validate_cv_training_contract` raises before any fold trains.
  `services/mlops/config/auto_mlops.yaml` still sweeps OneCycleLR, so such
  trials fail fast when CV is on.
- **Training traces are never attacked (STAT-05).** The CV refit and the
  non-CV train pass record loss, accuracy and fit time only; rank metrics
  come from the CV folds (`validation`) and the test. `model_judge` warns
  about a ranking item on a `train` quality metric and lists it as
  `selection_uses_train_quality_metrics`. Registry rows written earlier keep
  their train rank metrics until the model is retrained.
- **`continue_on_epoch_error` is removed (2026-10-23, owner: a nonsense
  setting).** Any epoch error ends the run (SYS-07, SYS-18 no longer arise);
  `config_schema` refuses the key. No run's snapshot held it.
- **CV diagnostics thresholds are not calibrated (STAT-11, STAT-12).**
  `utils/cross_validation_diagnostics.py` `_STABILITY_THRESHOLDS` follow a
  documented rationale (label bits per trace; chance-endpoint std about 74
  ranks), not measured runs: recovered fraction 0.90 for every profile
  (`_STABLE_RECOVERED_FRACTION`), stable / variable endpoint-rank std ID (2,
  16), HW (6, 24), MSB (16, 32). The overfitting tolerance (0.5% of the
  chance cross-entropy) and the 5-epoch tail window are documented choices
  too. Recheck them against
  real 10-fold ASCAD ID/HW/MSB runs and the epoch-to-epoch noise of the
  5,000-trace fold validation loss. Separately, `_rank_contract` silently
  maps an invalid `sca.rank_base` to 1 (pre-existing): raise with a hint, or
  reuse the rank base validated by the rank-curve contract.
- **`utils/label_checks.py` `check_label_integrity` treats an unknown
  leakage model as ID.** Normalise with
  `leakage_models.normalize_leakage_model` and raise on an unknown value.
- **The CV key-recovery summary prints `Report : unavailable` for an
  unattacked test.** With `perform_attack.test.attack_times: 0` it should
  print `not attacked (perform_attack.test.attack_times=0)`
  (`src/sca/key_recovery.py`, TEST section of the combined summary).

Models:

- **`weight_init` is required for strict layer models and applied to named
  architectures (DL-01, DL-08).** A layer model with `strict_graph_args:
  true` (the default) and no `weight_init` is rejected at planning and build
  time. `ResNet50_1D` and `InceptionV3_1D` take `weight_init` after
  construction (zero biases, BatchNorm untouched). `lecun_normal` follows
  Keras >= 2.2.0 (realised std sqrt(1/fan_in)); `lecun_normal_keras` is the
  Keras 2.1.1 rule the paper ran (realised std 0.8796·sqrt(1/fan_in)).
  Keras 2.1.1 variants of `glorot_normal` and `he_normal` are not provided;
  add them if a benchmark needs that facet.
- **ICSP models have no `weight_init`.** In `projects/ICSP/config/params.yaml`
  CNN1 (`strict_graph_args: true`) and MLP1 (strict by default) are now
  rejected. ICSP already fails earlier on obsolete trainer fields; when its
  trainer block is migrated off `trainer.learning_rate` / `loss_reduction` /
  `weight_decay`, also add `weight_init` (`kaiming_uniform` keeps today's
  behaviour) or `strict_graph_args: false`.
- ~~**`tests/dummy_project/data/params.yaml`** uses the legacy
  `{model: {layers: [...]}}` shape without `weight_init`~~ Resolved: `tests/dummy_project/` is removed
  (nothing read it).

Orchestration and registries:

- **`scripts/orchestrator.sh` never reaches its exit-code branches.** It runs
  under `set -euo pipefail`, and `wait "$child_pid"; compose_exit_code=$?`
  ends the script at once on a non-zero orchestrator exit. The exit-3
  ('Retry budget exhausted') and exit-4 ('ALL SCC trials complete' /
  'Nothing left to run') branches, `mark_run_end`, the post-orchestration
  `cleanup.sh` and the `orchestrator.pid` removal never run on exit 1, 3 or
  4; the script's own exit code is still right. Fix:
  `compose_exit_code=0; wait "$child_pid" || compose_exit_code=$?`.
- **`orchestrator.sh` `_mark_interrupted_on_host_exit` marks other
  sessions' runs.** On a child exit of 130/143 or on a trap it marks
  INTERRUPTED/FAILED every active hash of `run_registry`, `test_registry` and
  `run_map` in every ENV, MODEL_ID and session, so a concurrent
  orchestrator's running entries are hit. Scope it to ENV + MODEL_ID +
  `ORCHESTRATOR_SESSION_ID`, matching `run_session_id` in
  `run_registry.json` or `run_map.jsonl` (entries freshly created by the
  planner get `run_session_id` only when `orchestrator.main` marks them
  in progress).
- **`benchmark/` removed (2026-09-30).** `benchmark/registry.jsonl` and
  `cross_validation_registry.jsonl` are no longer written; `make judge` reads
  the run folders (`services/model_judge/run_reader.py`). A `benchmark/`
  directory or a `registry.npy` sidecar left by an earlier run is unused and
  can be deleted by hand; `make delete_database` no longer touches them.
- **Dead or inconsistent code left by the retrain rework.**
  `sweep_engine.determine_run_identity`'s `rerun and pinned_model_hash`
  branch (and the matching mapping overwrite) lost its only caller,
  `retrain_named_models`; remove it after checking ICSP.
  `sweep_engine.update_status` still logs an error and returns for a key
  missing from `run_registry.json`, while `update_test_status` raises
  `KeyError`; raise in both once every caller is confirmed to key by
  `model_hash`. `src/sca/train.py`'s `__main__` loop calls
  `update_status(model_id=..., status=...)`, but the keyword is
  `new_status`, so a standalone `python train.py` raises `TypeError` after
  every run (pre-existing).

Environment:

- **NumPy 2 is required.** `src/sca/metrics.py` (`auc_ge`, `auc_sr`) calls
  `np.trapezoid` (NumPy >= 2.0), and the NumPy-1 builds of h5py,
  scikit-learn, matplotlib, seaborn and tables no longer import in the host
  environment. `services/side_channel_core/config/requirements.txt` then
  required `numpy>=2.2`, `h5py>=3.12`, `scikit-learn>=1.5`,
  `matplotlib>=3.9`, `seaborn>=0.13`, `numba>=0.61.2`, `llvmlite>=0.44.0`
  and `pypdf>=3.4.0` (vector PDF panels in `graph_manager/faceting.py`;
  3.4.0 is the first release with `merge_transformed_page`). Still open:
  - Resolved 2026-10-12 (Python 3.12 move): the lists now live in
    `services/side_channel_core/infra/environment/`; `requirements.txt` pins
    only what the code imports (numpy 2.2.6, h5py 3.14.0, scikit-learn
    1.7.2, matplotlib 3.10.9, pypdf 6.19.0, keras 3.12.4, …) and
    `setup_sca_env.sh` installs from it (no heredoc). TensorFlow, ml-dtypes
    (now only a Keras dependency), shap, seaborn, numba, llvmlite and
    `tables` are no longer listed: TraceFlow imports none of them.
  - `auc_ge` and `auc_sr` have no unit tests. `auc_sr` is an area over trace
    counts (x = `attack_step`..N), in trace units and growing with the
    population, not a value in [0, 1]; normalise it by the x-range if a
    population-independent number is wanted.

## 18. Model specification (audit 2026-09-29)

Decided on 2026-09-29 for a reproduction of Benadjila et al. (JCEN 2020), and disclosed with that study
(where the paper is not explicit, and its known deviations):

- `ASCAD_ResNet50` and `ASCAD_InceptionV3`
  (`src/model_architectures/public_cnn_1d.py`) port the Keras 2.1.1
  `keras.applications` models layer by layer (the paper names Keras 2.1.1,
  §2.4.3 p. 168): one 1-D layer per Keras layer, a 2-D window (a, b) becomes
  max(a, b) taps, TensorFlow SAME padding, Keras BatchNorm defaults (eps
  1e-3, momentum 0.99 = PyTorch 0.01; Inception-v3 without scale), global
  average pooling into one linear layer, Glorot uniform weights with zero
  biases.
- BatchNorm: the Eq. (9) CNNs (`ASCAD_CNNbest`, `ASCAD_CNNbase` and its
  variants) carry it since the 2026-10-12 ruling (Open item 2 below);
  `ASCAD_VGG16` stays without it, as keras.applications VGG16.
- The SNN of Fig. 25 draws its weights from a standard normal, N(0, 1), as
  Sect. C.3.1 p. 184 says (`ASCAD_SNN`, since 2026-10-12); the LeCun-normal
  facets it ran in before are no longer in `params.yaml`.
- `mean_accuracy` is on in `metrics_to_log` Block A. This changes the
  baseline hash; Experiments 1 and 2 predate it (and the SYS-05 hash
  change, §17), so they are re-run as new experiments. Their existing runs
  can still be plotted and tested.

Open:

1. ~~**Optimizer epsilon.**~~ Resolved 2026-10-15: `deep_learning.keras.optimizer_args`
   matches each Keras 2.1.1 update (`keras/optimizers.py` at tag 2.1.1): Adam and
   Adadelta epsilon 1e-8 (the same form in both), RMSprop and Adagrad epsilon 1e-16
   inside the root for 2.1.1's 1e-8 outside it, Adagrad from 0. Every run of that
   reproduction uses these (snapshots checked 2026-10-20).
2. ~~**Optional `ASCAD_CNNbase_bn` sensitivity check (CLAIM-11).**~~ Resolved
   2026-10-12 by owner ruling ("base it on the paper", not the released code):
   every Eq. (9) model in `params.yaml` (`ASCAD_CNNbest`, `ASCAD_CNNbase` and its
   19 variants) is now CONV (no activation) -> `BatchNorm1d` carrying the
   activation -> POOL. BN keeps each framework's own defaults. No separate `_bn`
   model. The hidden dense layers were first affine (lambda, "Ax+B", p. 170);
   since 07755b8 each carries ReLU (Sect. 3.3.4 p. 176 reads the dense layers as
   the QDA part, which stacked affine maps cannot be; the released `cnn_best` has
   Dense(4096, relu) twice). Every CNN/VGG run of that reproduction was trained
   with ReLU dense layers (snapshots checked 2026-10-20).

3. **Fig. 2 ports: alternative mapping.** The max-extent rule enlarges the
   receptive field of Inception's factorised 7-tap pairs: 13, 25 and 15
   samples where the 2-D pairs see 7, 13 and 9 along each axis. A variant
   that treats the trace as a 1×L image (1×n keeps n taps, n×1 becomes 1
   tap) could be offered as an `architecture_args` switch if a reviewer asks.
4. **Re-measure the per-epoch times of `ResNet50_1D` and `InceptionV3_1D`**
   (timed in the reproduction study's run plan). The
   ports are larger than the timed ones: ResNet 16.48 M → 16.51 M
   parameters, Inception 14.3 M → 18.3 M (2048-channel E blocks, four 7-tap
   convolutions in mixed4-7).
5. **CLAIM-02 remainder (owner).** README "What the paper used" Value column
   (l. 53, 61, 63); README Metrics "State" column (Block A is now
   `mean_attack_rank_curve`, `mean_accuracy`, `mean_fit_time_{s}`); graph
   jobs 3, 5-10 and 12 that `graph_config.yaml` does not define; figure-index
   CMD cells that re-run the reference models (CNNbase, MLPbest) instead of
   reading Experiments 3, 6 and 7; the run-matrix phase and grand totals,
   including run 10a and the 40th MLP configuration.
6. **Paper caveat (Fig. 25).** SELU self-normalisation assumes standardised
   inputs; the traces are raw int8, as in the paper's protocol
   (`trace_normalization: none`).
7. **The code version is not hashed (§17).** The ResNet-50 / Inception-v3
   port changed the networks without changing a hash input of its own. No
   runs of these models existed before it (checked 2026-09-29); a run made
   with the older code must never be mixed with new ones.

## 19. Cross-validation figures average unchecked fold directories

Resolved 2026-10-20: `metric_loader.fold_metric_dirs` reads the run's `cross_validation/manifest.yaml`: a figure uses only the folds it marks completed, and only when the run is completed with all `n_folds` folds assessed at one epoch; otherwise `CrossValidationIncomplete` names the fold (the panel's menus list without refusing). A fold directory the manifest does not list is never read. Tests: `tests/unit/test_graph_manager.py`, checked on the 45 runs of the project checked then (one, interrupted 2026-10-20 over its old folds, is refused). The original analysis follows.

SYS-01. `services/graph_manager/metric_loader.py` `fold_metric_dirs`
returns every `metrics/cross_validation/fold_*` directory of the run, and
`load_source_metric` averages whatever it finds; `combine_folds` checks only
the shape and the trace grid. Nothing in `services/graph_manager` reads the
run's `cross_validation/manifest.yaml` (`status`, `contract.n_folds`,
per-fold `status`) or the partition digest (`partition_sha256`), whereas the
CV aggregate itself requires all `n_folds` completed folds
(`utils/cross_validation.py` `_aggregate_final_fold_curves`). So:
- a failed or interrupted fold, or one left by an earlier run of the same
  hash, enters a published curve: fold directories are created with
  `exist_ok`, and a same-hash rerun neither clears them nor resets
  `aggregate/summary.yaml` and the CV registry row;
- with `array_epoch.mode: latest` each fold takes its own last
  `epXXXX.npy`, so folds that stopped at different epochs are averaged
  together;
- in the per-epoch scalar path an epoch missing from one fold is absent, not
  NaN, so the `_strict_mean` guard never fires and that epoch is averaged
  over fewer folds (`n_folds` in the frame shows it, the figure does not).

**Pick up at:** in `metric_loader.load_source_metric`, for
`source: cross_validation`, read the manifest first and require status
completed, exactly `n_folds` fold directories matching its folds, and one
common epoch (or read `cross_validation/aggregate/` when the final epoch is
plotted); raise a `GraphJobValidationError`-style error with the fold that
fails. At CV (re)start (`utils/cross_validation.py`, where the fold and
aggregate directories are created), clear or archive the old `fold_*` and
`aggregate/` of the hash, or mark `summary.yaml` superseded.

## 20. Checkpoint save errors are swallowed

Resolved 2026-10-20: `save_utils.save_model` raises; `epoch_utils._save_model_atomically` fsyncs the temporary file and loads it back (same tensors as the model) before sealing and publishing it. Tests: `tests/unit/test_model_save.py`. The original analysis follows.

SYS-04. `services/side_channel_core/utils/save_utils.py` `save_model`
catches every exception from `torch.save` and only logs a WARNING.
`utils/epoch_utils.py` `_save_model_atomically` checks only that the
temporary file exists before `os.replace`, so a partly written file is
published as `model/<model_name>_trained.pt` (or as the best-validation
checkpoint), and `utils/checkpoint_policy.py` `write_checkpoint_manifest`
records its SHA-256 without loading it, so the manifest certifies the
truncated file. The final save runs on every training path, including the
CV refit (`cross_validation_pipeline.py` → `run_training_loop`). The damage
shows only when the test loads the file, after training.

**Pick up at:** let `save_model` re-raise (or call `torch.save` directly in
`_save_model_atomically`), fsync the temporary file, and check that it loads
(`torch.load(..., weights_only=True)` or a zip integrity check) before
`os.replace` and before `write_checkpoint_manifest` hashes it.

## 21. Per-dataset sweep lists

**Resolved 2026-10-23:** `data` is declared non-sweepable in
`utils/sweep_engine.py` (`_is_ignored_sweep_path`: every path under `data` is a
value). A list under a data entry (a range, the normalization chain, target points)
is neither counted by `count_all_param_combinations` nor expanded; a run takes one
entry, chosen by `DATASET`, as written. The notes below record what was wrong.

SYS-09. Per-entry dataset scalars never sweep (the blueprint no longer claims they do, since
2026-10-18; its data entry takes one value per key).
`src/core/orchestrator.py` narrows `cfg["data"]` to the selected dataset;
`utils/sweep_engine.py` `get_pending_runs` expands `base_cfg`, whose `data`
still holds every dataset, and then overwrites each expanded run with the
unexpanded selected block (`run_cfg["data"] = cfg["data"]`). As a result:
- a list for an integer-coerced key (`profiling_desync`, `attack_desync`,
  `multilabel`) or for `trace_normalization.mode` fails type coercion on the
  raw list (`utils/type_coerce.py`);
- any other list-valued data key is passed through as a list and never
  swept;
- `trial_total` still counts every data list of every dataset
  (`count_all_param_combinations(base_cfg)`);
- `_is_ignored_sweep_path` excludes only the `*_range` keys, so
  `target_points` and `target_range_by_attack_byte` count as sweep
  dimensions.

Every data entry of the example projects is single-valued, so none of their runs is
affected. **Pick up at:** either expand the selected dataset block after the
`DATASET` selection (and hash each variant), or declare `data` non-sweepable
and fix the blueprint text. In both cases exclude `target_points` and
`target_range_by_attack_byte` from sweep detection and compute `trial_total`
on the selected block.

## 22. Disjoint validation attacks under cross-validation

Resolved 2026-10-20 (SYS-16). With `perform_attack.validation.attack_distribution: disjoint`
and `attack_times > 1` under cross-validation, each fold's rank curve ends at held-out size /
`attack_times` and is the mean over that fold's disjoint attacks;
`utils/cross_validation._aggregate_final_fold_curves` expects that end point
(`validation_traces_per_attack`) and the CV aggregate records `traces_per_attack` and the
validation `attack_distribution`. `prepare_cross_validation_plan` refuses an `attack_times`
that does not divide the held-out fold size before any fold trains (log.error + hint).
Tests: `tests/unit/test_final_cv.py` (`test_a_disjoint_fold_curve_*`).

## 23. Rank crossings on tied true keys

STAT-06 (owner: define better tie-breaking strategies). A tied true key takes
a uniformly random place among its ties at every curve point
(`src/sca/rank_curve.py` `true_key_ranks`), and the stable crossings
(`rank_curve.recovery_trace_points`, `perform_attack._threshold_trace_points`)
are read from that randomised curve. `tie_count == 1` is enforced only at the
endpoint (`src/sca/key_recovery.py`). Under HW and MSB, keys whose label
sequences coincide over the first n traces score identically, so a lucky
draw can move `stable_rank1_trace`, `traces_to_ge_1` or `folds_reached`
earlier, never later. The `rank_curve.py` docstring's "A tie is never counted
as a recovered key" holds only for the endpoint `recovered` flag. GE and SR
stay unbiased (the draw is uniform, the integer-rank contract is kept); only
the crossing trace counts are affected.

**Pick up at:** choose one tie-aware crossing rule and apply it in one
place: count a point as rank <= k only when its worst-if-tied rank
(higher + ties) is <= k, or require `tie_count == 1` over the whole stable
suffix; for a mean curve over several attacks, average the worst-if-tied
ranks. `true_key_ranks` already returns the tie counts; the crossing helpers
need them along the curve. Keep GE and SR on the random-tie ranks. Update the
`rank_curve.py` "Ties" docstring and `tests/unit/test_final_rank.py` /
`test_inference.py`.

## 24. SCA and DL design follow-ups (assessment 2026-09-29)

From the SCA/DL correctness assessment of 2026-09-29, after the finalisation
round. No GE, SR, traces-to-GE or key-recovery number is wrong; these are
weaknesses in what a reported number means. Each was reproduced with the real
modules on tiny CPU inputs. Paths are under `services/side_channel_core/`
unless stated.

- **Process `train` `accuracy` has two meanings.** Folds and standard runs
  record it from the logits buffered during the optimisation pass: a running
  mean over changing weights, in train mode (BatchNorm batch statistics,
  dropout on), as Keras `fit` reports it (`utils/epoch_utils.py` l.
  1118-1135; fold trajectory l. 1293-1301). The CV refit writes, under the
  same name, an eval-mode pass over its 50,000 training traces after each
  epoch (l. 1177-1193; eval loader `utils/cross_validation_pipeline.py` l.
  566-583) and keeps the running value as `running_train_accuracy` (l.
  1190). Its own trajectory `training_accuracy` still holds the running value
  (l. 1155-1164), and its row's `training_objective` is the running loss (l.
  1185). The CV aggregate `train.accuracy` (`utils/cross_validation.py` l.
  1646-1659) and `fold_mean_accuracy` (l. 2012-2050) therefore average
  running values, while the refit's registry row is eval-mode. With a small
  BatchNorm model (3 epochs) the same weights gave 0.125 running and 0.25 in
  eval mode, and the refit row (0.25) disagreed with the refit trajectory
  (0.125). Why it matters: train accuracies and train-validation gaps read
  from folds and from the refit are not comparable.
  **Pick up at:** one estimator per name. Keep `accuracy` = running
  (Keras-like) and store the refit's eval pass as `train_eval_accuracy`, or
  use eval mode everywhere and rename the running value in the folds too;
  make the refit trajectory match its row; state the mode in the
  metrics table of the project's README (`projects/<PROJECT>/README.md`).
- **CV held-out folds are attacked in file order.** `KFold(shuffle=True)`
  randomises fold membership but returns each held-out fold sorted
  (`utils/cross_validation.py` `create_fold_plans` l. 1079-1085,
  1102-1115). The fold `Subset` and its loader keep that order
  (`utils/data_split.py` l. 2091, 2105-2115;
  `utils/cross_validation_pipeline.py` l. 328-331), and with
  `perform_attack.validation.shuffle: false` the attack order is `np.arange`
  (`src/sca/perform_attack.py` l. 634-636). So "the n first traces in
  D_test" (Sect. 2.4.2) are each fold's lowest profiling rows. On the shipped
  configs (seed 42) the first 10 / 100 / 1,000 attack traces of all ten folds
  lie in rows 0-176 / 0-1,144 / 0-10,301. Paper Sect. 2.4.1 step 1 randomises
  the order before the split, so each D_test prefix is a random sample; here
  the low-n part of every fold curve (the traces-to-GE region) comes from the
  start of the acquisition campaign, and the profiling-order diagnostic
  (`utils/cross_validation_diagnostics.py` `_order_analysis` l. 530-537) is
  off in exactly this configuration. The comment on `cross_validation.shuffle`
  (the blueprint's `params.yaml`) claims step 1, which holds for membership only.
  **Pick up at:** permute each fold's `validation_indices` once with a
  partition-seeded RNG in `create_fold_plans` and persist that order in the
  fold-index file and partition digest, or set
  `perform_attack.validation.shuffle: true` (allowed with `attack_times: 1`,
  `perform_attack.py` l. 272; one seeded order per fold, the same at every
  epoch). Either changes `model_hash`. Correct both config comments.
- **The fold outlier rule breaks when MAD = 0.** `_outlier_folds`
  (`utils/cross_validation_diagnostics.py` l. 337-354) uses the modified
  z-score; when MAD is 0 (l. 344), the usual case when most folds end at
  rank 1, it flags every fold that differs from the median. Endpoints
  [1]×9+[2] flag fold 10 in a report that rates the model `stable`;
  [1]×9+[7] is `stable` (the l. 64-72 comment allows a tenth fold near rank
  7) and still flags fold 10; [1]×6+[2,3,4,5] flags 4 of 10. The rule is also
  discontinuous: [1]×5+[2]×5 (MAD 0.5) flags none, [1]×6+[2]×4 flags four.
  The flags reach the warning 'Endpoint-rank outliers' (l. 632-637) and the
  CV registry field `outlier_folds` (`utils/cross_validation_pipeline.py` l.
  452). Diagnostic only.
  **Pick up at:** for integer ranks floored at 1, fall back to the mean
  absolute deviation when MAD = 0 (Iglewicz-Hoaglin, 1.253314·MeanAD), or
  require an absolute deviation above the profile's `stable_rank_std`, or use
  an IQR rule on log(rank); never flag more than a minority of folds.
- **The `stable` label mixes key recovery with fold agreement.**
  `_rank_analysis` returns `stable` only when at least 90% of folds end at
  GE <= rank_base and the endpoint std is within the profile limit
  (`utils/cross_validation_diagnostics.py` l. 56-80, 479); anything else
  under `variable_rank_std` is `variable`, and `_verdict` then says
  `learning_but_fold_sensitive` (l. 561-591) with the finding
  `fold_sensitivity` (l. 623-631), both written to the CV registry row
  (`utils/cross_validation_pipeline.py` l. 447-455). Ten folds all at rank 2
  (std 0) or at [2,3,2,2,3,2,2,3,2,2] (std 0.48) are called fold-sensitive,
  and ID [1]×8+[2,2] (std 0.42) is `variable` while [1]×9+[7] (std 1.90) is
  `stable`. Making one fold worse never turns a label into `stable`, so the
  issue is meaning, not monotonicity per fold. The threshold values are the
  STAT-11/12 item in §17 (its recovered fractions, which the code does not
  use per profile, were corrected there on 2026-09-29).
  **Pick up at:** report two fields, fold agreement (endpoint std against the
  profile limits: stable / variable / highly_variable) and recovery (k/n
  folds at GE <= rank_base); let `_verdict` tell "consistent but not
  recovering" from "fold sensitive"; list the fold endpoints next to the
  label.

## 25. Pooling types that the layer accepts but cannot build on 1-D traces

Resolved 2026-10-20: `Pooling` refuses these types for `dim=1` at construction, with the reason and the types that build (`tests/unit/test_option_lists.py`). The original analysis follows.

Found 2026-10-17 by `services/side_channel_core/tests/unit/test_option_lists.py` (each type built
with `dim=1` on a `(2, 3, 16)` input). `Pooling` in `src/core/model.py` accepts these names, then
raises:

| type | error |
|---|---|
| `dilated_avg` | `AvgPool1d.__init__() got an unexpected keyword argument 'dilation'` (average pooling has no dilation in torch) |
| `fractional_max`, `fractional` | `torch.nn` has no `FractionalMaxPool1d` (only 2-D and 3-D) |
| `spp`, `spatial_pyramid` | `SpatialPyramidPooling` unpacks a 4-D input (`expected 4, got 3`) |

No project config uses them. The panel's menu offers `POOLING_TYPES_1D` only (the other 13).

- **Pick up at:** refuse them for `dim=1` in `Pooling.__init__` with a clear message (or drop them);
  official torch has no 1-D equivalent for dilated average or fractional max pooling, so a fix
  must not hand-write one. Then move any that become valid into `POOLING_TYPES_1D`.

## 26. Follow-ups of the dataset and configuration work (2026-10-18)

The dataset types, the configuration checks and the project templates are verified and merged
(`services/doc/TUTORIAL.md` §8, `services/doc/04_running_experiments.md` §4.19-4.20). Left open:

- **CHES_CTF_2018 model.** The pipeline is verified on it, but the 4 x 200 MLP (HW) reaches rank 1
  only at the full 4,000 test traces. **Pick up at:** a published CHES CTF 2018 architecture
  (AISyLab, Perin et al.), with `trace_normalization` and HW/ID compared.
- **ASCADr desync and raw files** are registered for download but were never run, and their trace
  counts are not in `dataset_types.TRACE_COUNTS` (their ranges are checked only when read).
- **Keras on the five new types** was not run (the tutorial's models are PyTorch: the AES_HD and
  AES_RD trainings need `OneCycleLR`, which Keras has no built-in form of; owner ruling 2026-10-18).
- ~~**A project entry with only `name`, `root` and `params`** fails every test with `KeyError: 'test'`~~
  Resolved 2026-10-20: `config_loader.DEFAULT_SCRIPTS` (train, model, test, data_loader, the core
  paths) fills what a project's `scripts` block leaves out; the project's own entries win. The
  resolved scripts join the run hash: the project checked then names exactly these four, and all 46 of its
  snapshots still reproduce their recorded hash with the live config (`reproduce.discover`,
  2026-10-20). A project naming fewer scripts gets new hashes for its next runs.
  Since 2026-11-03 (hash rule 2, `utils/hash_identity.py`) no run planned from then on hashes the
  project's name, scripts or extra_configs; every earlier run keeps its hash, checked against the
  project block of its own snapshot.
- **Global per-run settings.** `sca.attack_byte`, `sca.leakage_model` and the `trainer` lists apply to
  every data entry of `params.yaml`, so one queue cannot mix DPAv4 (byte 0) and AES_HD (byte 11):
  the wrong byte is refused at load with the value to set (tutorial §4.1).
- **`experiment_queue.yaml`** keys are queue names, so no key check applies; a value that is not a
  list of command lines is not refused when the file loads.
- **Unregistered projects with stale configs:** `projects/ICSP` (`cross_validation.refit`,
  `model_judge.benchmark_dir`) and `projects/Project_1` (the old model and graph formats) would
  fail the key check if registered in `master.yaml`.

## 27. Assessment follow-ups (2026-10-21)

From the DL-SCA assessment of 2026-10-21 (metrics, training/CV, key recovery, labels). No published
number is affected. Fixed the same day: MET-03, MET-04, MET-05, TR-1 (label), TR-3, LBL-01 (AES_HD
guards and documentation), `sca.simulated_key` removed. MET-01 (`cross_entropy` follows the loss
`reduction`) stays as is by owner decision. Left open:

- **FocalLoss objectives (MET-02).** `FocalLoss` is `torchvision.ops.sigmoid_focal_loss`, a one-vs-all
  sigmoid loss, not the softmax focal loss of the SCA literature. With `reduction: mean` torchvision
  averages over trace x class, so `training_objective` / `validation_objective` are per element under
  `mean` and per trace under `sum` (a factor of C = 256 apart, `utils/epoch_utils.py` l. 1153, 1188),
  while the log says "mean per trace". The CV overfitting check
  (`utils/cross_validation_diagnostics.py` l. 88, 188) measures the rise of `validation_objective`
  against 0.5 % of the chance cross-entropy, which has no meaning for a focal objective.
  **Pick up at:** report the objective as the sum over classes, mean over traces, for both
  reductions (the training loss keeps torchvision's reduction); give the overfitting check the
  chance value of the loss in use (the loss of the class-prior prediction), or skip it for non-CE
  losses. A softmax focal loss is not in torch; per the official-functions rule it is documented,
  not written.
- **Tie order of the reported best guess (KR-1).** `rank_curve.order_with_true_key_at` places the
  true key at its drawn rank inside its tie group, so a tied true key drawn at rank 1 is printed as
  the top hypothesis and written as `recovered_key` (with `key_recovered: false`). GE and SR are
  unbiased. Stated as future work in the paper (`09_conclusion.tex`).
  **Pick up at:** one seeded permutation of the 256 keys per attack as the secondary sort key; the
  rank, the top hypothesis and the candidate list all read from that order (changes the tie draws).

## 28. Final ranks of several runs side by side (agreed 2026-10-25)

The panel's Done list shows each run's validation final true-key rank, the test's at the same traces and
the test's after all its traces (`vscode_monitor/extension.js` `runRanks`); a `process_overlay` graph job
marks the three on one run's figure (`marks`, `graph_manager/plotters.rank_marks`). No job compares them
across runs yet. Agreed design (mock-up shown 2026-10-25):

- A `model_overlay` job with `processes: [validation, test]`, `metric: mean_attack_rank_curve`, the same
  `marks` key and `plot_type: bar` draws one group of three bars per run (the marks' colours: validation
  final #f5b301, test at the same traces #ff9a3d, test after all its traces #ff5a1f), each bar labelled
  "rank @ traces"; a log y axis readable from rank 1 to ~256, a dotted line at rank 1.
- With `groups` (several runs of one configuration), one set of three bars per group at the mean of its runs, with a
  whisker for the group's band (min_max or std).
- The values come from the stored curves (`rank_marks`): no new metric, no hash change; the figure's
  exported data is the table (run x three ranks x trace counts).

**Pick up at:** `graph_job_validator.normalize_marks_config` (allow `model_overlay` with `plot_type: bar`),
`graph_manager.py` model_overlay (load each run's validation and test curves together for the marks),
a bar plotter beside `plot_curve_overlay`, tests in `tests/unit/test_graph_marks.py`, README `marks` row.
