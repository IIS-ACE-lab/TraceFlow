# TraceFlow directory tree

The repository as released (v1.0.0), one line per file or directory. The comment after each entry says
what it is for; most come from the tree in that directory's `README.md`, which has the detail.

**Left out:** hidden files and folders (`.git/`) except `.dockerignore` and `.gitignore`; what a clone creates when it runs: Python caches, the downloaded databases
(`services/side_channel_core/data/**/*_data/`), the downloaded released model
(`projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/released/files/`), `logs/`, the container's
`deployment/docker/tmp/`, and what `pip install .` leaves (`build/`, `TraceFlow.egg-info/`).

This file was generated from the repository's files and goes stale as files change; each directory's
`README.md` is the reference.

```text
TraceFlow/
├── projects/                                                         # one directory per study; the two example projects
│   ├── EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/             # example: ANSSI's released MLPbest imported and tested by TraceFlow (nothing trains)
│   │   ├── artifacts/                                                # the shipped import run and the project's registries
│   │   │   ├── dev/                                                  # runs of ENV=dev
│   │   │   │   └── generated_models/                                 # one folder per run
│   │   │   │       └── mlp_best_desync0_released/                    # the import run of ANSSI's released MLPbest, made from the release's code
│   │   │   │           ├── config/                                   # the run's frozen configuration (snapshot) and the rows it attacked [2 files]
│   │   │   │           ├── logs/                                     # the run's logs [3 files]
│   │   │   │           ├── metrics/                                  # the test: rank curves, scalars, key recovery [5 files]
│   │   │   │           ├── model/                                    # the resolved model, the import record and the checkpoint manifest (ANSSI's weights are not shipped) [4 files]
│   │   │   │           └── device.yaml                               # the run's code commit, image, GPU, library versions and timing probe
│   │   │   ├── done_model_names.yaml                                 # the finished runs' names
│   │   │   ├── model_name_map.json                                   # run names by hash
│   │   │   ├── run_map.jsonl                                         # one row per run: hash, name, batch, paths
│   │   │   ├── run_registry.json                                     # every run's status and key-recovery outcome
│   │   │   └── test_registry.json                                    # every test's status and outcome
│   │   ├── config/                                                   # the example's configuration: data entry, the architecture, the import (import_config.yaml)
│   │   │   ├── dev.yaml                                              # Overrides for ENV=dev (master.yaml env_configs.dev), deep-merged over params.yaml when a command
│   │   │   ├── experiment_queue.yaml                                 # Experiment queues: one key per queue, each a list of commands that `make experiment` (or the
│   │   │   ├── graph_config.yaml                                     # TraceFlow GraphManager jobs.
│   │   │   ├── import_config.yaml                                    # Model import (services/side_channel_core/config/blueprint/import_config.yaml has every key's meaning): ANSSI's
│   │   │   ├── model_filter.yaml                                     # make find_model: the trained models of this project that have given parameters
│   │   │   ├── model_judge.yaml                                      # make judge: how the trained models are ranked and the best one selected
│   │   │   ├── params.yaml                                           # The settings ANSSI's released MLPbest model (Benadjila et al., JCEN 2020) is imported and tested under …
│   │   │   ├── prod.yaml                                             # Overrides for ENV=prod (master.yaml env_configs.prod), deep-merged over params.yaml when a command
│   │   │   ├── single_runs.yaml                                      # RUN SINGLE EXPERIMENT (TraceFlow Monitor): single runs, one `make orchestrate` line each, as a line of
│   │   │   ├── staging.yaml                                          # Overrides for ENV=staging (master.yaml env_configs.staging), deep-merged over params.yaml when a command
│   │   │   └── test_config.yaml                                      # Test trained models of this project again.
│   │   ├── released/                                                 # where ANSSI's model is fetched to; the model itself is never tracked
│   │   │   ├── .gitignore                                            # keeps the downloaded model (files/) out of git
│   │   │   ├── fetch.py                                              # Download ANSSI's released MLPbest (ASCAD desync 0) into released/files/, checked against ANSSI's SHA-256.
│   │   │   └── released_models.yaml                                  # The model this example imports: ANSSI's MLPbest for ASCAD desync 0, one of the models Benadjila et al.
│   │   └── README.md                                                 # EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released: ANSSI's released MLPbest, tested by TraceFlow
│   └── EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/            # example: ANSSI's MLPbest trained by TraceFlow on ASCAD desync 0 (10-fold CV, refit, test)
│       ├── artifacts/                                                # the shipped run and the project's registries
│       │   ├── dev/                                                  # runs of ENV=dev
│       │   │   └── generated_models/                                 # one folder per run
│       │   │       └── mlpbest_d0_TraceFlow/                         # the run: MLPbest, 10 folds and a refit, made from the release's code
│       │   │           ├── config/                                   # the run's frozen configuration (snapshot) and the rows it trained on [2 files]
│       │   │           ├── cross_validation/                         # fold indices, each fold's result, the aggregate over the folds [18 files]
│       │   │           ├── graphs/                                   # figures of this run: 2 (the folds), 3 (the objectives), 4 (Benadjila et al.'s Fig. 14) [6 files]
│       │   │           ├── logs/                                     # the run's logs [3 files]
│       │   │           ├── metrics/                                  # per-epoch scalars, the final epoch's rank curves, key recovery (validation best, test) [68 files]
│       │   │           ├── model/                                    # TraceFlow's trained model, its checkpoint manifest and resolved layers [4 files]
│       │   │           └── device.yaml                               # the run's code commit, image, GPU, library versions and timing probe
│       │   ├── done_model_names.yaml                                 # the finished runs' names
│       │   ├── model_name_map.json                                   # run names by hash
│       │   ├── run_map.jsonl                                         # one row per run: hash, name, batch, paths
│       │   ├── run_registry.json                                     # every run's status and key-recovery outcome
│       │   └── test_registry.json                                    # every test's status and outcome
│       ├── config/                                                   # the example's configuration: data, model, training, queue mlpbest_d0, graph jobs 1-5
│       │   ├── dev.yaml                                              # Overrides for ENV=dev (master.yaml env_configs.dev), deep-merged over params.yaml when a command
│       │   ├── experiment_queue.yaml                                 # Experiment queues: one key per queue, each a list of commands that `make experiment` (or the
│       │   ├── graph_config.yaml                                     # TraceFlow GraphManager jobs.
│       │   ├── import_config.yaml                                    # Model import: test models other studies released, through TraceFlow's own test.
│       │   ├── model_filter.yaml                                     # make find_model: the trained models of this project that have given parameters
│       │   ├── model_judge.yaml                                      # make judge: how the trained models are ranked and the best one selected
│       │   ├── params.yaml                                           # ANSSI's MLPbest architecture (Benadjila et al., JCEN 2020) trained by TraceFlow on ASCAD (fixed key, desync …
│       │   ├── prod.yaml                                             # Overrides for ENV=prod (master.yaml env_configs.prod), deep-merged over params.yaml when a command
│       │   ├── single_runs.yaml                                      # RUN SINGLE EXPERIMENT (TraceFlow Monitor): single runs, one `make orchestrate` line each, as a line of
│       │   ├── staging.yaml                                          # Overrides for ENV=staging (master.yaml env_configs.staging), deep-merged over params.yaml when a command
│       │   └── test_config.yaml                                      # Test trained models of this project again.
│       ├── expected/                                                 # the shipped run's fold rank curves and test curve: check.py's reference
│       │   ├── fold_rank_curves.npz                                  # every fold's validation rank curve and their mean
│       │   └── test_mean_attack_rank_curve.npy                       # the refit's test rank curve
│       ├── graphs/                                                   # figures of several runs (this project's and the sibling's)
│       │   └── jobs/                                                 # one folder per graph job
│       │       ├── job_001_traceflow_vs_anssi_test/                  # figure 1: the test of TraceFlow's refit and ANSSI's released model (SVG, sources.json) [2 files]
│       │       └── job_005_ascad_fig14_layout_test/                  # figure 5: Fig. 14's layout on the test traces, both models (SVG, sources.json) [2 files]
│       ├── check.py                                                  # Compare this example's run with the release's own (bit-identical, or how far apart) and with ANSSI's model.
│       └── README.md                                                 # EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow: ANSSI's MLPbest, trained by TraceFlow
├── services/                                                         # the TraceFlow services
│   ├── doc/                                                          # the guides (01-12), the dataset tutorial and the command-line reference
│   │   ├── 01_setting_up_the_sca_environment.md                      # setup.sh, conda, CUDA wheels, GPU checks
│   │   ├── 02_container_runtime_and_image_build.md                   # 02 · rootless podman: podman missing, sub-UIDs, GPU in the container, DNS, leftovers, disk, rebuilds
│   │   ├── 03_file_permissions.md                                    # 03 · files someone else owns, pip --user, mount sources, script permissions, lock files
│   │   ├── 04_running_experiments.md                                 # make orchestrate / rerun errors
│   │   ├── 05_model_judge_and_graphs.md                              # make judge / make graph errors
│   │   ├── 06_python_imports_and_tests.md                            # PYTHONPATH, pytest, lint
│   │   ├── 07_git_and_github.md                                      # 07 · clone, SSH key, fork and pull request, keeping a fork current
│   │   ├── 08_command_line.md                                        # 08 · TraceFlow from the command line
│   │   ├── 09_designing_experiments.md                               # 09 · Designing experiments
│   │   ├── 10_to_the_developers.md                                   # 10 · To the developers
│   │   ├── 11_phone_status_share.md                                  # 11 · The status page: runs on a phone, links to share
│   │   ├── 12_tamper_evident_artifacts.md                            # 12 · Tamper-evident artifacts
│   │   ├── README.md                                                 # index of the guides
│   │   └── TUTORIAL.md                                               # Tutorial · Training every dataset type
│   ├── experiment_queue/                                             # make experiment: a queue's make lines, run in order (batch label, resume, FORCE)
│   │   ├── __init__.py                                               # package marker
│   │   └── experiment_queue.py                                       # Experiment queue: run the commands lined up under one key, one after another.
│   ├── graph_manager/                                                # figures from recorded metrics (make graph)
│   │   ├── __init__.py                                               # package marker
│   │   ├── attack_plotters.py                                        # SCA curves, fold rank curves, key hypothesis scores
│   │   ├── explain.py                                                # Model-explanation figures of a trained run (graph job type: model_explanation).
│   │   ├── faceting.py                                               # facets: finished graph files composed into one figure (FACE_ID)
│   │   ├── graph_export.py                                           # From finished runs to graph jobs: the step between a sweep and its figure.
│   │   ├── graph_job_validator.py                                    # job schema, sources, processes, job-0 model lists
│   │   ├── graph_manager.py                                          # CLI entry, job dispatch, output paths, choice tables
│   │   ├── job_paths.py                                              # where a graph job's figures go: the run's folder for one run, graphs/jobs/ for several
│   │   ├── metric_catalog.py                                         # "What you can choose" and model-name tables
│   │   ├── metric_loader.py                                          # load scalars/arrays; fold aggregation; key-recovery records
│   │   ├── metric_router.py                                          # metric -> storage and plotter route
│   │   ├── missing_plotter.py                                        # missing-metric warnings (no placeholder images)
│   │   ├── plot_style.py                                             # fonts, lines, grid, std band, axes, text rules
│   │   ├── plotters.py                                               # line, overlay, curve, distribution, bars, std bands, export
│   │   ├── raw_exporter.py                                           # raw plot-data export; not wired in (see TODOs)
│   │   ├── README.md                                                 # directory guide
│   │   ├── report_jobs.py                                            # a project's per-configuration graph jobs and facets, written from its run registry (python -m services.graph_manager.report_jobs)
│   │   ├── sources.py                                                # sources.json beside every figure: its runs, files read, figures; signed
│   │   ├── svg_sanitizer.py                                          # SVG cleanup and XML validation
│   │   └── trace_budget.py                                           # A graph job's attack trace budget and test (owner 2026-10-26).
│   ├── mlops/                                                        # hyper-parameter search (AutoSearch; AutoMLOps undeveloped)
│   │   ├── adapters/                                                 # disk registry backend, SCC training backend (not on a live path)
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── disk_registry_backend.py                              # DiskRegistryBackend: <base_dir>/<namespace>.json, atomic write, .bak, lock
│   │   │   └── README.md                                             # directory guide
│   │   ├── config/                                                   # auto_mlops.yaml, meta_mlops.yaml, config_tracking_registry.yaml
│   │   │   ├── auto_mlops.yaml                                       # v1 AutoMLOps spec: paths, visualization, search, objectives, constraints, retention, registry, project/hypotheses
│   │   │   ├── config_tracking_registry.yaml                         # name -> file map read by MLOpsConfig (auto_mlops, meta_mlops, master)
│   │   │   ├── meta_mlops.yaml                                       # v2 plan: meta-learning, failure theory, cross-project transfer (not read by code)
│   │   │   └── README.md                                             # directory guide
│   │   ├── contracts/                                                # TrialSpec contract (unused)
│   │   │   └── README.md                                             # directory guide
│   │   ├── core/                                                     # search runners, Optuna engine, entry points (see core/README.md)
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── auto_mlops.py                                         # AutoMLOpsRunner / run_auto_mlops(): alternative orchestrator (unused)
│   │   │   ├── auto_mlops_runner_entry.py                            # CLI for AutoMLOps: --master-yaml --project --env --dry-run --resume --max-trials
│   │   │   ├── auto_params_emitter.py                                # deterministic params from search spaces (pure)
│   │   │   ├── benchmark_runner.py                                   # benchmark plan builder, no execution (pure)
│   │   │   ├── context.py                                            # compile auto_mlops.yaml + project overrides + hypotheses (pure)
│   │   │   ├── hypothesis_selector.py                                # hypothesis allocation policies (pure)
│   │   │   ├── metrics_reader.py                                     # normalize metrics -> MetricsSnapshot (pure)
│   │   │   ├── optuna_engine.py                                      # OptunaEngine: ask/tell wrapper around optuna (no I/O)
│   │   │   ├── optuna_lite.py                                        # OptunaLiteRunner: builds space from cfg, samples, runs trials via scc_bridge_lite
│   │   │   ├── optuna_lite_entry.py                                  # CLI for AutoSearch: --project --env --mode {train,orchestrate} --max-trials --master-yaml
│   │   │   ├── optuna_runner.py                                      # OptunaRunner: AutoMLOps loop (compile -> scc_bridge -> report -> judge -> tell)
│   │   │   ├── pruning.py                                            # pruning rules -> PruneDecision (pure)
│   │   │   ├── README.md                                             # directory guide
│   │   │   ├── registry.py                                           # TrialRegistry, HypothesisRegistry, RegistryBackend protocol
│   │   │   ├── training_launcher.py                                  # TrainingBackend protocol + request/result types
│   │   │   ├── trial_compiler.py                                     # hypothesis + sampled params -> SCC run_cfg; writes auto_params.yaml
│   │   │   ├── trial_judge.py                                        # accept/reject/qualify/promote decisions (pure)
│   │   │   └── trial_reporter.py                                     # finds SCC metrics CSV, extracts objective values
│   │   ├── schemas/                                                  # validators for auto_mlops.yaml
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── auto_mlops.py                                         # top-level validator -> AutoMLOpsSpec; calls the block validators below
│   │   │   ├── benchmarking.py                                       # benchmark and qualification rules
│   │   │   ├── common.py                                             # shared primitives, guards, normalization
│   │   │   ├── constraints.py                                        # hard/soft constraints, budgets, resources
│   │   │   ├── learning.py                                           # learning method/strategy
│   │   │   ├── model.py                                              # model family, architecture hints
│   │   │   ├── objectives.py                                         # objective directions, primary, pareto
│   │   │   ├── project.py                                            # project list, overrides, hypotheses, allocation, promotion
│   │   │   ├── pruning.py                                            # pruning / early-stop rules
│   │   │   ├── README.md                                             # directory guide
│   │   │   ├── registry.py                                           # registry.* (auto_run_map, leaderboard, pareto_front)
│   │   │   ├── retention.py                                          # trial retention and artifact cleanup
│   │   │   ├── search.py                                             # search.* (Optuna engine, sampler, pruner, budget)
│   │   │   ├── trainer.py                                            # trainer hyper-params and search spaces
│   │   │   └── visualization.py                                      # visualization.* (tensorboard, static_reports)
│   │   ├── utils/                                                    # SCC bridges, MLOpsConfig, registry repair, cleanup (see utils/README.md)
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── auto_config.py                                        # MLOpsConfig: registry-based YAML loader, schema validation, get_map(), path resolve
│   │   │   ├── hashing.py                                            # docstring only: "NEED TO DEVELOP CONTENTS" (stub)
│   │   │   ├── logger.py                                             # mlops_logger(): append line to a path resolved from auto_mlops.yaml
│   │   │   ├── path_resolver.py                                      # {{var}} / ${var} path template expansion; fails on unresolved placeholders
│   │   │   ├── README.md                                             # directory guide
│   │   │   ├── registry_repair.py                                    # CLI: mark stale run/test registry entries INTERRUPTED
│   │   │   ├── runner.py                                             # run_auto_mlops_from_master(): validate auto_mlops via MLOpsConfig, dispatch OptunaRunner
│   │   │   ├── scc_bridge.py                                         # run_trial_via_scc(): SCC train for the AutoMLOps OptunaRunner
│   │   │   ├── scc_bridge_lite.py                                    # run_trial_via_scc_lite(): one AutoSearch trial through SCC train (+ test), key-recovery summary
│   │   │   └── zombie_reaper.py                                      # cleanup_trial_runtime(): reap child processes, gc, free CUDA cache
│   │   ├── __init__.py                                               # package marker
│   │   └── README.md                                                 # directory guide
│   ├── model_filter/                                                 # finds trained models by their parameters (make find_model)
│   │   ├── __init__.py                                               # package marker
│   │   ├── model_filter.py                                           # CLI entry; config validation, path lookup, operators, table, output
│   │   └── README.md                                                 # directory guide
│   ├── model_judge/                                                  # ranks trained models, selects the best (make judge)
│   │   ├── __init__.py                                               # package marker
│   │   ├── model_judge.py                                            # CLI entry; config validation, filters, ranking, hints
│   │   ├── README.md                                                 # directory guide
│   │   ├── report_writer.py                                          # atomic writes of the four output files
│   │   └── run_reader.py                                             # one candidate per registered run, read from its run folder
│   ├── side_channel_core/                                            # training/testing runtime, configs, deployment, tests
│   │   ├── config/                                                   # master.yaml, blueprints, architectures, requirements
│   │   │   ├── architectures/                                        # reference model YAMLs (copy into params.yaml model:)
│   │   │   │   ├── ASCAD_cnn_best.yaml                               # VGG-style 1-D CNN, 5 conv blocks, FC 4096-4096-256 (layers)
│   │   │   │   ├── ASCAD_cnn_best2.yaml                              # CNN variant with computed Linear in_features (layers)
│   │   │   │   ├── ASCAD_resnet.yaml                                 # 1-D ResNet as named nodes (nodes)
│   │   │   │   ├── ASCAD_tinyresnet.yaml                             # small 1-D ResNet as named nodes (nodes)
│   │   │   │   ├── mlp_best.yaml                                     # 6-layer MLP, 200 units, 256-way output (layers)
│   │   │   │   ├── multi_resnet.yaml                                 # empty
│   │   │   │   ├── multi_resnet_without_permind.yaml                 # single MultiResNetNoPermind layer
│   │   │   │   ├── multi_test.yaml                                   # single MultiTest layer
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   └── resnet_v1.yaml                                    # single ResNetV1 (ResNet1D) layer
│   │   │   ├── blueprint/                                            # templates for projects/<P>/config/*.yaml
│   │   │   │   ├── auto_search.yaml                                  # OptunaLite search: engine, method, budget, tracking
│   │   │   │   ├── dev.yaml                                          # env override for ENV=dev
│   │   │   │   ├── experiment_queue.yaml                             # make experiment QUEUE=<key>: none yet ({})
│   │   │   │   ├── graph_config.yaml                                 # make graph GRAPH_ID=<id>: job 0 (the judge's, id 0) and an example facet (id 1, off), keys empty
│   │   │   │   ├── import_config.yaml                                # make import: models other studies released, tested by TraceFlow's own test (none yet)
│   │   │   │   ├── master_project.yaml                               # a master.yaml project entry (Master Control → Add a Project; not copied to projects)
│   │   │   │   ├── model_config.yaml                                 # optional generic model_config template
│   │   │   │   ├── model_filter.yaml                                 # make find_model
│   │   │   │   ├── model_judge.yaml                                  # make judge
│   │   │   │   ├── params.yaml                                       # every params.yaml key, empty (paths: the standard layout); data and model empty (datasets: services/doc/TUTORIAL.md)
│   │   │   │   ├── prod.yaml                                         # env override for ENV=prod
│   │   │   │   ├── PROJECT_README.md                                 # the project's README template: shipped as projects/<P>/README.md (sources, claims, protocol, the set-before-each-queue table, the figure index per model kind)
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   ├── single_runs.yaml                                  # the panel's Run Single Experiment: make orchestrate lines, none yet
│   │   │   │   ├── staging.yaml                                      # env override for ENV=staging
│   │   │   │   ├── templates.yaml                                    # one data entry, model and optimizer: Add a Dataset's entry, an item's missing keys (not copied)
│   │   │   │   └── test_config.yaml                                  # make test
│   │   │   ├── __init__.py                                           # package marker (empty)
│   │   │   ├── master.yaml                                           # projects, params/env/extra configs, auto_search, visualization, distributed
│   │   │   └── README.md                                             # directory guide
│   │   ├── data/                                                     # source datasets (ASCAD .h5); not documented here
│   │   │   ├── __init__.py                                           # package marker
│   │   │   └── README.md                                             # directory guide
│   │   ├── deployment/                                               # how the training container is built and run (docker/)
│   │   │   ├── docker/                                               # the image (Dockerfile) and the GPU flags of the rootless podman container
│   │   │   │   ├── Dockerfile                                        # the image: Ubuntu 24.04, Python 3.12, PyTorch 2.9.1 with its CUDA 12.8 libraries; stages dev, staging, prod
│   │   │   │   ├── gpu_flags.py                                      # the podman flags that give the container the NVIDIA GPUs (make run-stack)
│   │   │   │   └── README.md                                         # directory guide
│   │   │   └── README.md                                             # directory guide
│   │   ├── infra/                                                    # host conda env installer
│   │   │   ├── environment/                                          # host env + image dependencies
│   │   │   │   ├── environment_dev.yaml                              # output of setup_sca_env.sh (conda env export), when it has run
│   │   │   │   ├── pip_freeze_dev.txt                                # output of setup_sca_env.sh (pip freeze), when it has run
│   │   │   │   ├── requirements.txt                                  # pinned pip packages (Python 3.12); host env and deployment/docker/Dockerfile
│   │   │   │   ├── requirements.yaml                                 # conda env spec: name sca, python=3.12, pip -r requirements.txt + torch cu128, KERAS_BACKEND=torch
│   │   │   │   ├── setup_sca_env.sh                                  # create the sca conda env; --sys-deps also installs the system packages (for the machine's administrator)
│   │   │   │   └── system_conda.txt                                  # conda package names of the old Python 3.10 env; not used by scripts
│   │   │   └── README.md                                             # directory guide
│   │   ├── scripts/                                                  # container orchestration and GPU hygiene scripts
│   │   │   ├── __init__.py                                           # package marker (empty)
│   │   │   ├── check_hidden_unicode.py                               # fails on bidi, zero-width, tag and invisible characters (CI)
│   │   │   ├── cleanup.sh                                            # in-container cleanup of python/torch/GPU state; --lock-file, --no-exit-on-error
│   │   │   ├── cleanup_all.sh                                        # kill all python processes, torch cleanup
│   │   │   ├── gpu_reset.sh                                          # GPU recovery: persistenced, stale contexts, cache clean
│   │   │   ├── gpu_watchdog.sh                                       # periodic GPU check; runs cleanup.sh + gpu_reset.sh on failure
│   │   │   ├── healthcheck.sh                                        # nvidia-smi / nvcc / torch.cuda checks
│   │   │   ├── init.sh                                               # empty
│   │   │   ├── orchestrator.sh                                       # manual SCC loop: core.cli orchestrate-cmd until all trials DONE; retry/resume/force
│   │   │   ├── orchestrator_auto_mlops.sh                            # container entrypoint: dispatch test request / auto_search / auto_mlops / rerun / manual
│   │   │   ├── orchestrator_rerun.sh                                 # replay RERUN_EXPERIMENT from its config snapshot (SHA256), REPEAT trials
│   │   │   ├── pre_training_cleanup.sh                               # kill own python processes, clear CUDA caches
│   │   │   ├── README.md                                             # directory guide
│   │   │   ├── run_cicd.sh                                           # the checks before a merge, on this machine (hidden Unicode, unit, panel)
│   │   │   └── setup.sh                                              # host setup entry point; runs infra/environment/setup_sca_env.sh
│   │   ├── src/                                                      # core (CLI, orchestrator, model), sca (train/test/attack), architectures
│   │   │   ├── core/                                                 # CLI, orchestrator, model builder, graphs, monitor
│   │   │   │   ├── __init__.py                                       # package marker (empty)
│   │   │   │   ├── cli.py                                            # Typer CLI: train-cmd, test-cmd, gen-data, orchestrate-cmd
│   │   │   │   ├── framework_switch.py                               # deep_learning.framework: which library a run's deep-learning functions come from.
│   │   │   │   ├── model.py                                          # build_model from YAML layers/nodes; architecture registry
│   │   │   │   ├── model_contract_resolver.py                        # select model_id, resolve layers and output head, validate weight_init
│   │   │   │   ├── monitor.py                                        # a run's live metrics, one line per metric, its value per process; while it tests, attack i of n and the test values so far (utils/attack_progress.py); the latest key-recovery report (snapshot); the TraceFlow Monitor's [Running] list
│   │   │   │   ├── orchestrator.py                                   # select runs, train_and_test per hash, reconcile registries
│   │   │   │   └── README.md                                         # directory guide
│   │   │   ├── model_architectures/                                  # hard-coded PyTorch networks
│   │   │   │   ├── __init__.py                                       # package marker (empty)
│   │   │   │   ├── multi_resnet.py                                   # MultiResNet, MultiResNetNoPermind (ResNet1D subclasses)
│   │   │   │   ├── multi_test.py                                     # MultiTest small test network
│   │   │   │   ├── public_cnn_1d.py                                  # 1-D ResNet50_1D and InceptionV3_1D (ASCAD paper baselines)
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   └── resnet.py                                         # BasicBlock1D, ResNet1D (registered as ResNetV1)
│   │   │   ├── sca/                                                  # data, train, test, attacks, metrics, key recovery
│   │   │   │   ├── converters/                                       # one module per dataset family: its official files -> the ASCAD layout (CHES_CTF_2018, AES_RD, DPAv4, AES_HD)
│   │   │   │   │   ├── __init__.py                                   # Converters: one module per dataset family, each with convert(inputs, output) that writes the
│   │   │   │   │   ├── aes_hd.py                                     # AES_HD to the ASCAD layout: the official traces and labels (AESHD/AES_HD_Dataset, commit 8baa486)
│   │   │   │   │   ├── aes_rd.py                                     # AES_RD (ikizhvatov/randomdelays-traces, ctraces_fm16x4_2.mat) to the ASCAD layout.
│   │   │   │   │   ├── ches_ctf_2018.py                              # CHES CTF 2018, AISyLab copy (ches_ctf.h5, AISyLab/EnsembleSCA) to the ASCAD layout.
│   │   │   │   │   └── dpav4.py                                      # DPA contest v4 as Zaid et al.
│   │   │   │   ├── __init__.py                                       # package marker (empty)
│   │   │   │   ├── ascad_data_loader.py                              # generate config-specific HDF5 with data contract; split datasets
│   │   │   │   ├── dataset_types.py                                  # database types: data[].type, the keys each type takes, sca.variant from the type, sources
│   │   │   │   ├── key_enumeration.py                                # AES-byte key enumeration algorithms (pure)
│   │   │   │   ├── key_recovery.py                                   # key-recovery reports from attack evidence
│   │   │   │   ├── ldd.py                                            # LDD and Lm metrics
│   │   │   │   ├── leakage_models.py                                 # AES intermediate, ID/HW/MSB leakage labels
│   │   │   │   ├── metrics.py                                        # classification and SCA metrics (GE, SR, rank)
│   │   │   │   ├── perform_attack.py                                 # repeated full-population attacks
│   │   │   │   ├── rank_curve.py                                     # one-based key-rank curves
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   ├── test.py                                           # test(): load checkpoint, run_test_loop on test.h5; --model = one-off request
│   │   │   │   ├── test_request.py                                   # make test: model names -> model_name_map -> run_map -> test-cmd on the training snapshot
│   │   │   │   └── train.py                                          # train(): contract, data, CV or standard training
│   │   │   ├── __init__.py                                           # package marker (empty)
│   │   │   └── README.md                                             # directory guide
│   │   ├── tests/                                                    # unit tests and their fixtures
│   │   │   ├── fixtures/                                             # test inputs built in a temporary folder: no test reads projects/
│   │   │   │   ├── projects/                                         # a small project's configuration, copied by the fixtures
│   │   │   │   │   └── ASCAD_FIXTURE/                                # the fixture project (ASCAD-shaped data, small models)
│   │   │   │   │       └── config/                                   # its configuration files
│   │   │   │   │           ├── dev.yaml                              # A test fixture.
│   │   │   │   │           ├── experiment_queue.yaml                 # A test fixture.
│   │   │   │   │           ├── graph_config.yaml                     # A test fixture.
│   │   │   │   │           ├── model_filter.yaml                     # make find_model: the trained models of this project that have given parameters
│   │   │   │   │           ├── model_judge.yaml                      # make judge: how the trained models are ranked and the best one selected
│   │   │   │   │           ├── params.yaml                           # A test fixture.
│   │   │   │   │           ├── prod.yaml                             # A test fixture.
│   │   │   │   │           ├── staging.yaml                          # A test fixture.
│   │   │   │   │           └── test_config.yaml                      # A test fixture.
│   │   │   │   ├── __init__.py                                       # package marker
│   │   │   │   ├── master_entries.yaml                               # A test fixture: the master.yaml entry of each fixture project (tests/fixtures/projects/<name>), by name.
│   │   │   │   ├── project.py                                        # A repository-shaped temporary root holding the fixture projects (tests/fixtures/projects/<name>), so a test
│   │   │   │   └── synthetic_models.yaml                             # A test fixture: small synthetic layer-list models written for the tests (600-sample traces).
│   │   │   ├── unit/                                                 # pytest unit tests
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   ├── test_addition.py                                  # trivial smoke test
│   │   │   │   ├── test_attack_progress.py                           # utils/attack_progress.py: attack i of n and the attack metrics so far while the test attacks, written …
│   │   │   │   ├── test_attack_trace_budget.py                       # perform_attack.<process>.attack_trace_budget (owner 2026-10-26): the traces of one attack.
│   │   │   │   ├── test_audit_2026_09_28.py                          # Regression tests for the 2026-09-28 system audit fixes.
│   │   │   │   ├── test_audit_2026_10_21.py                          # Fixes of the DL-SCA assessment of 2026-10-21 (MET-03, MET-04, MET-05).
│   │   │   │   ├── test_batch.py                                     # Batches: a common label for the runs made together (utils/batch.py).
│   │   │   │   ├── test_checkpoint_dir.py                            # paths.checkpoints exists only for a run that writes checkpoints (evaluation.validation.checkpointing).
│   │   │   │   ├── test_classification_metrics.py                    # Classification metrics of src/sca/metrics.py are exact count ratios.
│   │   │   │   ├── test_clearml_env_path.py                          # master.yaml names the ClearML credential file relative to the repository
│   │   │   │   ├── test_cli_data_entry.py                            # core.cli selects the data entry DATASET names and assumes none (the old default "ascad" failed
│   │   │   │   ├── test_code_defaults.py                             # The code's defaults for the keys a file may leave out equal the blueprint's written values (owner
│   │   │   │   ├── test_config_env_overrides.py                      # ENV override files (dev/staging/prod.yaml) over params.yaml: only keys that exist, only values that are
│   │   │   │   ├── test_config_freeze.py                             # A run reads its frozen copy of config/ (utils/config_freeze.py), and the copy plans exactly what the files do.
│   │   │   │   ├── test_config_schema.py                             # A key no code reads fails with ConfigError naming the file, the key path and the closest key
│   │   │   │   ├── test_config_view.py                               # utils/config_view.py: the resolved view written to the snapshot and the logged CONFIG.
│   │   │   │   ├── test_cv_partition_seed.py                         # cross_validation.partition_seed (W1 of the Zaid-Wouters critique): the fold partition has its own seed,
│   │   │   │   ├── test_cv_refit_setting.py                          # cross_validation.refit.enabled (owner ruling 2026-10-22): an internal setting, absent means true,
│   │   │   │   ├── test_data_entry_budget.py                         # data[].attack_trace_budget (owner 2026-10-27): the traces of one test attack in a Budget test of a run on a …
│   │   │   │   ├── test_data_files_contract.py                       # what a run records, and where
│   │   │   │   ├── test_data_loader.py                               # empty
│   │   │   │   ├── test_dataset_converters.py                        # Converted databases (src/sca/converters/, utils/dataset_fetch.ensure): the ASCAD layout from the official …
│   │   │   │   ├── test_dataset_fetch.py                             # A missing registered database is fetched once, checked against its published SHA-256 (utils/dataset_fetch.py).
│   │   │   │   ├── test_dataset_types.py                             # Database types (src/sca/dataset_types.py): the data-entry switch and ASCADf backward compatibility.
│   │   │   │   ├── test_delete_database.py                           # delete_database: only the selected runs go; shared files go with their last run.
│   │   │   │   ├── test_delete_database_tmux.py                      # make delete_database keeps every batch's tmux log (artifacts/<env>/tmux_logs/<batch>.txt): deleting runs …
│   │   │   │   ├── test_device.py                                    # A requested GPU that cannot be used fails the run ("GPU FAILED"), never a CPU fallback (2026-10-15).
│   │   │   │   ├── test_device_record.py                             # <run>/device.yaml: the device a run trained on and its timing probe (2026-10-15).
│   │   │   │   ├── test_epoch_table.py                               # utils/logger.format_epoch_table_lines: each epoch's block in the run's logs, a table: a header row
│   │   │   │   ├── test_experiment_queue.py                          # make experiment: commands in order, FORCE, stop at the first failure, no inherited run variables
│   │   │   │   ├── test_external_test_device.py                      # External tests on another device and another checkout root (2026-10-27): test_config.yaml test_request.device
│   │   │   │   ├── test_figure_sources.py                            # A figure's sources.json names the runs it was drawn from and is signed (2026-10-15).
│   │   │   │   ├── test_final_cv.py                                  # Codebase finalisation 2026-09-29: CV protocol and training loop (lane C).
│   │   │   │   ├── test_final_cv_diagnostics.py                      # Codebase finalisation 2026-09-29: CV diagnostics (lane C2).
│   │   │   │   ├── test_final_graph.py                               # GraphManager binds every job model (model_name or model_hash) to its run (SYS-08).
│   │   │   │   ├── test_final_identity.py                            # Experiment identity, params_out snapshots and run data (2026-09-29: SYS-05, SYS-10, SYS-28, SYS-29).
│   │   │   │   ├── test_final_models.py                              # Codebase finalisation (2026-09-29): model construction and weight init.
│   │   │   │   ├── test_final_orchestration.py                       # Orchestration, CLI entry points and registries (audit 2026-09-29, lane O).
│   │   │   │   ├── test_final_rank.py                                # Tie classification around the true key (audit SCA-01): ``d = s - t`` is
│   │   │   │   ├── test_focal_loss.py                                # trainer.loss.type: FocalLoss is torchvision.ops.sigmoid_focal_loss on the one-hot targets …
│   │   │   │   ├── test_framework_switch.py                          # deep_learning.framework: every deep-learning function comes from the library named.
│   │   │   │   ├── test_gpu_flags.py                                 # deployment/docker/gpu_flags.py: a CDI specification becomes plain podman flags (rootless GPU, no hook).
│   │   │   │   ├── test_graph_export.py                              # Finished runs into graph jobs (services/graph_manager/graph_export.py), on a small project.
│   │   │   │   ├── test_graph_groups.py                              # Graph job groups (2026-10-24): runs pooled into one series of a model_overlay curve, as Wouters et al.
│   │   │   │   ├── test_graph_manager.py                             # graph jobs, done_model_names.yaml, fold aggregation, metric catalog
│   │   │   │   ├── test_graph_marks.py                               # Graph job marks: a run's validation and test mean rank curves with the TraceFlow Monitor's three Done ranks
│   │   │   │   ├── test_graph_models_from.py                         # A graph job overlays another project's runs (models_from), reads a run at its own epoch …
│   │   │   │   ├── test_graph_overlays.py                            # Graph jobs' overlays and plot_type strip (TODO.md section 29): the Model Performance Report's GE graph (the
│   │   │   │   ├── test_graph_rules.py                               # A graph job's plot_type fits its metric; export keeps each format's settings under it; the
│   │   │   │   ├── test_graph_trace_budget.py                        # Graph jobs' trace_budget and test keys (graph_manager/trace_budget.py, owner 2026-10-26): the attack curves …
│   │   │   │   ├── test_graph_unfilled_job.py                        # A new project's graph_config.yaml holds the blueprint's empty job 0: drawing another job must not fail on it,
│   │   │   │   ├── test_hash_identity.py                             # Hash rule 2 and the runs made before it (owner 2026-11-03): editing master.yaml changes no run's hash.
│   │   │   │   ├── test_heartbeat.py                                 # utils/heartbeat.py: the run's beating file for the TraceFlow Monitor.
│   │   │   │   ├── test_inference.py                                 # empty
│   │   │   │   ├── test_keras_clipped_loss.py                        # trainer.loss.args.from_logits under deep_learning.framework: keras (core/framework_switch.py).
│   │   │   │   ├── test_key_enumeration.py                           # key enumeration: CV fail-fast, retired best-rank, reported rank, 256-candidate order, registries
│   │   │   │   ├── test_label_targets.py                             # Label targets (src/sca/leakage_models.py): sbox unchanged, sbox_masked (DPAv4), inv_sbox_hd (AES_HD).
│   │   │   │   ├── test_layer_list_limits.py                         # core.model.LAYER_LIST_LIMITS: the layers a params.yaml layer list cannot build on 1-D traces, each with
│   │   │   │   ├── test_linked_step_sweep.py                         # perform_attack.attack_step and validation.rank_step sweep together (zipped), never as a product.
│   │   │   │   ├── test_live_monitor.py                              # core/monitor.snapshot: a running run's latest metrics per process, as the TraceFlow Monitor shows them.
│   │   │   │   ├── test_metrics_logger_rerun.py                      # A rerun of the same model (FORCE, a resumed run) writes into the same run folder: its history rows from the
│   │   │   │   ├── test_model.py                                     # empty
│   │   │   │   ├── test_model_diagram.py                             # The planner's Download (services/visualization/vscode_monitor/model_diagram.py): the diagram drawn whole …
│   │   │   │   ├── test_model_explanation.py                         # Model-explanation figures (services/graph_manager/explain.py) on networks whose answer is known.
│   │   │   │   ├── test_model_filter.py                              # make find_model: conditions, operators, snapshot fallback, output
│   │   │   │   ├── test_model_import.py                              # Model import (utils/model_import.py, utils/model_import_weights.py): a released model tested through
│   │   │   │   ├── test_model_judge.py                               # model judge: metric directions, ranking, filters, outputs
│   │   │   │   ├── test_model_save.py                                # TODO §20: a model save that fails, or writes a file that does not read back, publishes nothing.
│   │   │   │   ├── test_monitor_metric.py                            # trainer.monitor_metric: what a run can monitor, and the refusal of a monitor it does not record.
│   │   │   │   ├── test_one_cycle_loop.py                            # OneCycleLR with each training loop's own length (owner ruling 2026-10-22): torch's own class and
│   │   │   │   ├── test_optimizer_args_wiring.py                     # deep_learning.<framework>.optimizer_args wired into trainer.optimizer.args by the sweep.
│   │   │   │   ├── test_option_lists.py                              # Option lists the config panel's menus show (services/visualization/vscode_monitor/choices.py)
│   │   │   │   ├── test_per_attack_ntge.py                           # per_attack_traces_to_ge_1: the papers' N̄tGE (Zaid Sect.
│   │   │   │   ├── test_portable_paths.py                            # Run artifacts name files relative to the repository root (utils/path_utils.portable_path), never with an
│   │   │   │   ├── test_precision.py                                 # trainer.precision: fp32 | tf32 | default.
│   │   │   │   ├── test_profiling_split.py                           # data[].profiling_split (2026-10-24): the profiling rows a run trains on, drawn from profiling_range by
│   │   │   │   ├── test_rank_base_retired.py                         # sca.rank_base is no longer a setting (TraceFlow ranks from 1): a config without it runs every
│   │   │   │   ├── test_recorded_only_listed.py                      # Owner 2026-10-27: a run records only what metrics_to_log names and its dependencies, in every record: the
│   │   │   │   ├── test_registry_records.py                          # the run and test registry records
│   │   │   │   ├── test_report_jobs.py                               # The per-configuration graph jobs of services/graph_manager/report_jobs.py (TODO.md §29): each passes the
│   │   │   │   ├── test_reproduce.py                                 # Reproducing runs from their params_out snapshots alone (utils/reproduce.py).
│   │   │   │   ├── test_retired_keys.py                              # sca.rank_base and data.multilabel are no longer settings (2026-10-19): a configuration without them
│   │   │   │   ├── test_seal.py                                      # Artifact seals (utils/seal.py): every format carries its own Ed25519 signature (2026-10-15).
│   │   │   │   ├── test_seed_null.py                                 # seed: null (2026-10-24): an unseeded run, as Zaid et al.'s and Wouters et al.'s code, which seed nothing.
│   │   │   │   ├── test_set_aside_sealed_run.py                      # A run folder sealed by another key (a shipped example run) is moved aside before this machine writes a run
│   │   │   │   ├── test_split_record.py                              # The rows each run trained on, beside its snapshot (owner 2026-11-03): recorded once, read back use-and-warn.
│   │   │   │   ├── test_status_share.py                              # The read-only status page (services/visualization/server/status.py): one link per person, checked on every
│   │   │   │   ├── test_test_cmd_named_runs.py                       # test-cmd -n tests registered runs from their own snapshots, as train-cmd -n trains them: params.yaml's
│   │   │   │   ├── test_test_request.py                              # make test: model names -> name map -> run map, rejected names
│   │   │   │   ├── test_timestamps.py                                # master.yaml timezone -> IANA zone; history rows replaced, not appended
│   │   │   │   ├── test_trace_scaler.py                              # Trace scaling (src/sca/ascad_data_loader.py modes, utils/trace_scaler.py): per-trace scaling
│   │   │   │   ├── test_trace_view.py                                # The planner's trace lines (services/visualization/vscode_monitor/trace_view.py): each layer's line is that
│   │   │   │   ├── test_traceflow_command.py                         # the traceflow command (traceflow/cli.py): the clone found, make run there, --version; the version, author and licence of pyproject.toml
│   │   │   │   ├── test_train.py                                     # empty
│   │   │   │   ├── test_trainable_parameters.py                      # trainable_parameters (2026-10-22): the training loop writes the
│   │   │   │   ├── test_trained_settings.py                          # key-recovery reports record the trained settings
│   │   │   │   ├── test_unattacked_test.py                           # perform_attack.test.attack_times: 0 (2026-09-30)
│   │   │   │   ├── test_utils.py                                     # empty
│   │   │   │   ├── test_validation_judge.py                          # utils/validation_judge.py: the per-epoch verdict on train and validation accuracy against chance, chance
│   │   │   │   ├── test_visualization_ensure.py                      # _ensure_visualization_cfg takes a project's visualization block from master.yaml; without a project name,
│   │   │   │   ├── test_vscode_monitor_py.py                         # Python helpers of the TraceFlow Monitor (services/visualization/vscode_monitor).
│   │   │   │   └── test_yamledit.py                                  # the panel's YAML edits: one value changed in place, comments and quoting kept, list items added and removed
│   │   │   ├── __init__.py                                           # package marker (empty)
│   │   │   └── README.md                                             # directory guide
│   │   ├── utils/                                                    # config, sweep, data, CV, registries, logging helpers
│   │   │   ├── __init__.py                                           # package marker (empty)
│   │   │   ├── aes.py                                                # AES_SBOX table
│   │   │   ├── artifact_utils.py                                     # create/rename run artifact directories
│   │   │   ├── atomic_io.py                                          # atomic text writes for the records under artifacts/
│   │   │   ├── attack_progress.py                                    # The test's progress while it attacks: attack i of n, and the attack metrics as they stand after i attacks.
│   │   │   ├── batch.py                                              # batch labels of runs (BATCH, make batch_label)
│   │   │   ├── checkpoint_policy.py                                  # best-validation checkpoint and test-model selection
│   │   │   ├── cli_helpers.py                                        # registered run's config from its snapshot; train_and_test (train in process, test-cmd subprocess)
│   │   │   ├── config_errors.py                                      # ConfigError: a configuration file names a key or a value TraceFlow does not take.
│   │   │   ├── config_freeze.py                                      # The frozen configuration of a run: the project's config folder, copied once when
│   │   │   ├── config_loader.py                                      # get_project_config: master.yaml + params.yaml + env/extra configs
│   │   │   ├── config_schema.py                                      # The keys TraceFlow reads from each configuration file, and the check that refuses any other.
│   │   │   ├── config_view.py                                        # The resolved view of a run configuration: what the run actually uses.
│   │   │   ├── container_guard.py                                    # assert code runs inside a container
│   │   │   ├── cross_validation.py                                   # CV plan, fold indices, manifest, finalization
│   │   │   ├── cross_validation_diagnostics.py                       # optional non-authoritative fold report
│   │   │   ├── cross_validation_helpers.py                           # per-fold/refit model, optimizer, loaders
│   │   │   ├── cross_validation_pipeline.py                          # full CV path: folds, aggregation, final refit
│   │   │   ├── data_reproducibility.py                               # params_out snapshot (atomic, snapshot_sha256, relative paths), enabled parent configs, generate or verify data_out and splits
│   │   │   ├── data_split.py                                         # train/val/test HDF5 splits and DataLoaders
│   │   │   ├── dataloader_utils.py                                   # DataLoader kwargs from cfg
│   │   │   ├── dataset_fetch.py                                      # a missing registered database: submodule, else official download; SHA-256 checked; converted
│   │   │   ├── delete_database.py                                    # make delete_database: remove one env's (or named models') runs from artifacts/
│   │   │   ├── device.py                                             # choose device, build model; a lost GPU fails the run (GPU FAILED), no CPU fallback
│   │   │   ├── device_record.py                                      # The device a run trained on, and a timing probe of that device.
│   │   │   ├── epoch_utils.py                                        # run_training_loop, run_test_loop
│   │   │   ├── error_handler.py                                      # catch_exceptions decorator
│   │   │   ├── flat_size.py                                          # compute Linear in_features for a CNN YAML (standalone; python utils/flat_size.py [arch.yaml])
│   │   │   ├── graph_config_sync.py                                  # artifacts/done_model_names.yaml, graph_config top models
│   │   │   ├── h5_metadata_utils.py                                  # batch/metadata unpacking, metric gating
│   │   │   ├── h5_utils.py                                           # HDF5 inspection and sample counting
│   │   │   ├── hash_identity.py                                      # a planned run's hash: rule 2 for a new run, an earlier run keeps its own
│   │   │   ├── heartbeat.py                                          # artifacts/<env>/heartbeat.json every 5 s for the TraceFlow Monitor
│   │   │   ├── key_enumeration_helper.py                             # completed-cycle key enumeration integration
│   │   │   ├── key_recovery_helper.py                                # final combined key-recovery summary
│   │   │   ├── label_checks.py                                       # verify stored labels match leakage model
│   │   │   ├── latest_test.py                                        # The latest test of a run, by kind (owner 2026-10-27): what the panel, the model judge, the graph manager …
│   │   │   ├── lifecycle_outcome.py                                  # key-recovery outcome patched into run_registry.json / test_registry.json
│   │   │   ├── logger.py                                             # logging, terminal printing
│   │   │   ├── loss_util.py                                          # CrossEntropyLoss / NLLLoss / FocalLoss from config
│   │   │   ├── metric_lines.py                                       # Metrics side by side: one line per metric, a column per process, the | separators in one row.
│   │   │   ├── metrics_logger.py                                     # per-epoch JSONL scalars + .npy arrays (one row per epoch; reruns replace)
│   │   │   ├── model_import.py                                       # Model import: test a model another study released, through TraceFlow's own test.
│   │   │   ├── model_import_weights.py                               # The imported run's step in place of training (src/sca/train.py, a snapshot with a
│   │   │   ├── model_naming.py                                       # experiment hash and model name
│   │   │   ├── model_preview.py                                      # save/print resolved model preview
│   │   │   ├── monitor_metric.py                                     # monitored metric and better-score test
│   │   │   ├── optimizer_util.py                                     # optimizer/scheduler from config
│   │   │   ├── output_transformation_util.py                         # Identity/Softmax/LogSoftmax on logits
│   │   │   ├── parameter_count.py                                    # Trainable parameters of a built model: the metric trainable_parameters
│   │   │   ├── path_utils.py                                         # resolve {{env}}/{{model_name}} path templates
│   │   │   ├── precision.py                                          # Floating-point precision of training and attacks: trainer.precision.
│   │   │   ├── README.md                                             # directory guide
│   │   │   ├── reproduce.py                                          # Reproduce runs from their params_out snapshots alone.
│   │   │   ├── resolver_mode.py                                      # when to run the model contract resolver
│   │   │   ├── run_lifecycle_logger.py                               # run_map start/complete/fail/interrupt
│   │   │   ├── run_map.py                                            # artifacts/run_map.jsonl store
│   │   │   ├── run_utils.py                                          # registry scope/selection, latest model lookup
│   │   │   ├── save_utils.py                                         # save model state_dict
│   │   │   ├── sca_sweep.py                                          # conditional sca: search-space compiler
│   │   │   ├── seal.py                                               # Artifact seals: every file TraceFlow writes carries its own Ed25519 signature,
│   │   │   ├── secrets.py                                            # read secrets from .env files / env vars
│   │   │   ├── seed.py                                               # seed Python/NumPy/PyTorch
│   │   │   ├── split_record.py                                       # the rows and folds a run trained on, beside its snapshot (use-and-warn)
│   │   │   ├── sweep_engine.py                                       # grid expansion, run identity, run_registry.json
│   │   │   ├── sweep_runner.py                                       # train sweep with retry/resume/filters
│   │   │   ├── sweep_test_runner.py                                  # test sweep over trained runs
│   │   │   ├── test_registry.py                                      # artifacts/test_registry.json store
│   │   │   ├── timestamps.py                                         # every written timestamp, in master.yaml's timezone (city -> IANA zone)
│   │   │   ├── trace_scaler.py                                       # trace_normalization.mode fitted: sklearn scalers fitted on the training traces; scaler.json
│   │   │   ├── tree_view.py                                          # print directory tree (standalone script)
│   │   │   ├── type_coerce.py                                        # strict config type coercion
│   │   │   └── validation_judge.py                                   # The validation judge: one line per epoch that reads the epoch's train and validation accuracy against chance.
│   │   ├── .dockerignore                                             # image build exclusions
│   │   ├── .gitignore                                                # service-level ignores
│   │   ├── __init__.py                                               # package marker
│   │   └── README.md                                                 # directory guide
│   ├── visualization/                                                # ClearML tracking; dashboards are placeholders
│   │   ├── clearml/                                                  # ClearML tracker + smoke test (live)
│   │   │   ├── clearml_smoke_test.py                                 # manual connectivity check against the default project's ClearML profile
│   │   │   ├── clearml_tracker.py                                    # ClearMLSettings, ClearMLTracker, NullTracker, build_tracker_from_run_context()
│   │   │   └── README.md                                             # directory guide
│   │   ├── cli/                                                      # empty placeholder (vizctl.py)
│   │   │   ├── __init__.py                                           # empty
│   │   │   └── README.md                                             # directory guide
│   │   ├── ingest/                                                   # empty placeholder (event bus, normalizer, ...)
│   │   │   ├── __init__.py                                           # empty
│   │   │   └── README.md                                             # directory guide
│   │   ├── mobile/                                                   # the status page: read-only runs for phones and shared links (live)
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── api_contract.md                                       # what /status.json holds
│   │   │   ├── index.html                                            # the page (home-screen meta tags; icon: vscode_monitor/brand/traceflow-web-*.png, the Activity Bar mark)
│   │   │   ├── manifest.js                                           # links the home-screen manifest with the link's token (Android: Install app)
│   │   │   ├── offline_cache.md                                      # what the page shows when the server cannot be reached
│   │   │   ├── polling_strategy.md                                   # when the page reads /status.json
│   │   │   ├── README.md                                             # directory guide
│   │   │   ├── shim.js                                               # gives the panel's state.js (CommonJS) a module object in the browser
│   │   │   ├── status.css                                            # light or dark as the phone is
│   │   │   └── status.js                                             # view(data, S, nowMs): one card per project; fetches /status.json every 10 s
│   │   ├── reports/                                                  # empty placeholder (html/pdf/bundle export)
│   │   │   ├── __init__.py                                           # empty
│   │   │   └── README.md                                             # directory guide
│   │   ├── schemas/                                                  # empty placeholder (events, metrics, status, dashboard)
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── dashboard.py                                          # empty; planned widget/panel layout contract
│   │   │   ├── events.py                                             # empty; planned event schema
│   │   │   ├── metrics.py                                            # empty; planned metric series model
│   │   │   ├── README.md                                             # directory guide
│   │   │   └── status.py                                             # empty; planned run/process status model
│   │   ├── server/                                                   # status.py: the status page's server (live); app.py, routes/, security/ empty
│   │   │   ├── routes/                                               # empty route modules (see routes/README.md)
│   │   │   │   ├── __init__.py                                       # empty
│   │   │   │   ├── auth.py                                           # empty; planned token/basic auth
│   │   │   │   ├── exports.py                                        # empty; planned png/pdf/csv/json export
│   │   │   │   ├── health.py                                         # empty; planned health endpoint
│   │   │   │   ├── metrics.py                                        # empty; planned metric queries
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   ├── runs.py                                           # empty; planned run listing/metadata
│   │   │   │   ├── status.py                                         # empty; planned process status/heartbeat
│   │   │   │   └── stream.py                                         # empty; planned SSE/WebSocket stream
│   │   │   ├── security/                                             # empty auth/CORS/rate-limit modules (see security/README.md)
│   │   │   │   ├── __init__.py                                       # empty
│   │   │   │   └── README.md                                         # directory guide
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── app.py                                                # empty; planned FastAPI/Flask app
│   │   │   ├── README.md                                             # directory guide
│   │   │   └── status.py                                             # read-only HTTP server (GET, one address, a token per person), share links, QR codes
│   │   ├── utils/                                                    # ensure.py, helpers.py, fig_theme.py (live); get_clearml_scope.py (unused); 4 empty files
│   │   │   ├── __init__.py                                           # empty
│   │   │   ├── ensure.py                                             # _ensure_visualization_cfg(): overwrite run_cfg["visualization"] from master.yaml (live)
│   │   │   ├── fig_theme.py                                          # colour themes of TraceFlow's figures: page, panel, ink, muted and eleven palette slots (live)
│   │   │   ├── get_clearml_scope.py                                  # script: prints visualization.clearml.scope for $PROJECT/default_project (unused)
│   │   │   ├── helpers.py                                            # _extract_trial_suffix, _probe_tcp, debug_resolve (live, via clearml_tracker)
│   │   │   ├── io.py                                                 # empty placeholder
│   │   │   ├── jsonl.py                                              # empty placeholder
│   │   │   ├── paths.py                                              # empty placeholder
│   │   │   ├── README.md                                             # directory guide
│   │   │   └── time.py                                               # empty placeholder
│   │   ├── vscode_monitor/                                           # TraceFlow Monitor: VS Code side panel (progress, queues, figures, config forms, buttons)
│   │   │   ├── brand/                                                # the TraceFlow mark, the panel's icons and the README lockups: a power trace running into a forward chevron
│   │   │   │   ├── instruction.md                                    # To set it: on github.com, open the repo → Settings → General → Social preview → Edit → Upload an image… → …
│   │   │   │   ├── make_brand.py                                     # builds the social PNG, both lockup SVGs, the extension icon, the web and share icons from one definition
│   │   │   │   ├── make_panel_diagram.py                             # draws the TraceFlow Monitor picture of README §1.5, numbered with its legend; rerun when the panel changes
│   │   │   │   ├── make_status_shots.py                              # photographs the status page (mobile/) as a phone shows it, for README §1.5 (Playwright's Chromium)
│   │   │   │   ├── status_phone_example_dark.png                     # README screenshot: the status page on a phone while a run trains, dark theme
│   │   │   │   ├── status_phone_home.png                             # README screenshot: the status page on a phone's home screen
│   │   │   │   ├── status_phone_now_light.png                        # README screenshot: the status page on a phone, light theme
│   │   │   │   ├── traceflow-icon.png                                # the VS Code extension's icon (Extensions view), 256x256
│   │   │   │   ├── traceflow-lockup-dark.svg                         # mark + wordmark (Trace thin, Flow heavy; outlined) for dark backgrounds: README title
│   │   │   │   ├── traceflow-lockup-light.svg                        # mark + wordmark for light backgrounds: README title
│   │   │   │   ├── traceflow-mark-dark.svg                           # for dark backgrounds (README header, GitHub dark theme)
│   │   │   │   ├── traceflow-mark-light.svg                          # for light backgrounds (README header, GitHub light theme)
│   │   │   │   ├── traceflow-share-dark.png                          # the share icon of the panel, dark theme
│   │   │   │   ├── traceflow-share-light.png                         # the share icon of the panel, light theme
│   │   │   │   ├── traceflow-social.png                              # 1280x640 GitHub social preview (Settings > General > Social preview)
│   │   │   │   ├── traceflow-web-180.png                             # the status page's home-screen icon, 180 px
│   │   │   │   ├── traceflow-web-192.png                             # the status page's home-screen icon, 192 px
│   │   │   │   ├── traceflow-web-512.png                             # the status page's home-screen icon, 512 px
│   │   │   │   ├── traceflow.svg                                     # the mark in currentColor (also the VS Code Activity Bar icon)
│   │   │   │   ├── TraceFlow_Monitor_dark.svg                        # README picture of the panel, dark theme (numbered parts)
│   │   │   │   ├── TraceFlow_Monitor_light.svg                       # README picture of the panel, light theme (numbered parts)
│   │   │   │   └── traceflow_panel.svg                               # the same, by the viewer's system setting
│   │   │   ├── syntaxes/                                             # colouring of the arrows in TraceFlow's log lines (VS Code grammar)
│   │   │   │   └── traceflow-log-arrows.tmLanguage.json              # the grammar that colours the arrows in TraceFlow log lines
│   │   │   ├── test/                                                 # node --test: state, history, gpu, commands, extension, edit, actions
│   │   │   │   ├── actions.test.js                                   # 'use strict';
│   │   │   │   ├── commands.test.js                                  # 'use strict';
│   │   │   │   ├── edit.test.js                                      # 'use strict';
│   │   │   │   ├── extension.test.js                                 # 'use strict';
│   │   │   │   ├── extension_stub.js                                 # 'use strict';
│   │   │   │   ├── gpu.test.js                                       # 'use strict';
│   │   │   │   ├── graphforms.test.js                                # 'use strict';
│   │   │   │   ├── history.test.js                                   # 'use strict';
│   │   │   │   ├── loggrammar.test.js                                # The .log grammar injection: an epoch block's value followed by ▲ is traceflow.better.log, one followed by ▼
│   │   │   │   ├── menus.test.js                                     # 'use strict';
│   │   │   │   ├── mobile.test.js                                    # 'use strict';
│   │   │   │   ├── paramsforms.test.js                               # 'use strict';
│   │   │   │   ├── planner.test.js                                   # 'use strict';
│   │   │   │   ├── state.test.js                                     # 'use strict';
│   │   │   │   └── webview.test.js                                   # 'use strict';
│   │   │   ├── webview/                                              # panel.html, panel.css, panel.js: the side view and the run detail tab
│   │   │   │   ├── menus.js                                          # The config forms' menus: which options a key takes, from the rules of choices.py.
│   │   │   │   ├── panel.css                                         # Minimalist; every colour from the editor theme.
│   │   │   │   ├── panel.html                                        # <!DOCTYPE html>
│   │   │   │   ├── panel.js                                          # Draws what extension.js sends and posts clicks back.
│   │   │   │   ├── planner.css                                       # everywhere, a theme hue per layer group (cards and bars), no inline styles (the webview CSP).
│   │   │   │   ├── planner.html                                      # <!DOCTYPE html>
│   │   │   │   ├── planner.js                                        # Plan a Model, the page (an editor tab beside the panel).
│   │   │   │   └── planner_core.js                                   # Plan a Model, the logic (no DOM): the Type skeletons and their settings (numbers typed, steps and words …
│   │   │   ├── __init__.py                                           # package marker
│   │   │   ├── choices.py                                            # The options of the config keys that take one of a known set, for the panel's menus.
│   │   │   ├── commands.js                                           # one shell line per button (tmux tf-<project>, make, the sca env)
│   │   │   ├── extension.js                                          # VS Code glue: polls, watchers, forms, buttons
│   │   │   ├── gpu.js                                                # nvidia-smi CSV -> GPUs, rolling history
│   │   │   ├── history.js                                            # .npy rank curves, JSONL histories, sparkline paths
│   │   │   ├── install.sh                                            # make panel: pack + code --install-extension
│   │   │   ├── layout.py                                             # export (projects, paths, queues, jobs, configs), scaffold, plan
│   │   │   ├── make_blueprint.py                                     # builds and checks config/blueprint from a project's config (from-project, check, sync, complete)
│   │   │   ├── model_check.py                                        # a model built as a run builds it: each layer's output shape (walk: PyTorch or Keras)
│   │   │   ├── model_diagram.py                                      # the planner's Download: the model's diagram (Full Version, Layer cards, Scaled Sparkline; Matplotlib), saved as graph_manager saves figures into paths.model_preview, copied into its runs' model_out
│   │   │   ├── pack.py                                               # .vsix with the standard library
│   │   │   ├── package.json                                          # extension manifest: view container, view, settings
│   │   │   ├── README.md                                             # what the panel shows, buttons, editing rules
│   │   │   ├── state.js                                              # heartbeat + run registry -> light, progress, tiles, queue and figure states
│   │   │   ├── trace_view.py                                         # the planner's trace lines: one trace or a range through a design or a trained run; key recovery
│   │   │   ├── yamledit.py                                           # config form tree; one span-preserving, hash-guarded, verified edit
│   │   │   └── yamlspan.py                                           # node spans of a YAML text (libyaml when present)
│   │   ├── web/                                                      # empty placeholder (templates, static, components, assets)
│   │   │   ├── assets/                                               # logo.svg (empty)
│   │   │   │   ├── logo.svg                                          # empty (0 bytes)
│   │   │   │   └── README.md                                         # directory guide
│   │   │   ├── components/                                           # charts.js, layout.js, tables.js (empty)
│   │   │   │   ├── charts.js                                         # empty; planned chart components
│   │   │   │   ├── layout.js                                         # empty; planned panes/tabs
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   └── tables.js                                         # empty; planned sortable tables
│   │   │   ├── static/                                               # app.js, styles.css (empty)
│   │   │   │   ├── app.js                                            # empty; planned dashboard script
│   │   │   │   ├── README.md                                         # directory guide
│   │   │   │   └── styles.css                                        # empty; planned stylesheet
│   │   │   ├── templates/                                            # index.html (empty)
│   │   │   │   ├── index.html                                        # empty; planned dashboard page
│   │   │   │   └── README.md                                         # directory guide
│   │   │   ├── __init__.py                                           # empty
│   │   │   └── README.md                                             # directory guide
│   │   ├── __init__.py                                               # empty
│   │   ├── README.md                                                 # directory guide
│   │   └── readme_clear_ml_setup.md                                  # notes for deploying a self-hosted ClearML server stack
│   ├── __init__.py                                                   # package marker
│   └── README.md                                                     # overview of all services and how they connect
├── traceflow/                                                        # TraceFlow as a pip package: the traceflow command (pip install .)
│   ├── __init__.py                                                   # the version, read from the installed package
│   ├── __main__.py                                                   # python -m traceflow
│   ├── cli.py                                                        # the traceflow command: make in the clone, from any directory
│   └── README.md                                                     # directory guide: install, use
├── .dockerignore                                                     # what the image build leaves out (credentials, data, artifacts, .git)
├── .gitignore                                                        # files git never tracks: credentials, downloaded databases and models, caches, run scratch
├── LICENSE                                                           # MIT licence
├── Makefile                                                          # every entry point: orchestrate, experiment, import, test, judge, graph, verify, the container
├── pyproject.toml                                                    # TraceFlow as a pip package: name, version 1.0.0, author, MIT, the traceflow command; dependencies = requirements.txt
├── README.md                                                         # repository manual (start here)
├── TODO.md                                                           # half-developed features and where to pick up
└── Traceflow_tree.md                                                 # this tree: every file and directory, one line each
```
