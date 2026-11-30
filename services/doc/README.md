# services/doc

Troubleshooting guides and the command-line reference for TraceFlow. TraceFlow
is used from the TraceFlow panel in VS Code (root [README](../../README.md),
§1); these guides are for what the panel cannot fix, numbered in the order you
usually meet the problems: set up the host, the container runtime,
permissions, then runs, judging and figures. Guide 08 gives the panel's steps
as `make` commands; guide 09 how to design a study.

| # | Guide | Covers |
|---|---|---|
| 01 | [Setting up the `sca` environment](01_setting_up_the_sca_environment.md) | `scripts/setup.sh` and `infra/environment/setup_sca_env.sh`: conda, Python 3.12, Terms of Service, cu128 wheels, pinned requirements, TraceFlow itself (`pip install .`, the `traceflow` command), re-runs, prompts, apt, GPU checks, NumPy 2 upgrades, VS Code-only panel |
| 02 | [Container runtime and image build](02_container_runtime_and_image_build.md) | rootless podman: podman missing, sub-UIDs, GPU in the container, DNS, leftover containers, a failed run, killing a build, disk space, rebuilds |
| 03 | [File permissions](03_file_permissions.md) | files someone else owns, pip `--user`, mount sources, script permissions, stale lock files |
| 04 | [Running experiments](04_running_experiments.md) | `ENV`/`HY`/`PROJECT`, DONE trials and `FORCE`, `DATASET`/`MODEL_ID`, sweep size, key enumeration vs cross-validation, data errors, OOM, logs, `make test` and snapshot checks, `weight_init`, rejected cross-validation settings, `ConfigError` for a wrong key in any configuration file |
| 05 | [Model judge and graphs](05_model_judge_and_graphs.md) | `make judge` and `make graph` errors, missing metrics and models, job validation, models by name or hash, cross-validation fold checks |
| 06 | [Python imports and tests](06_python_imports_and_tests.md) | `PYTHONPATH`, unit tests, lint, stale code in containers |
| 07 | [Git and GitHub](07_git_and_github.md) | clone, SSH keys, a fork and a pull request, keeping a fork current, what never goes into a commit |
| 08 | [TraceFlow from the command line](08_command_line.md) | every panel button as its `make` command, tmux by hand, a first run, every `make` target and variable |
| 09 | [Designing experiments](09_designing_experiments.md) | from a question to runs: a project, the data entry, the model, training, sweeps and the run count, evaluation, queues, a trial run, judging, figures and verification, a checklist |
| 10 | [To the developers](10_to_the_developers.md) | Changing the system safely: configuration keys and `utils/config_schema.py`, new config files, the run hash, `ConfigError`, dataset types, the blueprint, dependencies and the image, the panel, the checks before a merge |
| 11 | [The status page](11_phone_status_share.md) | the runs on a phone and links to share them: start, add a person, home screen, withdraw, who can open the links (same network, VPN, public, SSH only), a link that does not open, what a link can see |
| 12 | [Tamper-evident artifacts](12_tamper_evident_artifacts.md) | the Ed25519 seal in every file a run writes, where each format keeps it, what a broken seal stops, the signing key, `make verify` and `make seal` |
| — | [Tutorial: training every dataset type](TUTORIAL.md) | ASCADf, ASCADr, CHES_CTF_2018, AES_RD, DPAv4, AES_HD: fetching, data entries, `sca.attack_byte`, cross-validation, models that recover the key, reading the runs, the 2026-10-18 verification |
| — | [Repository tree](../../Traceflow_tree.md) | Every directory and file with a one-line purpose |

## Other files

```text
services/doc/
├── README.md               # this index
├── 01_…12_*.md             # the guides above
└── TUTORIAL.md             # training every dataset type
```

The repository tree: [`../../Traceflow_tree.md`](../../Traceflow_tree.md).

## Depends on / used by

Documentation only. Linked from the root [README](../../README.md).

## TODOs

None.
