# EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released: ANSSI's released MLPbest, tested by TraceFlow

TraceFlow takes the MLPbest model ANSSI released with the ASCAD database, rebuilds it as a TraceFlow model,
copies ANSSI's weights in, proves the copy exact, and attacks it with TraceFlow's own test, the way ANSSI's
script attacks it. Nothing trains. The sibling example
[`EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow`](../EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/README.md)
trains the same architecture with ANSSI's settings and draws both test curves in one figure.

## What this example is for
- **Testing a model someone else released**, without retraining it: a published model's results under one
  protocol you control, beside your own models.
- **The equality gate.** Before any test, TraceFlow's rebuilt model and the released file must give the same
  class probabilities on every test trace; otherwise the run stops. A result is never reported for a model
  that only resembles the released one.
- **The reference for the sibling example**: what ANSSI's own trained model reaches under the same test.

## How the experiment was planned
| Question | Answer in this project |
|---|---|
| What is tested? | ANSSI's released `mlp_best_ascad_desync0_node200_layernb6_epochs200_classes256_batchsize100.h5` |
| Under which test? | ANSSI's: one attack, in file order, on the first 1,000 attack traces of ASCAD (`ASCAD_test_models.py`, `num_traces: 1000`) |
| What is measured? | the rank of the correct key against the number of attack traces, and `traces_to_ge_1` |
| What must hold first? | the equality gate: the rebuilt model equals the released one on all 1,000 test traces |
| Cost | under a minute: one import, one test |

## Sources
| Source | Where | Used for |
|---|---|---|
| Benadjila, Prouff, Strullu, Cagli, Dumas: *Deep learning for side-channel analysis and introduction to ASCAD database*, JCEN 10, 2020 | the paper | the model |
| ANSSI's released models | ANSSI's ASCAD data package; SHA-256 in https://github.com/ANSSI-FR/ASCAD (`ATMEGA_AES_v1/ATM_AES_v1_fixed_key/Readme.md`) | the model file |
| The ASCAD database | ANSSI's data package (fetched by TraceFlow, SHA-256 checked) | `ASCAD.h5` |

The model is ANSSI's, under ANSSI's licence: it is downloaded from ANSSI and never copied into this
repository (`released/.gitignore`). The run files shipped here hold no weights.

## The settings
| File | What it says |
|---|---|
| `released/released_models.yaml` | where ANSSI publishes the model, and its SHA-256 |
| `released/fetch.py` | downloads the model's own bytes from ANSSI's 4.4 GB package (HTTP range requests, about 2.9 MB) and keeps the file only with ANSSI's SHA-256 |
| `config/import_config.yaml` | the import: the file and its SHA-256, the data entry `ascad`, `sca.leakage_model: ID`, seed 42, the test attack (`attack_times: 1`, `shuffle: false`, `attack_step: 1`) |
| `config/params.yaml` | the data entry `ascad` (attack traces 0–10,000, test 0–999, samples 0–700, desync 0, no scaling) and the architecture the file holds (`ASCAD_MLPbest`) |

## Run it
The import shipped here is DONE, so `make import` alone reports nothing to import. To import and test ANSSI's
model again on your machine (the shipped run is kept, moved unchanged to
`artifacts/dev/set_aside/db7e1095b976a3fc/generated_models/mlp_best_desync0_released/`):
```bash
conda activate sca          # TraceFlow's environment (setup.sh made it); make stops without it
python3 projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/released/fetch.py      # ANSSI's model, checked
make import ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released FORCE=1
```
`FORCE=1` also runs the image build again; podman reuses its cached layers when the Dockerfile and
`requirements.txt` are unchanged. The panel's Configs → `import_config.yaml` → Import runs only imports that are not DONE, so use the lines
above for this one. The first run downloads the ASCAD database from ANSSI (a 4.4 GB archive, about 25 minutes
at 3 MB/s) and checks its SHA-256.

## Read the result
| What | Where |
|---|---|
| the equality gate | the run's log (`Model import gate: passed on 1000 test traces (max \|dp\| 0, ...)`) and its import record |
| the test (key rank, `traces_to_ge_1`) | `artifacts/dev/generated_models/mlp_best_desync0_released/metrics/key_recovery/test.json` |
| the run's code, image and GPU | `artifacts/dev/generated_models/mlp_best_desync0_released/device.yaml` |

**Expected:** the gate passes with an exact match (largest probability difference 0, the same top class on
all 1,000 traces), and **`traces_to_ge_1` = 378**: after 378 attack traces the correct key stays at rank 1.
Measured on 2026-11-30 (the run shipped here) in the rootless podman container on an RTX 5090; every run
since 2026-11-26 gave the same.
`make verify ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released` checks every file's seal.

## What is shipped of the run
The import writes 20 files (96 MB) into its run folder; 15 of them (124 KB) are shipped, with the five
project records under `artifacts/`. The complete tree, with what is left out marked:
```text
artifacts/
├── run_registry.json, test_registry.json, run_map.jsonl,       # the project's records of its runs
│   model_name_map.json, done_model_names.yaml
├── .done_model_names.yaml.lock, .test_registry.json.lock       # left out: file locks
└── dev/
    ├── heartbeat.json, attack_progress.json                    # left out: the live status of the import
    └── generated_models/mlp_best_desync0_released/
        ├── device.yaml                                         # the commit, image, GPU and signing key of the run
        ├── config/              params.yaml (frozen), rows.npz (the trace rows it read)
        ├── data/                ascad.h5, train.h5, val.h5, test.h5   # left out: ANSSI's traces
        ├── logs/                all_logs.log, Training.log (the gate's line), Testing.log
        ├── metrics/             key_recovery/test.json, attack_metrics/ (test history, the test's rank arrays)
        └── model/               mlp_best_desync0_released_import.json (the file, its SHA-256, the gate),
            │                    checkpoint_manifest.json, resolved_model.json, resolved_model.yaml
            └── mlp_best_desync0_released_trained.pt            # left out: ANSSI's weights
```

| Left out | Files | Size | Why | To have it |
|---|---|---|---|---|
| `data/*.h5` | 4 | 94 MB | ANSSI's traces: TraceFlow never redistributes a dataset | an import downloads `ASCAD.h5` from ANSSI and writes them |
| `model/mlp_best_desync0_released_trained.pt` | 1 | 1.4 MB | ANSSI's released weights, copied tensor for tensor into TraceFlow's model by the import (`tensors_copied: 12` in the import record); nothing of it is trained by TraceFlow | `released/fetch.py`, then `make import ... FORCE=1` (under "Run it") |
| `heartbeat.json`, `attack_progress.json`, the two `.lock` files | 4 | 1 KB | written while the import runs; they hold no result | written by the next import |

`make verify` and figures 1 and 5 of the sibling example work from the shipped files alone.
