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
```bash
python3 projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/released/fetch.py      # ANSSI's model, checked
make import ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released
```
The panel: this project's section → Configs → `import_config.yaml` → Import.

## Read the result
| What | Where |
|---|---|
| the equality gate | the run's log (`Model import gate: passed on 1000 test traces (max \|dp\| 0, ...)`) and its import record |
| the test (key rank, `traces_to_ge_1`) | `artifacts/dev/generated_models/mlp_best_desync0_released/metrics/key_recovery/test.json` |
| the run's code, image and GPU | `artifacts/dev/generated_models/mlp_best_desync0_released/device.yaml` |

**Expected:** the gate passes with an exact match (largest probability difference 0, the same top class on
all 1,000 traces), and **`traces_to_ge_1` = 378**: after 378 attack traces the correct key stays at rank 1.
Measured on 2026-11-26 three times, identically, in the rootless podman container on an RTX 5090.
`make verify ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released` checks every file's seal.
