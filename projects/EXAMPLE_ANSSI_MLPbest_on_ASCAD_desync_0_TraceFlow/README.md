# EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow: ANSSI's MLPbest, trained by TraceFlow

TraceFlow trains ANSSI's MLPbest architecture on ASCAD (fixed key, no desynchronisation) with ANSSI's
training settings, measures how stable that training is over ten cross-validation folds, then trains one
model on all profiling traces and attacks it exactly as ANSSI's own script attacks a model. The sibling
example [`EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released`](../EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/README.md)
attacks ANSSI's released model the same way, so the two test curves are directly comparable (graph job 1).

## What this example is for
- **A complete, working study to copy.** One data entry, one model, one queue, one figure: every file a
  study needs, filled in. Start your own project from a copy of `config/` (guide
  [09 Designing experiments](../../services/doc/09_designing_experiments.md)).
- **TraceFlow's training protocol on a known model.** Ten folds show the spread of one training recipe;
  the refit is the model a paper would report.
- **A reproducibility check.** `check.py` compares a new run with the run shipped here (`expected/`):
  the same configuration, seed and image give the same curves, value for value.

## How the experiment was planned
| Question | Answer in this project |
|---|---|
| What is studied? | ANSSI's MLPbest training recipe on ASCAD desync 0, under TraceFlow |
| What varies? | nothing: one configuration (every list in `params.yaml` holds one value), one run |
| What is fixed, and from where? | the architecture and training settings below, from ANSSI's code and released model |
| What is measured? | the rank of the correct key against the number of attack traces (`mean_attack_rank_curve`), and `traces_to_ge_1`, the traces after which the guessing entropy stays at 1 |
| On which traces? | validation: each fold's held-out profiling traces; test: the first 1,000 attack traces, as ANSSI's `ASCAD_test_models.py` (`num_traces: 1000`) |
| Repetitions | ten folds (seeds 42 + k); one refit (seed 42) |
| Cost | 11 trainings of 200 epochs; about 80 minutes on one RTX 5090 |

## Sources
| Source | Where | Used for |
|---|---|---|
| Benadjila, Prouff, Strullu, Cagli, Dumas: *Deep learning for side-channel analysis and introduction to ASCAD database*, JCEN 10, 2020 | the paper | the model and the dataset |
| ANSSI's code and released models | https://github.com/ANSSI-FR/ASCAD (`ASCAD_train_models.py`, `ASCAD_test_models.py`, `ATMEGA_AES_v1/ATM_AES_v1_fixed_key/`) | the architecture, the training settings, the test protocol |
| The ASCAD database | ANSSI's data package (fetched by TraceFlow, SHA-256 checked) | `ASCAD.h5` |

## The protocol (`config/params.yaml`)
| Setting | Value | Why |
|---|---|---|
| framework | `deep_learning.framework: keras` (Keras 3 on its PyTorch backend), Glorot uniform weights, zero biases, Keras's optimizer arguments (`deep_learning.keras`) | ANSSI trained with Keras |
| model `ASCAD_MLPbest` | Flatten, then 5 × Dense(200, ReLU), then Dense(256): 352,456 trainable parameters | ANSSI's `mlp_best` with `node=200`, `layer_nb=6` (the released file's name) |
| training | RMSprop, learning rate 1e-5, 200 epochs, batch 100, cross-entropy, no early stopping, no scheduler | the released file's name and ANSSI's training script |
| data `ascad` | profiling traces 0–50,000, attack traces 0–10,000, samples 0–700, desync 0, no scaling | ASCAD's fixed-key database as published |
| label | `sca.leakage_model: ID` (256 classes), byte 2 (the `ASCADf` type's byte) | ANSSI's target: `Sbox[p[2] ^ k[2]]` |
| cross-validation | 10 folds, `k_fold`, shuffled, then a refit on all 50,000 profiling traces | TraceFlow's protocol: ANSSI trained one model; the refit is that model |
| test | one attack, in file order, on attack traces 0–999 (`perform_attack.test`: `attack_times: 1`, `shuffle: false`); a rank after every trace | ANSSI's test (it ranks every 10th trace; every trace includes those) |
| validation | each fold's held-out profiling traces, ranked after every epoch (`validation_range` is read only without cross-validation) | no validation step ever sees an attack trace |
| model tested | the final epoch (`evaluation.test.load_model: final_epoch`) | ANSSI's released model is the one after 200 epochs (its file name) |
| metrics | `metrics_to_log`: rank curves, final ranks, `traces_to_ge_1`, accuracy, fit time, trainable parameters, training and validation objectives | what the figure and the check read |

**Known differences from ANSSI's run:** Keras 3 on PyTorch instead of Keras 2.1.1 on TensorFlow (the same
initialisers and optimizer arguments, a different numeric backend), and a different random draw of the
initial weights. A TraceFlow model therefore never equals ANSSI's weight for weight; it is compared by its
attack results.

## Run it
The run shipped here is DONE, so the queue alone reports nothing left to run. To train it again on your
machine (about 80 minutes on one GPU, under the same name and hash; the shipped run is kept, moved unchanged to
`artifacts/dev/set_aside/db7e1095b976a3fc/generated_models/mlpbest_d0_TraceFlow/`):
```bash
conda activate sca          # TraceFlow's environment (setup.sh made it); make stops without it
make experiment ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow QUEUE=mlpbest_d0 FORCE=1
python projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/check.py      # your run against expected/
```
`FORCE=1` also runs the image build again; podman reuses its cached layers when the Dockerfile and
`requirements.txt` are unchanged. The panel: this project's section → Queues → `mlpbest_d0` → Start → *Start
with FORCE=1*. The first run downloads
the ASCAD database from ANSSI (a 4.4 GB archive, about 25 minutes at 3 MB/s) and checks its SHA-256.

## Read the result
| What | Where |
|---|---|
| each fold's validation curve and their mean | `artifacts/dev/generated_models/mlpbest_d0_TraceFlow/cross_validation/aggregate/` |
| the refit's test (key rank, `traces_to_ge_1`) | `artifacts/dev/generated_models/mlpbest_d0_TraceFlow/metrics/key_recovery/test.json` |
| the run's code, image and GPU | `artifacts/dev/generated_models/mlpbest_d0_TraceFlow/device.yaml` |

**Expected** (the run shipped here, `mlpbest_d0_TraceFlow`, made from the release's code (the commit in its `device.yaml`) with the image
`sidechannel:dev-70089aa88552` on an RTX 5090, measured on 2026-11-30):
- the test (first 1,000 attack traces, in file order, one attack): the key byte 0xE0 recovered,
  **`traces_to_ge_1` = 611**; ANSSI's released model under the same test: 378;
- the ten folds (each on its 5,000 held-out profiling traces): `traces_to_ge_1` from **201 to 2,248**
  (median 850.5); the mean curve over the folds reaches 1 for good at 2,248 traces.

Both test results lie inside the spread of the ten folds: one training recipe, trained ten times, reaches the
key anywhere between 201 and 2,248 traces, so the difference between 611 and 378 is of the size training alone
produces. Every run of this configuration with the same seed gave the same values (every rank of every epoch):
folds 1-4 of a run on an earlier build of the image, and all ten folds and the test of the runs of 2026-11-27,
2026-11-28 and 2026-11-30 (the one shipped is the last).

## What is shipped of the run
The run writes 6,085 files (503 MB) into its folder; 102 of them (26 MB) are shipped, with the five project
records under `artifacts/`. The complete tree, with what is left out marked:
```text
artifacts/
├── run_registry.json, test_registry.json, run_map.jsonl,       # the project's records of its runs
│   model_name_map.json, done_model_names.yaml
├── .done_model_names.yaml.lock, .test_registry.json.lock       # left out: file locks
└── dev/
    ├── heartbeat.json, attack_progress.json                    # left out: the queue's live status
    └── generated_models/mlpbest_d0_TraceFlow/
        ├── device.yaml                                         # the commit, image, GPU and signing key of the run
        ├── config/              params.yaml (frozen), rows.npz (the trace rows of every fold)
        ├── cross_validation/    manifest.yaml, fold_indices.npz, folds/fold_01..10/fold_result.yaml, aggregate/ (6 files)
        ├── data/                ascad.h5, train.h5, test.h5    # left out: ANSSI's traces
        ├── graphs/              job_002, job_003, job_004 (figures 2-4)
        ├── logs/                all_logs.log, Training.log, Testing.log
        ├── model/               mlpbest_d0_TraceFlow_trained.pt (trained by TraceFlow), checkpoint_manifest.json,
        │                        resolved_model.json, resolved_model.yaml
        └── metrics/
            ├── key_recovery/test.json                          # the test of the refit
            ├── attack_metrics/  scalars/ (train and test history), arrays/test/ (the test's rank arrays)
            └── cross_validation/
                ├── mean/scalars/                               # the mean over the folds, every epoch
                └── fold_01 .. fold_10/
                    ├── scalars/                                # train and validation history, every epoch
                    ├── key_recovery/validation_best.json
                    ├── key_recovery/validation_history.jsonl   # left out
                    └── arrays/validation/final_ranks/, mean_attack_rank_curve/, per_attack_curves/
                        ├── ep0001.npy .. ep0199.npy            # left out
                        └── ep0200.npy                          # shipped: the last epoch
```

| Left out | Files | Size | Why | To have it |
|---|---|---|---|---|
| `data/*.h5` | 3 | 93 MB | ANSSI's traces: TraceFlow never redistributes a dataset | a run downloads `ASCAD.h5` from ANSSI and writes them |
| the folds' rank arrays of epochs 1-199 | 5,970 | 320 MB | size; every scalar of every epoch is shipped, and the arrays of epoch 200 | train the run again (`FORCE=1`, under "Run it") |
| `key_recovery/validation_history.jsonl` of each fold | 10 | 63 MB | size: the key-recovery diagnostics of every epoch; `validation_best.json` is shipped | train the run again |
| `heartbeat.json`, `attack_progress.json`, the two `.lock` files | 4 | 1 KB | written while the queue runs; they hold no result | written by the next run |

`check.py`, `make verify` and all five figures work from the shipped files alone.

## Figures
Each figure is a job of `config/graph_config.yaml`: `make graph ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow GRAPH_ID=<n>`
(the panel: Figures → Draw). A figure of one run is written into the run's `graphs/`, a figure of both
projects into `graphs/jobs/`.

| Job | What it shows | Written to |
|---|---|---|
| 1 | the test: TraceFlow's refit and ANSSI's released model, key rank against attack traces (log axis) | `graphs/jobs/job_001_traceflow_vs_anssi_test/` |
| 2 | the ten folds' validation curves and their mean: the spread of one recipe | the run's `graphs/job_002_folds_validation_rank/` |
| 3 | training and validation cross-entropy per epoch, mean over the folds with +/- one std (chance: ln 256 = 5.545) | the run's `graphs/job_003_objectives/` |
| 4 | Benadjila et al.'s Fig. 14 (left), MLP best, recreated: the mean rank over the ten folds against the number of traces (TraceFlow's rank is one-based: the paper's rank + 1) | the run's `graphs/job_004_ascad_fig14_mlpbest/` |
| 5 | Fig. 14's layout on the test traces: both models at their last epoch, one attack | `graphs/jobs/job_005_ascad_fig14_layout_test/` |

Figure 3 shows the validation loss lowest near epoch 15 and rising after it while the training loss keeps
falling: the model overfits by the loss, and the rank still recovers the key.

## Check a run of your own
```bash
python projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/check.py            # exit 0: bit-identical
make verify ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow           # every file's seal
```
`check.py` finds your run by what it is (model `ASCAD_MLPbest` on `ascad`), not by its name, and compares
its fold curves and test curve with `expected/`: equal value for value, or the largest difference per fold.
Another GPU or library version may differ in the last digits; the same image on the same GPU should not.
