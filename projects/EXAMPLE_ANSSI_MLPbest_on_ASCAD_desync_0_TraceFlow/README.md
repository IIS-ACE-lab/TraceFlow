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
```bash
make experiment ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow QUEUE=mlpbest_d0
```
The panel: this project's section → Queues → `mlpbest_d0` → Start. The first run downloads `ASCAD.h5`
from ANSSI and checks it.

## Read the result
| What | Where |
|---|---|
| each fold's validation curve and their mean | `artifacts/dev/generated_models/<run>/cross_validation/aggregate/` |
| the refit's test (key rank, `traces_to_ge_1`) | `artifacts/dev/generated_models/<run>/metrics/key_recovery/test.json` |
| TraceFlow's model beside ANSSI's | graph job 1 (`config/graph_config.yaml`): `make graph ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow GRAPH_ID=1` |
| the run's code, image and GPU | `artifacts/dev/generated_models/<run>/device.yaml` |

**Expected** (the run shipped here, `mlpbest_d0_TraceFlow`, made with the image `sidechannel:dev-70089aa88552` on an RTX 5090):
- the test: `traces_to_ge_1` = `<N>` (ANSSI's released model under the same test: 378);
- the ten folds: `traces_to_ge_1` of their mean curve = `<N>`; per fold `<min>`–`<max>`.

## Check a run of your own
```bash
python projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/check.py            # exit 0: bit-identical
make verify ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow           # every file's seal
```
`check.py` finds your run by what it is (model `ASCAD_MLPbest` on `ascad`), not by its name, and compares
its fold curves and test curve with `expected/`: equal value for value, or the largest difference per fold.
Another GPU or library version may differ in the last digits; the same image on the same GPU should not.
