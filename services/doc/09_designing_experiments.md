# 09 · Designing experiments

How to turn a question into TraceFlow runs: what to write in a project's configuration, how many runs it
makes, how they are judged, and what makes the result reproducible. The example project
`projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow` is used throughout; every key is documented
in [`config/blueprint/params.yaml`](../side_channel_core/config/blueprint/params.yaml).

## Contents
1. [Start from the question](#1-start-from-the-question)
2. [A project for the study](#2-a-project-for-the-study)
3. [The data](#3-the-data)
4. [The model](#4-the-model)
5. [Training](#5-training)
6. [What varies: sweeps and the run count](#6-what-varies-sweeps-and-the-run-count)
7. [How a run is evaluated](#7-how-a-run-is-evaluated)
8. [Queues: one per question](#8-queues-one-per-question)
9. [Time and a trial run](#9-time-and-a-trial-run)
10. [After the runs](#10-after-the-runs)
11. [Checklist](#11-checklist)

## 1. Start from the question
Write down, before any configuration:
- **what varies**: the factor under study (an architecture, a learning rate, the leakage model, the dataset's desynchronisation);
- **what stays fixed**: everything else, at one value each;
- **what is measured**: the metric that answers the question (for example `traces_to_ge_1`, the number of attack traces after which the guessing entropy stays at 1), and on which traces;
- **how many repetitions**: folds of cross-validation, seeds, or attacks.

One question becomes one queue of runs (§8); a second question is a second queue, not a larger first one.

## 2. A project for the study
A project is a folder under `projects/` with its `config/`, declared in `services/side_channel_core/config/master.yaml`. Copy the example's entry (or use the panel's **Add a Project**), give it a `name` and a `root`, then:

```bash
make scaffold        # copies the blueprint's config files the new project lacks
```

Start the configuration from the example's `config/params.yaml`: it is a complete, working study (one model, one dataset, ten folds and a refit). Change it one block at a time, in the order of the sections below.

## 3. The data
One `data:` entry per dataset (the example's is `ascad`, type `ASCADf`). It fixes which traces each step sees:

| Key | Example | Meaning |
|---|---|---|
| `database` | `.../ASCAD_databases/ASCAD.h5` | the HDF5 file, relative to the repository (fetched from its authors: [TUTORIAL.md](TUTORIAL.md)) |
| `profiling_range` | `[0, 50000]` | the training traces; cross-validation folds are cut from them |
| `attack_range` | `[0, 10000]` | the attack traces, never trained on |
| `test_range` | `[0, 1000]` | the traces of the final test, inside `attack_range` |
| `validation_range` | `[9000, 10000]` | without cross-validation, the traces ranked after every epoch, inside `attack_range` and disjoint from `test_range`; with cross-validation each fold's held-out profiling traces are the validation, and this range is not read |
| `target_range` | `[0, 700]` | the samples of each trace given to the model |
| `profiling_desync`, `attack_desync` | `0` | a random shift of each trace, in samples |
| `trace_normalization.mode` | `none` | scaling of the traces before training |
| `attack_trace_budget` | `1000` | the trace count of a Budget test (`make test BUDGET=1`) |

Rules that keep a result honest: the test traces are never in `profiling_range`; `validation_range` and `test_range` do not overlap, so model selection never sees the test traces; ranges stay inside the file's trace count (the loader refuses one that does not). The per-dataset keys hold one value each: a list there is not a sweep (guide [04](04_running_experiments.md) §4.6).

The attacked byte and the label come from `sca`: `sca.attack_byte` (empty: the data entry's byte; e.g. `[2]`), and `sca.leakage_model` (`ID`: 256 classes, `HW`: 9).

## 4. The model
One `model:` entry per architecture, named by its `model_id` (the example's `ASCAD_MLPbest`):
- a **layer list** (`architecture_args.layers`): neutral layer names (`Linear`, `Conv1d`, `BatchNorm1d`, `Pooling`, `Flatten`, `Dropout`, …) with their arguments; `deep_learning.framework` decides whose definition they mean (`Linear` is `torch.nn.Linear` or `keras.layers.Dense`);
- a **graph model** (`nodes` and `outputs` instead of `layers`), where `strict_graph_args: true` refuses an unknown node argument;
- or a **named architecture** (`ResNet50_1D`, `InceptionV3_1D`), built without a layer list (guide [04](04_running_experiments.md) §4.10).

The first layer's input size is the length of `target_range`; the last layer's output size matches the leakage model (256 for `ID`, 9 for `HW`; `out_features: "auto"` follows it). The panel's **Plan a Model** draws a layer list and checks it before it is written. The weight initialisation and optimizer arguments of each library sit under `deep_learning.pytorch` and `deep_learning.keras`; the chosen framework's are read.

## 5. Training
Under `trainer`: `epochs`, `batch_size`, `optimizer` (a list of optimizers, each with its `learning_rate` list, `scheduler` and `weight_decay`), `loss`, `precision` and `early_stopping`. `seed` (the example's 42) seeds the data order, the initialisation and the folds: with cross-validation the refit trains with `seed` and the folds with the next `n_folds` seeds. `device: cuda` stops a run when no GPU answers (GPU FAILED), never falling back to the CPU unasked.

## 6. What varies: sweeps and the run count
Every YAML list in `params.yaml` outside the fixed blocks is a sweep dimension. The planner makes one run per combination, and the run count is the product of the list lengths. The example has one value in every list, so it makes **one run**; with 10 folds and a refit that run trains 11 times.

To study the learning rate, give that one list two values and leave everything else alone:

```yaml
trainer:
  optimizer:
  - type: RMSprop
    learning_rate:
    - 1.0e-05
    - 1.0e-04        # 2 runs
```

Each combination is a run with its own hash, made from the settings that shape it. The hash decides what is new: a run whose hash the registry marks DONE is skipped, and a changed value is a new hash, so it runs without `FORCE`. Lists of several keys multiply. Three learning rates with two batch sizes and two optimizers make 12 runs, each trained 11 times with ten folds. Count before you start (the panel shows each queue's planned runs), and keep the lists short.

## 7. How a run is evaluated
| Block | What it decides |
|---|---|
| `cross_validation` | `n_folds` folds of the profiling traces (`strategy: k_fold`, `shuffle`), each trained and validated; `report_aggregate` gives the mean and spread over the folds; `refit.enabled` trains a last model on all profiling traces, the one that is tested |
| `perform_attack.validation`, `perform_attack.test` | `attack_times` attacks per evaluation, their order (`shuffle`) and how the traces are shared between them (`attack_distribution`: `full_population` reuses all traces, `disjoint` splits them) |
| `perform_attack.attack_step`, `validation.rank_step` | a rank every this many traces |
| `validation.rank_eval_interval` | validation ranking every this many epochs |
| `perform_attack.ge_thresholds` | the guessing entropy the `traces_to_ge_<t>` metrics wait for |
| `evaluation.test.load_model` | the model tested: `final_epoch`, or `best_validation` (needs `checkpointing: true`) |
| `metrics_to_log` | the metrics a run records, with what they depend on; a metric not listed is not recorded |
| `key_recovery_reporting` | the rank at which the key counts as recovered, and the reports written |

The example tests the way ANSSI's own script tests a model: one attack, in file order, on the first 1,000 attack traces.

## 8. Queues: one per question
A queue is a key of `config/experiment_queue.yaml`: a list of `make orchestrate` lines, run in order. The example's:

```yaml
mlpbest_d0:
  - make orchestrate ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow DATASET=ascad MODEL_ID=ASCAD_MLPbest
```

```bash
make experiment ENV=dev PROJECT=<PROJECT> QUEUE=<queue>          # run, or resume
make experiment ENV=dev PROJECT=<PROJECT> QUEUE=<queue> FORCE=1  # train every run again
```

- `DATASET` and `MODEL_ID` pick one data entry and one model per line. To compare models or datasets, write one line each.
- Every run of a queue is labelled with the queue's name (`batches` in `run_registry.json`), so its runs are found together later (`make find_model`).
- The configuration is frozen when the queue starts (`config/.frozen/`), so an edit made while it runs reaches the next queue, not this one. Set the lists the queue needs before starting it.
- A single run without a queue goes in `config/single_runs.yaml` (the panel's **Run Single Experiment**).

## 9. Time and a trial run
Before a long queue, check the configuration with short runs through the ENV file:

```yaml
# config/dev.yaml
trainer:
  epochs: [2]
```

Those short runs have their own hashes (the override is part of their configuration) and never stand in for the full ones; empty the override before the real queue. Each run's `device.yaml` records a timing probe of the GPU (seconds per step of one fixed small network): it compares devices, not models. To know how long a queue takes, time a short run of your own model (its `fit_time_per_epoch`, or the panel's ETA) and multiply by the epochs and the trainings per run (`n_folds` plus the refit). Run one GPU queue at a time.

## 10. After the runs
| Step | Command | Configured in |
|---|---|---|
| choose the best runs | `make judge ENV=dev PROJECT=<PROJECT>` | `config/model_judge.yaml` (ranking, filters, outputs) |
| find runs by setting, batch or device | `make find_model ENV=dev PROJECT=<PROJECT>` | `config/model_filter.yaml` |
| draw a figure | `make graph ENV=dev PROJECT=<PROJECT> GRAPH_ID=<id>` | `config/graph_config.yaml` (one job per figure; job 0 draws the judge's choice) |
| test again, other traces or settings | `make test ENV=dev PROJECT=<PROJECT> MODEL=<run> [EXTERNAL=1] [BUDGET=1]` | `config/test_config.yaml` |
| check nothing changed | `make verify ENV=dev PROJECT=<PROJECT>` | the seals of every file a run wrote |
| train a run again from its record | `make reproduce ENV=dev PROJECT=<PROJECT> MODEL=<run>` | the run's own `params_out` snapshot |

Guides [05](05_model_judge_and_graphs.md) and [08](08_command_line.md) give the details. A run's folder holds its frozen configuration, its device and code record, its metrics and its seals: ship that folder, and someone else can verify and train it again.

## 11. Checklist
- [ ] One question per queue; what varies is one list, the rest single-valued.
- [ ] Test traces outside the profiling range; validation and test ranges disjoint.
- [ ] The last layer's size matches the leakage model.
- [ ] `metrics_to_log` holds the metric that answers the question.
- [ ] The planned run count and the time estimate are known.
- [ ] A short trial run passed; the ENV override is empty again.
- [ ] After the queue: judge, figures, `make verify`.
