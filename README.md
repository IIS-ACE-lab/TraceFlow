<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="services/visualization/vscode_monitor/brand/traceflow-lockup-dark.svg">
    <img src="services/visualization/vscode_monitor/brand/traceflow-lockup-light.svg" alt="TraceFlow" width="440">
  </picture>
</h1>

<p align="center"><b>An Extensible Framework for Reproducible Deep Learning Side-Channel Analysis</b></p>

TraceFlow runs deep-learning profiled side-channel attacks end to end, and keeps the receipts.

| Step | What TraceFlow does |
|---|---|
| Data | builds verified datasets from trace databases |
| Sweep | NN architectures × hyper-parameters × CMD runs  →  Graph|
| Train | Choose Dataset →  Training-testing with optional [k-fold cross-validation, then a final fit] |
| Attack | rank, guessing entropy and success rate on held-out traces; key recovery  → Test the Model|
| Record | every run hash-identified in registries, with its full config snapshot; every result file sealed (Ed25519) |
| Report | Keys recovered, Metrics (primary and their dependency), judge the best model, draws the figures |
| Monitor | the TraceFlow panel in VS Code: GPUs, runs, ETA, queues, live metrics; a read-only status page for phones and shared links |

### Supported datasets

In the \<project>/config/<a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/params.yaml">params.yaml</a> or in TraceFlow Monitor/PARAMS.YAML →  One key in a `data:` entry, `type:`, select the dataset; TraceFlow applies system settings corresponding to the `data:type` ([details](services/doc/TUTORIAL.md)).

| `type:` | Dataset | Size (profiling / attack × samples) | Label the attack uses | `sca. attack_byte` | Cross-validation folds |
|---|---|---|---|---|---|
| `ASCADf` | ASCAD v1 fixed key (ATMega8515, masked AES) | 50,000 / 10,000 × 700 | `Sbox[p ^ k]` | 2 (raw traces: any verified byte) | attacked |
| `ASCADr` | ASCAD v1 random key (ATMega8515, masked AES) | 200,000 / 100,000 × 1,400 | `Sbox[p ^ k]`, a different key on each profiling trace | 2 (raw traces: any verified byte) | not attacked: `perform_attack.validation.attack_times: 0`<br><small><small>(the key is variable: a fold's traces have no single key to rank)</small> |
| `CHES_CTF_2018` | CHES CTF 2018 (STM32F4, masked AES) | 45,000 / 5,000 × 2,200 | `Sbox[p ^ k]`, different profiling and attack keys | 0..15 | attacked (profiling key; the test uses the attack key) |
| `AES_RD` | AES with random delays (ATmega16) | 25,000 / 25,000 × 3,500 | `Sbox[p ^ k]` | 0..15 | attacked |
| `DPAv4` | DPA contest v4, known mask (ATmega163) | 4,500 / 500 × 4,000 | `Sbox[p0 ^ k0] ^ mask` | 0 | attacked |
| `AES_HD` | AES_HD (FPGA, unprotected, last round) | 50,000 / 25,000 × 1,250 | `InvSbox[c11 ^ k] ^ c7` | 11 | attacked |

The user can use **TraceFlow panel** in VS Code or \<project>/config/*.yaml</a> to control, configure or monitor their experiments.

**Author:** Shraddha Mishra.

## Contents

1. [From clone to first experiment with the TraceFlow panel](#1-from-clone-to-first-experiment-with-the-traceflow-panel)
2. [How a run flows](#2-how-a-run-flows)
3. [Configuration Files](#3-configuration-files)
4. [Repository layout](#4-repository-layout)
5. [Documentation map](#5-documentation-map)

Prefer the terminal operation through CMDs? Every step and `make` target: [services/doc/08_command_line.md](services/doc/08_command_line.md).

---

## 1. From clone to first experiment with the TraceFlow panel

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="services/visualization/vscode_monitor/brand/traceflow-mark-dark.svg">
    <img src="services/visualization/vscode_monitor/brand/traceflow-mark-light.svg" alt="TraceFlow panel icon" width="56" align="left">
  </picture>
  This icon in the VS Code Activity Bar, a power trace running into a forward
  chevron, is the <b>TraceFlow panel</b>. 
</p>
<br clear="left">

### 1.1 Requirements

Set up TraceFlow once (§1.1–1.4); from there your DL-SCA research is a child's play. 

| Needed for | What |
|---|---|
| Host | Linux (Ubuntu 24.04, like the training image), NVIDIA GPU with a working `nvidia-smi` |
| Host environment | Miniconda or Anaconda; the `sca` env runs the Makefile, orchestration, judge and graphs |
| Training | runs in a container: rootless `podman` (no `sudo`), NVIDIA Container Toolkit (`nvidia-ctk`) for the GPUs; or on the host in the `sca` env |
| The panel | VS Code (Remote-SSH works), with its `code` command on the PATH |
| The status page (optional) | a phone on the server's network (the same Wi-Fi, or its VPN) and a TCP port its firewall lets through ([guide 11](services/doc/11_phone_status_share.md)) |

### 1.2 Clone



```bash
git clone https://github.com/IIS-ACE-lab/TraceFlow.git
```

The clone holds the code and the two example projects. A run downloads the database it selects from its
authors and checks it against their published SHA-256 ([Supported databases](services/doc/TUTORIAL.md)); a
released model is fetched the same way. No dataset or third-party model is redistributed here.

### 1.3 Create the `sca` environment (it installs TraceFlow and the panel)

```bash
cd TraceFlow
bash services/side_channel_core/scripts/setup.sh [--sys-deps]   # --sys-deps: also the apt packages (for the machine's administrator)
conda activate sca
```

Then run *Developer: Reload Window*; the TraceFlow icon appears in the Activity Bar.

The script also installs TraceFlow itself ([`pyproject.toml`](pyproject.toml)): the `traceflow` command, a short
form of `make` that runs in this clone from any directory.

```bash
traceflow --version                                              # prints: TraceFlow 1.0.0 by Shraddha Mishra
                                                                 #         MIT License, Copyright (c) 2026 IIS-ACE-lab
traceflow experiment ENV=dev PROJECT=<project> QUEUE=<queue>     # = make experiment ... in the clone
```

`make` needs the environment active in every new terminal (`conda activate sca`); without it, make stops at once
with `TraceFlow's environment is not active`. The panel activates it by itself for every command it starts.

Into an environment of your own instead: PyTorch 2.9.1 first (its CUDA or CPU wheels), then `pip install .` in
the clone ([Installing with pip](services/doc/01_setting_up_the_sca_environment.md#installing-with-pip)).

The panel is for VS Code only. The installer skips Cursor, VSCodium and friends; in VS Code, `make panel ENV=dev` installs it later.
Host and image both run Python 3.12, so nothing works on the host that the container cannot run.
What the script runs and the files it uses, and problems: [01 Setting up the `sca` environment](services/doc/01_setting_up_the_sca_environment.md).

**Updating to a new release.** In the clone, in the `sca` environment:

```bash
git pull                     # the new release
pip install . --no-deps      # the traceflow command of the new release
make panel ENV=dev           # the panel of the new release
```

When a release changes `requirements.txt`, install its pins into the `sca` environment (`setup.sh` never
replaces an existing environment: [guide 01 §1.3](services/doc/01_setting_up_the_sca_environment.md#13-running-the-script-again-conda-environment-sca-already-exists)).
When it changes `requirements.txt` or the Dockerfile, the next `make orchestrate` builds the new image (its tag
is the hash of those two files). Runs made before keep the commit they were made from in their `device.yaml`.

### 1.4 The container runtime

Training runs in a container with **rootless podman**: no step needs `sudo`, every file a run writes is yours, and you can stop every run and build yourself. The machine needs podman and, for GPUs, the NVIDIA Container Toolkit, installed once ([deployment/docker/README.md](services/side_channel_core/deployment/docker/README.md)). Check:

```bash
podman info --format '{{.Host.Security.Rootless}}'                      # must print: true
python3 services/side_channel_core/deployment/docker/gpu_flags.py        # GPU machines: --device /dev/nvidia… flags
```

`make orchestrate` builds the image on first use (about 8 GB). Without podman, the `make` targets stop; a run can still be started on the host in the `sca` env with `ALLOW_HOST_RUN=1` ([guide 01 §1.16](services/doc/01_setting_up_the_sca_environment.md#116-training-on-the-host-without-podman)); it then records its Python environment instead of an image. Problems: [02 Container runtime and image build](services/doc/02_container_runtime_and_image_build.md).

### 1.5 Open the panel

Open the `TraceFlow` folder in VS Code (locally or over Remote-SSH) and click the icon. No icon? Run `make panel ENV=dev`, then *Developer: Reload Window*.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="services/visualization/vscode_monitor/brand/TraceFlow_Monitor_dark.svg">
    <img src="services/visualization/vscode_monitor/brand/TraceFlow_Monitor_light.svg" alt="The TraceFlow Monitor: click the TraceFlow icon in the VS Code Activity Bar and the panel opens: share button, GPU strip, Docker row, running here, Master Control, one drop-down section per project (tiles; under Running the run card while its test attacks: the orange attack bar, the train bar, the live metrics with the test so far and the key-recovery line; Queues, Run Single Experiment, Figures, Tests, Experiment Settings, Housekeeping) and SNAPSHOTS, numbered 1 to 19 with their legend at the right" width="100%">
  </picture>
</p>

The TraceFlow Monitor Panel follows your system's light or dark setting.

*running here* shows `(+N)` when an experiment has several processes (queue line, orchestrator, trainer); hover lists them.
The share button on the *TraceFlow Monitor* title line (1, top right, glowing) serves a read-only status page for any browser, desktop or phone, and gives each person you share it with a link and QR code. A phone opens them only on the server's network, or on its VPN with the port allowed; the address is found by itself ([guide 11](services/doc/11_phone_status_share.md)). The page follows the phone's light or dark setting:

<table>
<tr>
<td align="center" width="33%"><img src="services/visualization/vscode_monitor/brand/status_phone_now_light.png" alt="The status page on a phone, light theme: two projects with grey lights, their last runs done" width="240"></td>
<td align="center" width="33%"><img src="services/visualization/vscode_monitor/brand/status_phone_example_dark.png" alt="The status page on a phone, dark theme, while a run's test attacks: a project with a green light, its run at 98 %, the ETA table, the orange attack bar at attack 33 of 100, the latest train and validation metrics and the key-recovery line" width="240"></td>
<td align="center" width="33%"><img src="services/visualization/vscode_monitor/brand/status_phone_home.png" alt="A phone's home screen with the TraceFlow icon" width="240"></td>
</tr>
<tr>
<td valign="top"><b>Now · light</b><br>Each project's last run done: grey light, the runs done.</td>
<td valign="top"><b>Example · dark</b><br>While a run trains: green light, fold and epoch, progress, the panel's ETA table (run and batch ends, in master.yaml's time zone) and the latest metrics. Sample numbers.</td>
<td valign="top"><b>Home screen</b><br>After Share → Add to Home Screen, it opens full screen like an app.</td>
</tr>
</table>

A project's ENV and status appear once a run starts. Buttons that destroy or stop something (DELETE, Docker tear down, Kill session, Terminate Run) ask first: the panel is brave, not reckless.

### 1.6 Steps to Experiment

- TraceFlow is controled by <code>projects/&lt;project&gt;/config/</code> (<a href="#3-configuration-files">§3</a> maps which file drives what). 
- Set up new  project by creating <code>project:- name: "{name_for_project_root}"</code> in <a href="services/side_channel_core/config/master.yaml">master.yaml</a>, and the {name_for_project_root} appears in TraceFlow Monitor and projects/{name_for_project_root} and empty configuration files are populated in  <code>projects/&lt;project&gt;/config/</code>.

- The two example projects (§1.7) are complete, working references: copy one to start your own, and see [09 Designing experiments](services/doc/09_designing_experiments.md).

<table>
<tr><th>Step</th><th>Action</th><th>Where</th><th>Mind</th></tr>
<tr><td>1</td><td>Setup</td><td><a href="services/side_channel_core/config/master.yaml"><code>master.yaml</code></a></td><td>Register the project under <code>project:</code>; on save the panel creates its <code>config/</code> and a section for it.</td></tr>
<tr><td rowspan="3">2</td><td rowspan="3">Plan<br><small>NOTE: changes reflect in the TraceFlow panel automatically.</small></td><td>(a) The study: <a href="services/doc/09_designing_experiments.md">09 Designing experiments</a></td><td>What a question needs: models, datasets, epochs, rank grid, graph job. One run per largest epoch value: smaller legend epochs are read from the same run.</td></tr>
<tr><td>(b) Experiments: queue config <code>&lt;queue&gt;:</code> <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/experiment_queue.yaml">[CMD]</a></td><td>One key per question, listing its <code>make</code> commands. The key becomes the batch label of every run it makes and a row in QUEUES; its comment says what the queue changes in <code>params.yaml</code>.</td></tr>
<tr><td>(c) Graphs: <code>graph: jobs: - id:</code> <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/graph_config.yaml">graph_config.yaml</a></td><td>Update it after the queue runs are done: one job per figure. A paper's rank 0 is rank 1 here.</td></tr>
<tr><td>3</td><td>Experiment parameters</td><td>Configs → <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/params.yaml">params.yaml</a></td><td>Set each parameter under its key (the blueprint's <a href="services/side_channel_core/config/blueprint/params.yaml">params.yaml</a> documents every key). Every list is a sweep dimension, and lists multiply.<br><b>Define once:</b> <code>model:</code> (every <code>model_id</code>), <code>data:</code>, <code>deep_learning:</code>, <code>seed</code>, <code>device</code>, <code>num_workers</code>, <code>dataloader:</code>, <code>sca:</code>, <code>evaluation:</code>, <code>cross_validation:</code>, <code>perform_attack:</code>, <code>validation:</code>, <code>key_recovery_reporting:</code>, <code>metrics_cfg:</code>, <code>paths:</code>.<br><b>Define per experiment:</b> <code>trainer:</code>, <code>metrics_to_log:</code>. <b>PAY ATTENTION:</b> all that needs to change as per experiment.<br><b>Models:</b> <code>model:</code> → <b>Plan a Model</b> designs a layer model; a model's <b>Visualise</b> edits it (OK / Cancel / Reset), <b>Observe Trace</b> shows what each layer makes of an attack trace and <b>Download</b> saves the model's diagram (Full Version, Layer cards or Scaled Sparkline; trace lines, arrows, text_rules; PNG, PDF, SVG with graph_manager's export settings) in <code>paths.model_preview</code>, copied into the model folder of each run of it. <b>Import a Model</b> takes a model another study released (Keras HDF5) into <code>import_config.yaml</code> instead: tested, never trained (<a href="#testing-released-models-model-import">model import</a>).</td></tr>
<tr><td>4</td><td>Experiment runs<br><small>TraceFlow panel</small></td><td>QUEUES sub-panel under the &lt;project&gt; section</td><td>Choose the queue you want to run → <b>Start</b>. TraceFlow Monitor follows the experiment even if the terminal is closed (tmux); the experiment status updates itself. Every command reads <code>params.yaml</code> as it starts: do not edit it mid-queue.</td></tr>
<tr><td rowspan="4">5</td><td rowspan="4">Plotting graphs</td><td>(a) From sweep to figure: Done tile → under a run, pick a metric → <b>Export to Graph Config</b> (or <b>Delete from Graph Config</b>)</td><td>The run joins (or starts) its batch's job for that metric in <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/graph_config.yaml">graph_config.yaml</a>: <code>models</code> with a comment per run naming what differs between them (the optimizer, the epochs…), <code>legend.labels</code> the same, source, metric and processes as picked, a header comment saying what the figure is. <b>Draw</b> plots it. A deleted run leaves every job; a job removed by hand offers <b>Shift ids</b> (later jobs, their folders and facets move down one id). Drawn figures: tick them in FIGURES → <b>Export to Facet</b> composes them side by side (a facet, <code>FACE_ID</code>). Same from a terminal: <code>make graph_export</code>, <code>make graph_delete</code>, <code>make graph_renumber</code>, <code>make graph_facet</code>, <code>make graph_facet_delete</code>.</td></tr>
<tr><td>(b) Or filter models: Configs → <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/model_filter.yaml">model_filter.yaml</a> → <b>Find models</b></td><td>Finds the right models for the figure; their names are written to <code>projects/&lt;project&gt;/artifacts/filtered_models.yaml</code> and the terminal.</td></tr>
<tr><td>(c) Graph settings: Configs → <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/graph_config.yaml">graph_config.yaml</a></td><td>i. Copy the output of 5(b) under <code>graph.jobs[id].models</code>; to rename them in the legend, set <code>legend.mode: custom</code> and edit <code>legend.labels</code>.<br>ii. Edit the rest of the figure's choices.<br><b>NOTE:</b> do not edit job <code>id: 0</code>: it is reserved for <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/model_judge.yaml">model_judge.yaml</a>, which fills its <code>top_models</code> automatically.</td></tr>
<tr><td>(d) Plot the graph: FIGURES sub-panel</td><td>i. Every job of <code>graph_config.yaml</code> appears in FIGURES.<br>ii. Choose the figure you want to plot → <b>Draw</b>.</td></tr>
<tr><td>6</td><td>Deleting models</td><td>HOUSEKEEPING sub-panel</td><td>a. Filter the runs (ENV, MODEL_ID, DATASET, STATUS, BATCH, NAME, PARAM).<br>b. Tick them (or Delete all) → <b>DELETE</b>: a dry run lists them → OK when you really mean it.</td></tr>
<tr><td>7</td><td>Judging models</td><td>Configs → <a href="projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/config/model_judge.yaml">model_judge.yaml</a></td><td>a. Edit the fields in the panel or the editor → <b>Judge</b>.<br>b. The names are exported to graph job 0's <code>top_models</code> automatically; the outputs are shown in the terminal and in <code>projects/&lt;project&gt;/model_selection/selected_model.yaml</code> (written by the first Judge).</td></tr>
</table>

#### Testing released models (model import)

TraceFlow also runs other studies' released models through its own test, without training them: `params.yaml` → `model:` → **Import a Model** (or by hand, `projects/<P>/config/import_config.yaml`), then `make import ENV=dev PROJECT=<P>`. The released file is read with h5py only (a Lambda layer, i.e. Python code, is refused), its layer list becomes a TraceFlow model entry, and the released file's SHA-256 joins the run's hash. In the run, TraceFlow builds that model, copies the released weights in (the first Dense layer after a Flatten reordered: Keras flattens channels-last, TraceFlow channels-first) and the **equality gate** compares both models' class probabilities on every test trace; then the standard test writes the usual metrics, key recovery and per-attack curves. The import gives what the file does not hold: its source, the data entry, the preprocessing, the leakage model, the seed and the attack (`perform_attack`; a Budget test takes the data entry's `attack_trace_budget`). `model_import.defaults` holds them for every import; a key an import leaves empty is the default's, a key it fills is its own. Several files of one import are `files: [{file, sha256}, ...]`, each file beside its own SHA-256, one run each. **Configs → import_config.yaml → Import** runs every import not DONE (new, failed or interrupted). Limits: Keras HDF5 files are converted automatically (Conv1D, BatchNormalization, pooling, Flatten, Dense, Dropout, ZeroPadding1D; a chain of layers); a PyTorch state dict needs its TraceFlow model entry and its gate can only check that every tensor arrived; ONNX is not supported; the preprocessing must be a TraceFlow `trace_normalization`; there is no training history ([`utils/model_import.py`](services/side_channel_core/utils/model_import.py)).

Forms save on Enter or when you leave the box, and comments survive; the editor works as well. TraceFlow is experiment friendly: try things in `ENV=dev`, every run is recorded and can be deleted. A new project: register it in `master.yaml` and save; the panel creates its `config/` ([§3](#3-configuration-files)).

### 1.7 Example projects

Both use ANSSI's MLPbest on ASCAD (fixed key, desynchronisation 0; Benadjila et al., JCEN 2020) and test the way ANSSI's own script tests a model: one attack, in file order, on the first 1,000 attack traces.

| Project | What it shows | Run it |
|---|---|---|
| [`EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow`](projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/README.md) | TraceFlow trains MLPbest itself: RMSprop 1e-5, 200 epochs, batch 100, 10-fold cross-validation, then a refit on all 50,000 profiling traces | `make experiment ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow QUEUE=mlpbest_d0 FORCE=1` |
| [`EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released`](projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/README.md) | ANSSI's released MLPbest, fetched from ANSSI and imported: its weights copied into TraceFlow's model, the equality gate on every test trace, then TraceFlow's test (nothing trains) | `python3 projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/released/fetch.py`, then `make import ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released FORCE=1` |

**The shipped runs**, both made from the release's code (the commit in each run's `device.yaml`), on one image (`sidechannel:dev-70089aa88552`, RTX 5090):

| | `mlpbest_d0_TraceFlow` (trained by TraceFlow) | `mlp_best_desync0_released` (ANSSI's model) |
|---|---|---|
| status | DONE, key recovered | DONE, key recovered |
| test: `traces_to_ge_1` (first 1,000 attack traces, file order, one attack) | 611 | 378 |
| `make verify` | no tampered file, every file signed by the author's key `db7e1095…` | the same |

Both runs ship DONE, so the commands above carry `FORCE=1`: without it TraceFlow reports that every run is
done. With it, your machine makes its own run, signed with your key (`FORCE=1` also runs the image build again;
podman reuses its cached layers when the Dockerfile and `requirements.txt` are unchanged); the shipped run is kept, unchanged and
verifiable, under `artifacts/dev/set_aside/db7e1095b976a3fc/` ([guide 12](services/doc/12_tamper_evident_artifacts.md)).
The first run downloads the ASCAD database from ANSSI: a 4.4 GB archive, checked against ANSSI's SHA-256
(about 25 minutes at 3 MB/s). Each project's
README gives the expected results and how to check a run against them.

Where they live, and where their runs and figures are written:

```text
projects/
├── EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/
│   ├── README.md, check.py, expected/        # the study, and a check of your run against the shipped one
│   ├── config/                               # params.yaml, the queue mlpbest_d0, graph jobs 1-5, …
│   ├── graphs/jobs/                          # figures of several runs: 1 (test, TraceFlow vs ANSSI), 5 (Fig. 14 layout, test)
│   └── artifacts/
│       ├── run_registry.json, test_registry.json, run_map.jsonl, …
│       └── dev/generated_models/mlpbest_d0_TraceFlow/
│           ├── config/  device.yaml          # the run's frozen configuration; its code commit, image and GPU
│           ├── cross_validation/  metrics/  model/  logs/
│           └── graphs/                       # figures of this run: 2 (the ten folds), 3 (losses), 4 (the paper's Fig. 14)
└── EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/
    ├── README.md
    ├── released/                             # fetch.py downloads ANSSI's model into files/ (never tracked)
    ├── config/                               # params.yaml, import_config.yaml
    └── artifacts/dev/generated_models/mlp_best_desync0_released/   # the import run (no ANSSI weights)
```

A figure of one run is written into that run's folder; a figure of several runs, here of both projects, into the
project's `graphs/jobs/`.

### 1.8 When the panel cannot help

| Problem | Read |
|---|---|
| setup, the `sca` env, the panel install | [01 Setting up the `sca` environment](services/doc/01_setting_up_the_sca_environment.md) |
| podman, image build, GPU in the container, disk space | [02 Container runtime and image build](services/doc/02_container_runtime_and_image_build.md) |
| `Permission denied`, files someone else owns, lock files | [03 File permissions](services/doc/03_file_permissions.md) |
| failed runs, DONE runs, sweep size, data errors, OOM, logs | [04 Running experiments](services/doc/04_running_experiments.md) |
| judge and graph errors | [05 Model judge and graphs](services/doc/05_model_judge_and_graphs.md) |
| `ModuleNotFoundError`, `PYTHONPATH`, unit tests, lint, a container running old code | [06 Python imports and tests](services/doc/06_python_imports_and_tests.md) |
| SSH keys, remotes, forks and pull requests | [07 Git and GitHub](services/doc/07_git_and_github.md) |
| a dataset type: fetching its database, its `data:` entry, `sca.attack_byte`, reading its runs | [Tutorial: training every dataset type](services/doc/TUTORIAL.md) |
| no VS Code, plain SSH, a step without a button | [08 TraceFlow from the command line](services/doc/08_command_line.md) |
| designing a study: data, model, sweeps, queues, judging | [09 Designing experiments](services/doc/09_designing_experiments.md) |
| the status page: phones, shared links, a link that does not open | [11 The status page](services/doc/11_phone_status_share.md) |
| changing TraceFlow itself: a configuration key, a config file, the run hash, a dataset type, the blueprint | [10 To the developers](services/doc/10_to_the_developers.md) |
| the panel itself: every button, light and form | [`vscode_monitor/README.md`](services/visualization/vscode_monitor/README.md) |

- Every guide: [`services/doc/README.md`](services/doc/README.md). 
- Every run's full log: `projects/<P>/artifacts/<ENV>/generated_models/<model>/logs/`.

---

## 2. How a run flows

```mermaid
flowchart TD
    subgraph HOST["Host · sca conda environment"]
        MK["make orchestrate<br/>ENV · PROJECT · DATASET · MODEL_ID · FORCE"]
        CFG["Config merge<br/>master.yaml + params.yaml<br/>+ graph / test / env configs"]
        SW["Sweep expansion<br/>generic · trainer · SCA"]
    end

    subgraph CTR["Training container · rootless podman"]
        ORC["orchestrator.sh<br/>one trial per sweep point"]
        DATA["Data contract + splits<br/>verified HDF5, train / val / test"]
        CV{"cross_validation<br/>.enabled"}
        FOLDS["k folds on profiling traces<br/>assessed at the final epoch"]
        FIN["Final training<br/>all profiling traces"]
        TRV["Training with validation<br/>checkpoint policy"]
        TEST["Test attack<br/>rank curve, GE, SR"]
        KR["Key recovery summary<br/>(+ key enumeration)"]
        REG[("Registries<br/>run / test")]
    end

    subgraph AFTER["Host · after the runs"]
        JDG["make judge<br/>rank models → model_selection/"]
        GRF["make graph<br/>graph_config.yaml jobs → figures"]
    end

    MK --> CFG --> SW --> ORC --> DATA --> CV
    CV -- yes --> FOLDS --> FIN --> TEST
    CV -- no --> TRV --> TEST
    TEST --> KR --> REG
    REG --> JDG
    REG --> GRF
    JDG -- "job 0 top_models" --> GRF

    class MK,CFG,SW plan
    class ORC,DATA,FOLDS,FIN,TRV run
    class CV watch
    class TEST,KR result
    class REG record
    class JDG,GRF queue
    classDef plan fill:#dbeafe,stroke:#1d4ed8,color:#0b1b3f
    classDef config fill:#ede9fe,stroke:#6d28d9,color:#1e1035
    classDef queue fill:#fae8ff,stroke:#a21caf,color:#3b0a3f
    classDef run fill:#dcfce7,stroke:#15803d,color:#052e16
    classDef watch fill:#fef3c7,stroke:#b45309,color:#3b2102
    classDef result fill:#ccfbf1,stroke:#0f766e,color:#042f2e
    classDef record fill:#ffe4e6,stroke:#be123c,color:#3f0613
    classDef keep fill:#e2e8f0,stroke:#475569,color:#0f172a
```

Per model, under `projects/<P>/artifacts/<env>/generated_models/<model_name>/` (the folders are `paths:` in `params.yaml`; NN a fold, epNNNN an epoch):

| Stage | Output |
|---|---|
| Config | `config/<model_name>_params.yaml`: the fully resolved snapshot, sealed by `snapshot_sha256` (an edited or truncated one is refused); `device.yaml`: the GPU, the library versions and the code commit |
| Data | `data/`: the verified database `<dataset_alias>.h5` and its splits `train.h5`, `val.h5` (training with validation), `test.h5` |
| Model | `model/<model_name>_trained.pt`, `<model_name>_checkpoint_manifest.json` (which checkpoint the test loads), `resolved_model.{json,yaml}` (the layers as built), `<model_name>_diagram.{png,pdf,svg}` once the planner's **Download** drew the model; `checkpoints/` only with `evaluation.validation.checkpointing: true` |
| Cross-validation | `cross_validation/`: `manifest.yaml`, `fold_indices.npz`, `folds/fold_NN/fold_result.yaml`, `aggregate/` (`mean_rank_curve.json`, `fold_rank_curves.npz`, `fold_results.json`, `scalar_statistics.json`, `summary.yaml`, `cross_validation_diagnostics.json`) |
| Metrics | `metrics/attack_metrics/scalars/<model_name>_metrics_<process>_history.jsonl` (one row per epoch: `metrics_to_log` and what they depend on), `arrays/<process>/<metric>/epNNNN.npy` (rank curves); under CV per fold `metrics/cross_validation/fold_NN/{scalars,arrays,key_recovery}/` and their mean in `mean/scalars/` |
| Key recovery | `metrics/key_recovery/`: `validation_history.jsonl`, `validation_best.json`, `test.json` (no test file when `perform_attack.test.attack_times: 0`) |
| External tests | `test/<key>/`: `test_settings.json`, `metrics/`, `logs/` of each **Test** and **Retest** (`make test`), each a new `<hash>_et_<index>`; the training's own test is never rewritten |
| Figures | `graphs/job_NNN_<name>/`: a graph job that draws only this run |
| Logs | `logs/Training.log`, `logs/all_logs.log` |

Every result file carries an Ed25519 seal (in the file, or a trailer `np.load` ignores); a reader refuses a file whose seal does not match.

Per project: `artifacts/{run_registry,test_registry}.json`, `artifacts/run_map.jsonl`, `artifacts/model_name_map.json`, `artifacts/done_model_names.yaml`, `artifacts/<env>/heartbeat.json`, `artifacts/<env>/model_preview/` (the planner's Download), `model_selection/`, `graphs/` (jobs of several runs, facets). There is no separate results index: the judge and the graph manager read each run's own folder.

### Reporting semantics

What a reported number means. The code is in `src/sca/rank_curve.py`, `src/sca/key_recovery.py` and `utils/cross_validation.py`.

| Number | Meaning |
|---|---|
| Key rank | one-based: the true key ranks 1 when it scores highest (the paper's rank 0). A key's score is its log-likelihood: the sum over the traces of the log of the float64 softmax of the logits, i.e. the log of the paper's product of probabilities, Eq. (4): the same order, without underflow. Each term is floored at `log(metrics_cfg.rank_log_eps)` (default `1e-40`, about −92 nats; `0`: exact) |
| Ties | the true key takes a seeded, uniformly random place among the keys with its score, so GE and SR stay unbiased. `recovered` also needs the true key untied at the end (`true_key_tie_count == 1`). Open: under HW or MSB a crossing can land on a tied point ([`TODO.md`](TODO.md) §23) |
| Attacks per process | `perform_attack.validation` and `.test` each set `attack_times` (`0`: not attacked; the test is then `SKIPPED` in its registry), `shuffle` and `attack_distribution`. `full_population`: every attack uses all the process's traces; GE is the final rank of that attack, SR is 0 or 1, and more `attack_times` only average trace orderings into the curve. `disjoint`: the traces are split into `attack_times` independent attacks and GE and SR are their means; under cross-validation each fold's curve then ends at the held-out size / `attack_times`. A data entry's `attack_trace_budget` (`data[].attack_trace_budget`) is the traces of one test attack in a Budget test: each of the attacks takes the first B traces of its own seeded order, the protocol of Zaid et al. and Wouters et al. (2020), so GE and SR at B are means over the attacks. It is read when a trained run is tested (`make test ... BUDGET=1`, the panel's Budget box under Done and TESTS: [Test] beside an entry of the run's data entry's `attack_trace_budget`, staged and written with OK like a form field) and is not part of the run hash; an All test (the training's own, Retest All, Test All) attacks every test trace. The key-recovery result is one attack on every test trace. Every retest and test is appended as a record of its own, and the panel and the reports read the latest of each kind |
| Traces to recovery | `traces_to_ge_k`, `traces_to_sr_1`, `time_to_recover` are stable crossings: the earliest trace count from which the mean rank stays `<= k` (SR stays 1) to the end. `first_traces_to_ge_k` keeps the first crossing, possibly transient. `recovered` and the CV headline `traces_to_ge_1_mean_curve` use the stable rule |
| Cross-validation mean | `cross_validation/aggregate/mean_rank_curve.json`: k held-out folds, k models each trained from scratch, equal weight, sample std (`ddof=1`), the fold median with its 25th / 75th percentile curves (headline `median_curve_final_rank`, `traces_to_ge_1_median_curve`, `final_rank_q25` / `_q75` / `_std`). `cross_validation.partition_seed` gives the folds their own seed, so seed and partition sweeps separate training from data-split randomness. Then one final model on all profiling traces is tested (`cross_validation.refit: {enabled: false}` skips it: the CV results only, no test; not part of the hash). Refused before any fold trains: early stopping, `ReduceLROnPlateau`, `CyclicLR`, a `OneCycleLR` length written in its args, and every Keras schedule (the folds and the final fit take different numbers of steps per epoch); `OneCycleLR` without a length takes each loop's own |
| Judged metrics | the judge and the figures read the history rows of `selected_epoch`, the model the test loads: the best-validation checkpoint with `evaluation.validation.checkpointing: true` and `evaluation.test.load_model: best_validation`, else the final (or early-stopping) epoch |
| Schedulers | OneCycleLR and CyclicLR step per optimizer step, the rest per epoch (`trainer.optimizer.scheduler.interval`). OneCycleLR without `total_steps` / `epochs` / `steps_per_epoch` gets `trainer.epochs x len(train_loader)` from each training loop; early stopping is refused with it; PyTorch only |

---

## 3. Configuration Files

| File | Role | The panel uses it for |
|---|---|---|
| `services/side_channel_core/config/master.yaml` | registers projects (root, params, env configs, extra configs, visualization, distributed and auto-search settings); `timezone` for every timestamp; `status_share` (optional): the status page's port, and its address when not found by itself ([guide 11](services/doc/11_phone_status_share.md)) | one section per project (needs `name`, `root`, `params`); the times and ETAs shown |
| `projects/<P>/config/params.yaml` | the experiment: SCA target, data, models, trainer, cross-validation, attack, metrics, paths; lists are sweep dimensions | Run Single Experiment and queue menus, planned counts and ETA, filters, `paths.graphs` (Figures), `paths.params_out` (SNAPSHOTS) |
| `projects/<P>/config/experiment_queue.yaml` | queues of `make` lines | *Queues*: Start, Log, the queue's ENV |
| `projects/<P>/config/graph_config.yaml` | figure jobs for `make graph` | *Figures*, **Draw** |
| `projects/<P>/config/model_judge.yaml` | ranking rules for `make judge` | **Judge**, and the result it opens |
| `projects/<P>/config/model_filter.yaml` | parameter conditions for `make find_model` | **Find models** |
| `projects/<P>/config/test_config.yaml` | models to test (`test_request.model`) and the external tests' attack (`perform_attack`, per model `models:`) | **Test** (external), *Tests* |
| `projects/<P>/config/import_config.yaml` | released models to test without training (`model_import.models`: file, source, data entry, preprocessing, leakage model, seed) for `make import` | **Import a Model** |
| `projects/<P>/config/single_runs.yaml` | single `make orchestrate` lines | *Run Single Experiment*: Start |
| `projects/<P>/config/{dev,staging,prod}.yaml` | per-ENV overrides of `params.yaml`, key by key (only keys `params.yaml` has) | every button that runs in an ENV |
| `services/side_channel_core/config/blueprint/` | a new project's config: generic templates of the eleven files, every key TraceFlow reads with an empty value and comments with examples; `master_project.yaml`, a `master.yaml` project entry ([README](services/side_channel_core/config/blueprint/README.md)) | copied into a project that lacks a file, on every save of `master.yaml`; Master Control → **Add a Project** writes `master_project.yaml` |

Every config file refuses a key no code reads: the run fails with `ConfigError`, naming the file, the key and the closest known key (`utils/config_schema.py`).
The panel also reads, and never edits, what runs write: `artifacts/<ENV>/heartbeat.json`, `artifacts/run_registry.json`, `graphs/jobs/`. An empty part of the panel points at the file behind it; a file that does not parse is named in the panel's errors.

**Adding a project:** register it under `project:` in `master.yaml` with at least `name`, `root: "<Name>/"`, `params: "config/params.yaml"`, its `extra_configs` and `visualization.graph_manager`. Master Control → **Add a Project** writes the whole entry. Save, and the panel scaffolds `projects/<Name>/config/` from the blueprint (`make scaffold ENV=dev` does the same); fill the values in *Experiment Settings*. Every key is annotated in the blueprint's files. Unregistered projects do not run.


## 4. Repository layout

```text
TraceFlow/
├── README.md                # this file
├── Makefile                 # every entry point: orchestrate, experiment, import, judge, graph, test, stack control
├── pyproject.toml           # TraceFlow as a pip package: the traceflow command (pip install .)
├── traceflow/              # the traceflow command: make in the clone, from any directory
├── LICENSE                  # MIT
├── .gitignore, .dockerignore
├── projects/                # one directory per study, registered in services/side_channel_core/config/master.yaml
│   ├── EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/   # MLPbest trained by TraceFlow
│   └── EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/    # ANSSI's released MLPbest, imported and tested
├── services/
│   ├── side_channel_core/   # training/testing runtime, configs, the container (deployment/docker), tests
│   ├── mlops/               # AutoSearch / OptunaLite search and the SCC bridge
│   ├── model_judge/         # ranks trained models, selects the best
│   ├── model_filter/        # finds trained models by their parameters (make find_model)
│   ├── graph_manager/       # job-driven figures from recorded metrics
│   ├── visualization/       # the TraceFlow panel, the status page (server/, mobile/), ClearML and dashboards
│   ├── experiment_queue/    # make experiment: a queue's commands in order
│   └── doc/                 # guides 01–12, the dataset tutorial, the command-line reference
├── logs/                    # host logs, created on first use (build_image.log, status.txt of the status page)
├── TODO.md                  # half-built features, where to pick up
└── Traceflow_tree.md        # every file and directory, one line each
```

---

## 5. Documentation map

| Topic | Where |
|---|---|
| All services and how they connect | [`services/README.md`](services/README.md) |
| Installing TraceFlow with pip; the `traceflow` command | [`traceflow/README.md`](traceflow/README.md), [`services/doc/01_setting_up_the_sca_environment.md`](services/doc/01_setting_up_the_sca_environment.md#installing-with-pip) |
| The example projects | [`projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/README.md`](projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow/README.md), [`projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/README.md`](projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/README.md) |
| Training runtime, configs, deployment | [`services/side_channel_core/README.md`](services/side_channel_core/README.md) |
| Hyper-parameter search | [`services/mlops/README.md`](services/mlops/README.md) |
| Model selection | [`services/model_judge/README.md`](services/model_judge/README.md) |
| Models by parameters | [`services/model_filter/README.md`](services/model_filter/README.md) |
| Figures | [`services/graph_manager/README.md`](services/graph_manager/README.md) |
| Dashboards and ClearML | [`services/visualization/README.md`](services/visualization/README.md) |
| The TraceFlow panel | [`services/visualization/vscode_monitor/README.md`](services/visualization/vscode_monitor/README.md) |
| The status page: phones and shared links | [`services/doc/11_phone_status_share.md`](services/doc/11_phone_status_share.md) |
| A new project's config files | [`services/side_channel_core/config/blueprint/README.md`](services/side_channel_core/config/blueprint/README.md) |
| Every configuration key, annotated | [`services/side_channel_core/config/blueprint/params.yaml`](services/side_channel_core/config/blueprint/params.yaml) |
| The datasets: types, downloads and their checks | [`services/side_channel_core/data/README.md`](services/side_channel_core/data/README.md) |
| Training each dataset type, reading its runs | [`services/doc/TUTORIAL.md`](services/doc/TUTORIAL.md) |
| Importing a released model and testing it (`make import`) | [`projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/README.md`](projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/README.md), [`services/side_channel_core/config/blueprint/import_config.yaml`](services/side_channel_core/config/blueprint/import_config.yaml) |
| Experiment queues (`make experiment`) | [`services/doc/09_designing_experiments.md`](services/doc/09_designing_experiments.md#8-queues-one-per-question), [`services/experiment_queue/experiment_queue.py`](services/experiment_queue/experiment_queue.py) |
| All guides, by number (01–12) | [`services/doc/README.md`](services/doc/README.md) |
| Troubleshooting: setup, containers, permissions, runs, judge and graphs, imports, git | guides 01–07 in [`services/doc/README.md`](services/doc/README.md) |
| Seals: how a run's files show a change, `make verify` | [`services/doc/12_tamper_evident_artifacts.md`](services/doc/12_tamper_evident_artifacts.md) |
| Every `make` target and variable; the panel's buttons as commands | [`services/doc/08_command_line.md`](services/doc/08_command_line.md) |
| Designing experiments | [`services/doc/09_designing_experiments.md`](services/doc/09_designing_experiments.md) |
| Changing TraceFlow safely | [`services/doc/10_to_the_developers.md`](services/doc/10_to_the_developers.md) |
| Every file and directory | [`Traceflow_tree.md`](Traceflow_tree.md) |
| Half-built features, where to pick up | [`TODO.md`](TODO.md) |
| The checks before a merge (hidden Unicode, unit tests, panel tests), on this machine | [`services/side_channel_core/scripts/run_cicd.sh`](services/side_channel_core/scripts/run_cicd.sh) |
| The licence | [`LICENSE`](LICENSE) (MIT) |

Every service folder under `services/` has a `README.md` (purpose, contents, users and open TODOs), except
`experiment_queue/`, which its module [`experiment_queue.py`](services/experiment_queue/experiment_queue.py) describes.

## For the Developers

```bash
PYTHONPATH="$PWD:$PWD/services/side_channel_core:$PWD/services/side_channel_core/src" \
  python -m pytest services/side_channel_core/tests/unit
```

How to change the system safely (a new configuration key also goes into `utils/config_schema.py`, the run hash, errors, dataset types, the blueprint, dependencies, the panel, the checks before a merge): [services/doc/10_to_the_developers.md](services/doc/10_to_the_developers.md).

Under active development. To contribute, open a pull request ([07 Git and GitHub](services/doc/07_git_and_github.md#73-contributing-a-change-fork-and-pull-request)).

## License

TraceFlow is released under the MIT License, Copyright (c) 2026 IIS-ACE-lab ([`LICENSE`](LICENSE)). Author:
Shraddha Mishra. The datasets and released models TraceFlow downloads belong to their authors and stay under
their terms; none of them is redistributed here.
