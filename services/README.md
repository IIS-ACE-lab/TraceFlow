# services

The TraceFlow services. Each one is a Python package with its own
`README.md` (purpose, contents, dependencies, TODOs). Every service is
started from the repository-root `Makefile` in the `sca` environment: typed
in a terminal (`make <target>`, or `traceflow <target>` from any directory,
[`../traceflow/`](../traceflow/README.md)) or started from the TraceFlow panel
in VS Code. None has its own entry point for day-to-day use.

## Services

| Service | What it does | Runs where | Started by |
|---|---|---|---|
| [`side_channel_core/`](side_channel_core/README.md) | The runtime. It resolves configs, sweeps parameters, builds verified datasets, then trains, validates, cross-validates and tests models. It also attacks the test traces, reports key recovery, writes each run's folder and keeps the registries. It holds the configs, the container deployment and the unit tests | container (training, testing); host (setup, `make test` check) | `make orchestrate`, `make rerun`, `make test` |
| [`mlops/`](mlops/README.md) | Hyper-parameter search on top of the core: AutoSearch / OptunaLite (wired but not usable yet, kept disabled: repo-root `TODO.md` §0) and AutoMLOps (undeveloped) | container | `make orchestrate` when `auto_search` is enabled in `master.yaml` |
| `experiment_queue/` | Runs the `make` commands lined up under one key of `projects/<P>/config/experiment_queue.yaml`, one after another. It resumes after a stop (DONE experiments are skipped) and stops at the first command that fails | host; each queued command starts its own container | `make experiment QUEUE=<key>` |
| [`model_judge/`](model_judge/README.md) | Ranks every trained model of a project from the run folders and the two registries, selects the best one, writes `model_selection/` and fills graph job 0 | host | `make judge`, `make rerun-judged` |
| [`model_filter/`](model_filter/README.md) | Lists the trained models that have given parameters, from `run_map.jsonl`, into `artifacts/filtered_models.yaml`, for plotting or re-testing them together | host | `make find_model` |
| [`graph_manager/`](graph_manager/README.md) | Turns the jobs in `graph_config.yaml` into figures (SVG by default; PDF, PNG, EPS) from the recorded metrics: a figure of one run into the run's `graphs/`, a figure of several runs into `projects/<P>/graphs/jobs/`; facets place finished figures side by side | host | `make graph` |
| [`visualization/`](visualization/README.md) | The TraceFlow panel for VS Code (`vscode_monitor/`: GPUs, runs, queues, live metrics, every config as a form, figures); the read-only status page for phones and shared links (`server/status.py`, `mobile/`); ClearML experiment tracking for train and test (`clearml/`, off unless `master.yaml` enables it). `web/`, `cli/`, `ingest/`, `reports/`, `schemas/` and the server's routes are empty placeholders (future work, repo-root `TODO.md`) | host (panel, status page); container (ClearML) | `make panel` installs the panel; `make status_share` (the panel's share button); ClearML: imported by the core's `train.py` / `test.py` |
| [`doc/`](doc/README.md) | The guides 01–12 (setup, container, permissions, running, judge and graphs, imports and tests, git, command line, designing experiments, developers, status page, artifact seals) and `TUTORIAL.md` (every dataset type); the repository tree is [`../Traceflow_tree.md`](../Traceflow_tree.md) | — | — |

`make delete_database` removes runs and their registry entries (a dry run
unless `CONFIRM=1`); it is a utility of the core, not a service.

## How they fit together

```mermaid
%%{init: {"theme": "base", "flowchart": {"curve": "basis", "nodeSpacing": 28, "rankSpacing": 46, "padding": 14, "wrappingWidth": 760}, "themeVariables": {"fontFamily": "Inter, Segoe UI, Helvetica, Arial, sans-serif", "fontSize": "15px", "background": "#FFFFFF", "primaryTextColor": "#1F2937", "textColor": "#1F2937", "lineColor": "#94A3B8", "edgeLabelBackground": "#FFFFFF", "clusterBkg": "#FFFFFF", "titleColor": "#334155"}}}%%
flowchart TB
    %% ---- palette: one colour per role --------------------------------------------------
    classDef entry fill:#1E293B,stroke:#1E293B,color:#F8FAFC,font-weight:bold
    classDef front fill:#F1F5F9,stroke:#64748B,stroke-width:1.2px,color:#1E293B
    classDef cfg   fill:#FEF3C7,stroke:#D97706,stroke-width:1.2px,color:#78350F
    classDef core  fill:#DBEAFE,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef aux   fill:#EFF6FF,stroke:#93C5FD,stroke-width:1.2px,color:#1E3A8A
    classDef store fill:#F8FAFC,stroke:#475569,stroke-width:1.5px,color:#0F172A
    classDef tool  fill:#ECFDF5,stroke:#059669,stroke-width:1.2px,color:#064E3B
    classDef out   fill:#059669,stroke:#047857,color:#FFFFFF,font-weight:bold
    classDef view  fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.2px,color:#4C1D95
    classDef tree  fill:#F8FAFC,stroke:#475569,stroke-width:1.5px,color:#0F172A,text-align:left,font-family:monospace,font-size:13px

    %% ---- 1 · the project's settings and the panel that maintains them ---------------------
    %% (this group links outside only as a whole, so its row stays left to right)
    subgraph FRONT["① a project: its settings, and the panel that maintains them"]
        direction LR
        CFG[/"<b>projects/&lt;P&gt;/config/</b><br/>the project's settings<br/>params.yaml and its ENV files · queues · runs<br/>tests · imports · judge · filter · graphs<br/>(registered in config/master.yaml)"/]:::cfg
        PANEL("<b>TraceFlow panel</b> · VS Code<br/>buttons run make targets,<br/>runs shown live from their folders"):::view
        STAT("<b>status page</b><br/>read-only, phone<br/>or shared link"):::view
        CFG <-- "shown and<br/>edited as forms" --> PANEL
        PANEL -. "share" .-> STAT
    end
    TERM("<b>terminal</b><br/>make &lt;target&gt; · traceflow &lt;target&gt;"):::front
    MK(["<b>Makefile</b> · the one entry point<br/>sca environment · make verify checks every seal"]):::entry
    EQ("<b>experiment_queue</b> · make experiment<br/>runs a queue's make commands in order,<br/>resumes after a stop"):::front

    %% ---- 2 · training and testing in the container --------------------------------------
    subgraph CTR["② rootless podman container, GPU · make orchestrate · rerun · test · import"]
        direction TB
        MLO("<b>mlops</b> · AutoSearch<br/>disabled, TODO.md §0"):::aux
        SCC("<b>side_channel_core</b><br/>configs and sweeps · verified datasets<br/>train · cross-validate · test · attack · key recovery<br/>import released models · every file sealed"):::core
        CML("<b>ClearML tracking</b><br/>off unless enabled"):::aux
    end

    %% ---- 3 · the record -----------------------------------------------------------------
    REG["<b>projects/&lt;P&gt;/</b><br/>├──#160;README.md#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>the study</i><br/>├──#160;config/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>params.yaml · dev, staging, prod.yaml</i><br/>│#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;experiment_queue · single_runs · test_config<br/>│#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;import_config · model_judge · model_filter<br/>│#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;graph_config.yaml<br/>├──#160;graphs/jobs/job_&lt;id&gt;_&lt;name&gt;/#160;#160;<i>figures of several runs (facets/ beside)</i><br/>├──#160;model_selection/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>written by make judge</i><br/>└──#160;artifacts/<br/>#160;#160;#160;#160;├──#160;run_registry.json · test_registry.json · run_map.jsonl<br/>#160;#160;#160;#160;├──#160;model_name_map.json · done_model_names.yaml · filtered_models.yaml<br/>#160;#160;#160;#160;└──#160;&lt;env&gt;/<br/>#160;#160;#160;#160;#160;#160;#160;#160;├──#160;heartbeat.json · attack_progress.json#160;#160;#160;<i>the live run</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;├──#160;tmux_logs/ · model_preview/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>kept by the panel</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;├──#160;set_aside/&lt;key&gt;/generated_models/#160;#160;#160;#160;#160;#160;#160;<i>runs signed by another key</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;└──#160;generated_models/&lt;model&gt;/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>one folder per run</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;device.yaml#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>commit · image · GPU · signing key</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;config/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>frozen params · rows of every split</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;data/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>the run's datasets (.h5)</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;model/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>weights · checkpoint manifest · resolved model</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;metrics/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>attack_metrics · cross_validation/fold_NN</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;│#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;key_recovery<br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;cross_validation/#160;#160;#160;#160;<i>manifest.yaml · folds/fold_NN · aggregate</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;test/&lt;hash&gt;_et_&lt;n&gt;/#160;#160;<i>each retest (make test)</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;├──#160;graphs/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>figures of this run</i><br/>#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;└──#160;logs/#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;#160;<i>Training · Testing · all_logs.log</i>"]:::tree

    %% ---- 4 · analysis on the host --------------------------------------------------------
    subgraph HOST["③ host, sca environment · make judge · find_model · graph"]
        direction TB
        JDG("<b>model_judge</b><br/>ranks the trained models → model_selection/"):::tool
        FLT("<b>model_filter</b><br/>runs with given parameters → filtered_models.yaml"):::tool
        GRF("<b>graph_manager</b><br/>graph_config.yaml jobs → figures"):::tool
    end
    FIG(["<b>figures</b> · SVG, PDF, PNG, EPS<br/>graphs/jobs/ and each run's graphs/"]):::out

    %% ---- flows ----------------------------------------------------------------------------
    FRONT -- "make targets from the panel;<br/>every target reads the settings" --> MK
    TERM -- "make &lt;target&gt;" --> MK
    FRONT ~~~ TERM
    MK -- "make experiment" --> EQ
    EQ -. "each command" .-> MK
    MK --> CTR
    MLO -- "trials" --> SCC
    SCC -- "logs" --> CML
    CTR == "run folders, registries" ==> REG
    REG --> HOST
    JDG -- "job 0 · top models" --> GRF
    FLT -- "models" --> GRF
    HOST ==> FIG

    %% ---- frames -----------------------------------------------------------------------------
    style FRONT fill:#FFFFFF,stroke:#CBD5E1,stroke-width:1px,stroke-dasharray:4 4,color:#475569
    style CTR fill:#F8FBFF,stroke:#93C5FD,stroke-width:1.5px,stroke-dasharray:6 4,color:#1D4ED8
    style HOST fill:#F7FDFA,stroke:#6EE7B7,stroke-width:1.5px,stroke-dasharray:6 4,color:#047857
    linkStyle default stroke:#94A3B8,stroke-width:1.5px
```
The services talk to each other only through files under `projects/<P>/`:

- `artifacts/run_registry.json`, `test_registry.json`, `run_map.jsonl`, `model_name_map.json`, `done_model_names.yaml`: the registries and the run map, kept by the core;
- `artifacts/<env>/generated_models/<model>/`: the run folder, the only record of a run. It holds `config/` (the run's verified snapshot), `data/` (the generated dataset and its splits), `model/` (weights, checkpoint manifest, resolved architecture), `metrics/` (per-epoch histories, rank curves, key-recovery reports), `cross_validation/` (folds and aggregate, when enabled) and `logs/`;
- `artifacts/filtered_models.yaml`, written by `model_filter`;
- `model_selection/`, written by `model_judge`;
- `graphs/jobs/job_<id>_<name>/`, written by `graph_manager`.

`model_judge`, `model_filter` and `graph_manager` read the run folders and the
registries directly; there is no separate results index.

The direct imports between services (tests aside) are:

| From | Imports |
|---|---|
| `side_channel_core` (`src/sca/train.py`, `test.py`, `src/core/orchestrator.py`, `utils/epoch_utils.py`, `utils/config_loader.py`, `utils/delete_database.py`) | `mlops.utils.zombie_reaper`; `visualization.clearml.clearml_tracker`, `visualization.utils.ensure`; `mlops.schemas.auto_mlops` (only when `auto_mlops` is enabled); `graph_manager.graph_export` (`make delete_database` prunes the deleted runs' figure entries) |
| `mlops` | `side_channel_core`: `src/sca/train.py`, `test.py`, `dataset_types`, `core/model_contract_resolver`, and `utils` (`config_loader`, `sweep_engine`, `sca_sweep`, `run_map`, `test_registry`, `path_utils`, `logger`, `timestamps`, `seal`, the key-recovery helper) |
| `experiment_queue` | `side_channel_core.utils`: `config_freeze`, `seal`; it runs the queued `make` commands as child processes |
| `model_judge` | `side_channel_core.utils`: `graph_config_sync`, `latest_test`, `monitor_metric`, `path_utils`, `logger`, `seal`, `timestamps` |
| `model_filter` | `side_channel_core.utils`: `run_map`, `data_reproducibility`, `device_record`, `type_coerce`, `config_errors`, `logger`, `seal`, `timestamps`; `visualization.vscode_monitor` (the form's field list) |
| `graph_manager` | `side_channel_core.utils`: `config_loader`, `path_utils`, `sweep_engine` (`load_registry`), `model_naming` (`_load_mapping`), `latest_test`, `sweep_test_runner`, `device_record`, `atomic_io`, `config_errors`, `logger`, `seal`, `timestamps`; `model_filter`; `visualization.utils` (the figure theme), `visualization.vscode_monitor` |
| `visualization` | the panel's Python side: `graph_manager`, `model_judge`, `model_filter`, `experiment_queue`, `mlops` (the AutoSearch form), `side_channel_core` (`src/sca`, `utils`: `config_loader`, `secrets`, `seal`, `logger`, `timestamps`) |

## Shared conventions

- **Configuration:** `side_channel_core/config/master.yaml` registers projects and sets the timezone. Each project's settings live in `projects/<P>/config/`. The key reference is [`side_channel_core/config/blueprint/params.yaml`](side_channel_core/config/blueprint/params.yaml).
- **Imports:** code is imported three ways, so `PYTHONPATH` needs three roots: the repository root (`services.…`), `services/side_channel_core` (`utils.…`) and `services/side_channel_core/src` (`core.…`, `sca.…`). The Makefile sets it, and `make run-stack` in the container. See [`doc/06`](doc/06_python_imports_and_tests.md).
- **Timestamps:** every written timestamp and log line comes from [`side_channel_core/utils/timestamps.py`](side_channel_core/utils/timestamps.py), in the zone set by `master.yaml` `timezone`.
- **Registries:** entries are keyed by model hash; a re-run replaces its entry, while a re-test (`make test`) is appended as a new `external_tests` entry and the training's own test is kept.
- **Container:** in every ENV, `side_channel_core`, `mlops`, `visualization`, `graph_manager`, `model_judge`, `projects` and `secrets/` (when it exists) are bind-mounted into the container, so a code change is used by the next run without a rebuild.

## Tests

```bash
PYTHONPATH="$PWD:$PWD/services/side_channel_core:$PWD/services/side_channel_core/src" \
  python -m pytest services/side_channel_core/tests/unit     # from the repository root
```

## TODOs

Half-developed parts of these services are listed, with where to pick up,
in the repository-root [`TODO.md`](../TODO.md). The main ones are
AutoSearch (§0) and AutoMLOps (§1), the visualization server, dashboards and CLI (§4),
multi-host deployment (§5) and dead modules (§13). The checks before a merge run locally
(`side_channel_core/scripts/run_cicd.sh`, §3).
