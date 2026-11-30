# traceflow/

TraceFlow as a pip package ([`pyproject.toml`](../pyproject.toml), name `TraceFlow`, version 1.0.0, MIT): the
`traceflow` command. The framework itself is [`services/`](../services/README.md) and runs from the clone;
nothing here imports it, and training runs in the container as before.

```text
traceflow/
├── __init__.py   # the version, read from the installed package
├── __main__.py   # python -m traceflow
├── cli.py        # the traceflow command: make in the clone, from any directory
└── README.md     # this file
```

## Install

`services/side_channel_core/scripts/setup.sh` installs it into the `sca` environment and records the clone there
(`TRACEFLOW_ROOT`). Into an environment of your own: PyTorch first, then the clone:

```bash
pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 torchaudio==2.9.1+cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128          # or the CPU wheels: torch==2.9.1 ... --index-url .../whl/cpu
pip install .                                                       # in the clone: TraceFlow and the pins of requirements.txt
```

The package's dependencies are the pins of
[`requirements.txt`](../services/side_channel_core/infra/environment/requirements.txt), the file the container and
the `sca` environment install; PyTorch is not among them, because its CUDA or CPU build comes from its own index.

## Use

```bash
traceflow --version        # prints: TraceFlow 1.0.0 by Shraddha Mishra
                           #         MIT License, Copyright (c) 2026 IIS-ACE-lab
traceflow where            # the clone it runs in
traceflow experiment ENV=dev PROJECT=<project> QUEUE=<queue>    # = make experiment ... in the clone
```

`traceflow <target> [NAME=value ...]` is `make <target> [NAME=value ...]` run in the clone, so every target and
variable of [08 · TraceFlow from the command line](../services/doc/08_command_line.md) works with it. `TraceFlow`
and `python -m traceflow` are the same command. The clone is `$TRACEFLOW_ROOT`, else the clone that holds the
current directory.

## Users

`setup_sca_env.sh` (step 5b) installs it;
`services/side_channel_core/tests/unit/test_traceflow_command.py` tests it.

The pip name is `TraceFlow`. PyPI compares names without case, and `traceflow` there is an unrelated project, so a
release on PyPI would need another name; installing from the clone is not affected.
