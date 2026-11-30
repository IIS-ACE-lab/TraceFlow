# 06 · Python imports and tests

TraceFlow imports modules three ways: `services.<svc>...` (from the
repository root), `utils...` (from `services/side_channel_core`) and
`core...` / `sca...` (from `services/side_channel_core/src`). All three
roots must be on `PYTHONPATH`. The Makefile sets this for its targets;
set it yourself when you run Python directly.

## 6.1 `ModuleNotFoundError: No module named 'services'` / `'utils'` / `'core'`

From the repository root:

```bash
export PYTHONPATH="$PWD:$PWD/services/side_channel_core:$PWD/services/side_channel_core/src"
```

Check:

```bash
python -c "import services.side_channel_core.utils.logger, utils.logger, core.model; print('ok')"
```

## 6.2 Running the unit tests

```bash
conda activate sca
PYTHONPATH="$PWD:$PWD/services/side_channel_core:$PWD/services/side_channel_core/src" \
  python -m pytest services/side_channel_core/tests/unit -q
```

One file: append its path, e.g.
`services/side_channel_core/tests/unit/test_key_enumeration.py`.

## 6.3 `make lint` prints many import errors

`make lint ENV=dev` runs pylint without the `PYTHONPATH` above and never fails the build (`; true`). Run
pylint with that `PYTHONPATH` for meaningful results:

```bash
PYTHONPATH="$PWD:$PWD/services/side_channel_core:$PWD/services/side_channel_core/src" \
  pylint --recursive=y services/side_channel_core/src services/side_channel_core/utils
```

## 6.4 A running container uses an old version of my code

In every ENV the container mounts `side_channel_core`, `mlops`, `visualization`, `graph_manager`,
`model_judge` and `projects` from the checkout, so edits apply to the next run; no rebuild is needed. A run
already going keeps the code it started with; the VS Code panel needs `make panel ENV=dev`
([04](04_running_experiments.md#413-my-change-to-servicesvisualization-has-no-effect-in-the-container)).
