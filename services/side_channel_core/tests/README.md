# services/side_channel_core/tests
Tests for the SCC service and the services that depend on it (graph manager, model judge).

## Contents
```text
tests/
├── __init__.py       # package marker (empty)
├── unit/             # pytest unit tests
├── integration/      # empty
└── README.md         # this file
```

Run from the repository root, in the `sca` environment:

```bash
PYTHONPATH="$PWD:$PWD/services/side_channel_core:$PWD/services/side_channel_core/src" \
  python -m pytest services/side_channel_core/tests/unit
```

## Used by
- `scripts/run_cicd.sh unit`.

## TODOs
None.
