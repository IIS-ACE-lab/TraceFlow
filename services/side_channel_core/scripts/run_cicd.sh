#!/usr/bin/env bash
# services/side_channel_core/scripts/run_cicd.sh
#
# The checks to run before a merge, on this machine: no GPU, no dataset, no container.
#
#   bash services/side_channel_core/scripts/run_cicd.sh            # all three, in order
#   bash services/side_channel_core/scripts/run_cicd.sh unit       # one or more of: unicode unit panel
#
#   unicode  scripts/check_hidden_unicode.py over the tracked files
#   unit     the unit tests (services/side_channel_core/tests/unit), with the GPU hidden
#   panel    the TraceFlow Monitor panel tests (services/visualization/vscode_monitor/test)
#
# PYTHON (default: python) needs requirements.txt and torch; NODE (default: node) is Node.js 22.
# The first failing step stops the run with its exit code.
#
# Author: Shraddha Mishra
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${PYTHON:-python}"
NODE="${NODE:-node}"
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(unicode unit panel)

for step in "${STEPS[@]}"; do
  echo "== $step"
  case "$step" in
    unicode)
      "$PY" "$ROOT/services/side_channel_core/scripts/check_hidden_unicode.py" "$ROOT" ;;
    unit)
      (cd "$ROOT" && CUDA_VISIBLE_DEVICES= KERAS_BACKEND=torch \
        PYTHONPATH="$ROOT:$ROOT/services/side_channel_core:$ROOT/services/side_channel_core/src" \
        "$PY" -m pytest -q -p no:cacheprovider services/side_channel_core/tests/unit) ;;
    panel)
      (cd "$ROOT/services/visualization/vscode_monitor" && "$NODE" --test test/*.test.js) ;;
    *)
      echo "unknown step '$step' (unicode, unit, panel)" >&2; exit 2 ;;
  esac
done
echo "== all passed: ${STEPS[*]}"
