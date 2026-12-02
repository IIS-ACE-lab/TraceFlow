"""The Makefile stops at once, with what to do, when TraceFlow's environment is not active.

- the check is the installed TraceFlow package, asked of the `python` on PATH
- a `python` without it, or none at all, stops every target before anything runs: "conda activate sca"
- a `python` with it lets the Makefile go on (here to a target that does not exist)

The Makefile runs from a copy in a temporary folder, with a fake `python`, so nothing of the clone is touched.

Author: Shraddha Mishra
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
MAKE = shutil.which("make")

pytestmark = pytest.mark.skipif(MAKE is None, reason="make is not installed")


def run_make(tmp_path: Path, python_exit: int | None):
    """make ENV=dev no-such-target, from a copy of the Makefile, with only a fake python (or none) beside
    the few commands the Makefile's parse needs."""
    shutil.copy(ROOT / "Makefile", tmp_path / "Makefile")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("bash", "sh", "git", "cat"):
        found = shutil.which(tool)
        if found:
            (bin_dir / tool).symlink_to(found)
    if python_exit is not None:
        fake = bin_dir / "python"
        fake.write_text(f"#!/bin/sh\nexit {python_exit}\n")
        fake.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": str(bin_dir)}
    return subprocess.run([MAKE, "ENV=dev", "no-such-target"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)


def test_a_python_without_traceflow_stops_make_with_what_to_do(tmp_path):
    out = run_make(tmp_path, python_exit=1)
    assert out.returncode != 0
    assert "TraceFlow's environment is not active" in out.stderr
    assert "conda activate sca" in out.stderr
    assert f"python here: {tmp_path / 'bin' / 'python'}" in out.stderr


def test_no_python_at_all_stops_make_the_same_way(tmp_path):
    out = run_make(tmp_path, python_exit=None)
    assert out.returncode != 0
    assert "python here: none" in out.stderr and "conda activate sca" in out.stderr


def test_a_python_with_traceflow_lets_make_go_on(tmp_path):
    out = run_make(tmp_path, python_exit=0)
    assert "environment is not active" not in out.stderr
    assert "No rule to make target 'no-such-target'" in out.stderr
