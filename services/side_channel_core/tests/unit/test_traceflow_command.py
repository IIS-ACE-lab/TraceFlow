"""The `traceflow` command (traceflow/cli.py) and TraceFlow's pip metadata (pyproject.toml).

- the clone is $TRACEFLOW_ROOT, else the clone holding the current directory; anything else exits with a message
- `traceflow <target> ...` runs `make -C <clone> <target> ...`, with its own environment first on PATH
- `traceflow --version` names the version, the author and LICENSE's licence line
- pyproject.toml names the author of `traceflow --version` and the licence of LICENSE; the package's
  dependencies are requirements.txt, without PyTorch

Author: Shraddha Mishra
"""
import os
import tomllib
from pathlib import Path

import pytest

from traceflow import cli

ROOT = Path(__file__).resolve().parents[4]


def make_clone(path: Path) -> Path:
    (path / "services" / "side_channel_core").mkdir(parents=True)
    (path / "Makefile").write_text("all:\n")
    return path


def test_the_root_is_traceflow_root_when_it_is_a_clone(tmp_path, monkeypatch):
    clone = make_clone(tmp_path / "clone")
    monkeypatch.setenv("TRACEFLOW_ROOT", str(clone))
    monkeypatch.chdir(tmp_path)
    assert cli.find_root() == clone.resolve()


def test_a_traceflow_root_that_is_no_clone_exits_with_a_message(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEFLOW_ROOT", str(tmp_path))
    with pytest.raises(SystemExit, match="is not a TraceFlow clone"):
        cli.find_root()


def test_without_traceflow_root_the_clone_holding_the_current_directory(tmp_path, monkeypatch):
    clone = make_clone(tmp_path / "clone")
    (clone / "projects" / "P").mkdir(parents=True)
    monkeypatch.delenv("TRACEFLOW_ROOT", raising=False)
    monkeypatch.chdir(clone / "projects" / "P")
    assert cli.find_root() == clone.resolve()


def test_outside_any_clone_it_exits_with_a_message(tmp_path, monkeypatch):
    monkeypatch.delenv("TRACEFLOW_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no TraceFlow clone found"):
        cli.find_root()


def test_a_target_runs_make_in_the_clone_with_every_argument(tmp_path, monkeypatch):
    clone = make_clone(tmp_path / "clone")
    monkeypatch.setenv("TRACEFLOW_ROOT", str(clone))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))     # main() puts its environment first on PATH
    calls = []
    monkeypatch.setattr(cli.os, "execvp", lambda prog, argv: calls.append((prog, argv)))
    cli.main(["experiment", "ENV=dev", "PROJECT=P", "QUEUE=q", "FORCE=1"])
    assert calls == [("make", ["make", "-C", str(clone.resolve()), "experiment", "ENV=dev", "PROJECT=P",
                               "QUEUE=q", "FORCE=1"])]


def test_make_runs_with_the_commands_own_environment_first_on_path(tmp_path, monkeypatch):
    clone = make_clone(tmp_path / "clone")
    monkeypatch.setenv("TRACEFLOW_ROOT", str(clone))
    env_bin = tmp_path / "envs" / "sca" / "bin"
    monkeypatch.setattr(cli.sys, "executable", str(env_bin / "python"))
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", str(env_bin), "/bin"]))
    paths = []
    monkeypatch.setattr(cli.os, "execvp", lambda prog, argv: paths.append(os.environ["PATH"]))
    cli.main(["experiment", "ENV=dev"])
    assert paths == [os.pathsep.join([str(env_bin), "/usr/bin", "/bin"])]      # first, and only once


def test_version_help_and_where_never_run_make(tmp_path, monkeypatch, capsys):
    clone = make_clone(tmp_path / "clone")
    monkeypatch.setenv("TRACEFLOW_ROOT", str(clone))
    monkeypatch.setattr(cli.os, "execvp", lambda *a: pytest.fail("make was run"))
    cli.main(["--version"])
    cli.main([])
    cli.main(["where"])
    out = capsys.readouterr().out
    assert out.startswith(f"TraceFlow {cli.__version__} by Shraddha Mishra\nMIT License, Copyright (c) 2026 IIS-ACE-lab\n")
    assert "usage: traceflow <make target>" in out
    assert out.rstrip().endswith(str(clone.resolve()))


def test_the_licence_line_is_the_one_of_license():
    first, _, copyright_line = (ROOT / "LICENSE").read_text().splitlines()[:3]
    assert cli.LICENCE == f"{first}, {copyright_line}"


def test_pyproject_names_the_author_and_the_licence():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert cli.AUTHOR == project["authors"][0]["name"]
    assert project["license"] == "MIT" and (ROOT / "LICENSE").read_text().startswith("MIT License")
    assert project["license-files"] == ["LICENSE"]


def test_the_package_installs_requirements_txt_and_holds_only_the_command():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    setuptools = pyproject["tool"]["setuptools"]
    req = setuptools["dynamic"]["dependencies"]["file"]
    assert req == ["services/side_channel_core/infra/environment/requirements.txt"]
    assert setuptools["packages"] == ["traceflow"]
    pins = (ROOT / req[0]).read_text().splitlines()
    assert not [p for p in pins if p.strip().lower().startswith(("torch==", "torchvision", "torchaudio"))]
    assert pyproject["project"]["scripts"] == {"traceflow": "traceflow.cli:main", "TraceFlow": "traceflow.cli:main"}
