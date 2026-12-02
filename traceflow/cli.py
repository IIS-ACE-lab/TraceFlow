"""traceflow/cli.py

The `traceflow` command (also `TraceFlow`), installed by `pip install .` from the clone:
`traceflow <target> [NAME=value ...]` runs `make <target> ...` in the TraceFlow clone, from any directory, so
`traceflow experiment ENV=dev PROJECT=<P> QUEUE=<Q>` is `make experiment ENV=dev PROJECT=<P> QUEUE=<Q>`.
The clone is $TRACEFLOW_ROOT (setup_sca_env.sh records it in the conda environment), else the clone that
holds the current directory. `traceflow --version` names the version, the author and the licence;
`traceflow where` prints the clone; `traceflow` alone prints the usage. make runs with this command's own
environment first on PATH, so its `python` is that environment's even when another one is active or the command
is called by its full path.

Author: Shraddha Mishra
"""
import os
import sys
from pathlib import Path

from traceflow import __version__

AUTHOR = "Shraddha Mishra"
LICENCE = "MIT License, Copyright (c) 2026 IIS-ACE-lab"   # LICENSE's first two lines (test_traceflow_command.py)

USAGE = """usage: traceflow <make target> [NAME=value ...]     (runs make in the TraceFlow clone)
       traceflow --version | where | help

  traceflow experiment ENV=dev PROJECT=<project> QUEUE=<queue> [FORCE=1]
  traceflow import     ENV=dev PROJECT=<project> [FORCE=1]
  traceflow graph      ENV=dev PROJECT=<project> GRAPH_ID=<n>
  traceflow verify     ENV=dev PROJECT=<project>
  traceflow panel      ENV=dev
Every target and variable: README.md and services/doc/08_command_line.md."""


def is_clone(path: Path) -> bool:
    """A TraceFlow clone: the root Makefile beside services/side_channel_core."""
    return (path / "Makefile").is_file() and (path / "services" / "side_channel_core").is_dir()


def find_root() -> Path:
    """$TRACEFLOW_ROOT, else the clone holding the current directory; exits with a message otherwise."""
    env = os.environ.get("TRACEFLOW_ROOT")
    if env:
        if is_clone(Path(env)):
            return Path(env).resolve()
        sys.exit(f"traceflow: TRACEFLOW_ROOT={env} is not a TraceFlow clone "
                 "(no Makefile beside services/side_channel_core)")
    here = Path.cwd().resolve()
    for path in (here, *here.parents):
        if is_clone(path):
            return path
    sys.exit("traceflow: no TraceFlow clone found; run it inside one, or set TRACEFLOW_ROOT to the clone")


def version_text() -> str:
    return f"TraceFlow {__version__} by {AUTHOR}\n{LICENCE}"


def main(argv=None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("help", "-h", "--help"):
        print(USAGE)
        return
    if args[0] in ("--version", "-V", "version"):
        print(version_text())
        return
    root = find_root()
    if args[0] == "where":
        print(root)
        return
    # make's `python` is this command's own: the environment TraceFlow is installed in, activated or not.
    bin_dir = str(Path(sys.executable).parent)
    os.environ["PATH"] = os.pathsep.join([bin_dir, *(p for p in os.environ.get("PATH", "").split(os.pathsep)
                                                     if p and p != bin_dir)])
    os.execvp("make", ["make", "-C", str(root), *args])


if __name__ == "__main__":
    main()
