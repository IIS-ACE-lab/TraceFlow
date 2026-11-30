"""traceflow/__init__.py

TraceFlow as a pip package (pyproject.toml): the `traceflow` command of traceflow/cli.py. The framework
itself is services/ and runs from the clone; nothing here imports it.

Author: Shraddha Mishra
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("TraceFlow")
except PackageNotFoundError:  # used from the clone without `pip install .` (as the unit tests do)
    __version__ = "1.0.0"
