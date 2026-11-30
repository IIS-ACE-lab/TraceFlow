# services/side_channel_core/tests/unit/test_gpu_flags.py
"""deployment/docker/gpu_flags.py: a CDI specification becomes plain podman flags (rootless GPU, no hook)."""

import importlib.util
from pathlib import Path

import pytest

GPU_FLAGS = Path(__file__).resolve().parents[2] / "deployment" / "docker" / "gpu_flags.py"


@pytest.fixture
def gf():
    spec = importlib.util.spec_from_file_location("gpu_flags", GPU_FLAGS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_device_nodes_mounts_and_links_become_flags(gf, tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libcuda.so.580.1").write_text("driver")
    (lib / "libnvidia-ml.so.580.1").write_text("nvml")
    dev = tmp_path / "nvidia0"
    dev.write_text("")
    spec = {
        "cdiVersion": "0.7.0",
        "containerEdits": {
            "deviceNodes": [{"path": "/dev/nvidiactl", "hostPath": str(dev)},
                            {"path": "/dev/dri/card0", "hostPath": str(dev)}],          # graphics node: left out
            "mounts": [{"hostPath": str(lib / "libcuda.so.580.1"), "containerPath": "/usr/lib/x86_64-linux-gnu/libcuda.so.580.1",
                        "options": ["ro", "nosuid", "nodev", "rbind"]},
                       {"hostPath": str(tmp_path / "missing.so"), "containerPath": "/usr/lib/missing.so", "options": ["ro"]}],
            "hooks": [{"hookName": "createContainer", "path": "/usr/bin/nvidia-cdi-hook",
                       "args": ["nvidia-cdi-hook", "create-symlinks",
                                "--link", f"libcuda.so.580.1::{lib}/libcuda.so.1",
                                "--link", "libGLX_nvidia.so.580.1::/usr/share/glx/libGLX_indirect.so.0"]},
                      {"hookName": "createContainer", "path": "/usr/bin/nvidia-cdi-hook",
                       "args": ["nvidia-cdi-hook", "update-ldcache", "--folder", "/usr/lib/x86_64-linux-gnu"]}],
        },
        "devices": [{"name": "0", "containerEdits": {"deviceNodes": [{"path": "/dev/nvidia9", "hostPath": str(dev)}]}},
                    {"name": "all", "containerEdits": {"deviceNodes": [{"path": "/dev/nvidia0", "hostPath": str(dev)}]}}],
    }
    flags = gf.podman_flags(spec)
    assert flags[:2] == ["--device", str(dev)]                    # /dev/nvidiactl (hostPath), once
    assert flags.count("--device") == 1                           # dri left out; device "0" not read; "all" adds the same host node
    assert f"{lib}/libcuda.so.580.1:/usr/lib/x86_64-linux-gnu/libcuda.so.580.1:ro" in flags
    assert not any("missing.so" in f for f in flags)              # a mount whose host file is gone
    # a link under /usr/lib... is the link's target, mounted at the link's path; others are left out
    assert not any("libGLX_indirect" in f for f in flags)
    link_flags = [f for f in flags if f.endswith(f"{lib}/libcuda.so.1:ro")]
    assert link_flags == []                                       # the link is not under /usr/lib here


def test_a_link_under_usr_lib_mounts_its_target(gf, monkeypatch):
    real = "/usr/lib/x86_64-linux-gnu/libcuda.so.580.1"
    monkeypatch.setattr(gf.os.path, "isfile", lambda p: p == real)
    monkeypatch.setattr(gf.os.path, "realpath", lambda p: p)
    spec = {"containerEdits": {"hooks": [{"args": ["nvidia-cdi-hook", "create-symlinks",
                                                   "--link", "libcuda.so.580.1::/usr/lib/x86_64-linux-gnu/libcuda.so.1"]}]},
            "devices": []}
    assert gf.podman_flags(spec) == ["-v", f"{real}:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro"]


def test_without_nvidia_ctk_no_flags_and_no_failure(gf, monkeypatch, capsys):
    monkeypatch.setattr(gf.shutil, "which", lambda name: None)
    assert gf.cdi_spec() is None
    assert gf.main() == 0
    out = capsys.readouterr()
    assert out.out == "" and "runs without a GPU" in out.err
