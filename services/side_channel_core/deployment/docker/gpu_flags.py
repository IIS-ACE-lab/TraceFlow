#!/usr/bin/env python3
# services/side_channel_core/deployment/docker/gpu_flags.py
"""The podman flags that give a rootless training container the NVIDIA GPUs (make run-stack).

The NVIDIA Container Toolkit describes what a container needs for the GPUs as a CDI specification:
the device nodes (/dev/nvidia*), the driver's libraries and tools to mount, and links to create
(libcuda.so.1 -> libcuda.so.<driver>). `podman run --device nvidia.com/gpu=all` reads that
specification from /etc/cdi or /var/run/cdi, but only when podman can parse it: podman 4.9
(Ubuntu 24.04) cannot read the specifications toolkit 1.18 and later write (cdiVersion 0.7,
`additionalGids`) and falls back to whatever older file it finds, which names the libraries of a
driver no longer installed. The toolkit's OCI hook needs root on Ubuntu 24.04 (AppArmor stops its
ldconfig step in a user namespace).

So the specification is generated here, as the user, from the driver installed now
(`nvidia-ctk cdi generate`, nothing written to disk), and turned into plain podman flags:
--device for each /dev/nvidia* node, -v for each library and tool, and -v of the link's target
for each link under /usr/lib (the image's loader finds /usr/lib/x86_64-linux-gnu without an
ldconfig step). Printed on one line; nothing is printed without nvidia-ctk or a GPU, and the
container then runs on the CPU (a run that asks for cuda stops: GPU FAILED).

    python3 gpu_flags.py            the flags, or nothing

Author: Shraddha Mishra
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys

try:
    import yaml
except ImportError:                      # the spec is asked for as JSON then
    yaml = None


def cdi_spec() -> dict | None:
    """The CDI specification of the GPUs and driver installed now, or None."""
    if not shutil.which("nvidia-ctk"):
        return None
    fmt = "yaml" if yaml else "json"
    try:
        out = subprocess.run(["nvidia-ctk", "--quiet", "cdi", "generate", "--format", fmt],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if yaml:
        return yaml.safe_load(out)
    import json
    return json.loads(out)


def podman_flags(spec: dict) -> list[str]:
    """--device and -v flags for the spec's common edits and its device `all`."""
    devices = spec.get("devices") or []
    edits = [spec.get("containerEdits") or {}] + [d.get("containerEdits") or {} for d in devices if d.get("name") == "all"]
    flags: list[str] = []
    seen: set[str] = set()

    def add(*flag: str) -> None:
        key = " ".join(flag)
        if key not in seen:
            seen.add(key)
            flags.extend(flag)

    for edit in edits:
        for node in edit.get("deviceNodes") or []:
            host = node.get("hostPath") or node["path"]
            if node["path"].startswith("/dev/nvidia") and os.path.exists(host):
                add("--device", host)
        for mount in edit.get("mounts") or []:
            if os.path.exists(mount["hostPath"]):
                ro = ":ro" if "ro" in (mount.get("options") or []) else ""
                add("-v", f'{mount["hostPath"]}:{mount["containerPath"]}{ro}')
        for hook in edit.get("hooks") or []:
            args = hook.get("args") or []
            if "create-symlinks" not in args:
                continue
            for i, arg in enumerate(args[:-1]):
                if arg != "--link":
                    continue
                target, _, link = args[i + 1].partition("::")
                host = os.path.normpath(os.path.join(os.path.dirname(link), target))
                if link.startswith("/usr/lib") and os.path.isfile(host):
                    add("-v", f"{os.path.realpath(host)}:{link}:ro")
    return flags


def main() -> int:
    spec = cdi_spec()
    if not spec:
        print("gpu_flags: no nvidia-ctk or no NVIDIA GPU: the container runs without a GPU", file=sys.stderr)
        return 0
    print(" ".join(shlex.quote(f) for f in podman_flags(spec)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
