# 02 · Container runtime and image build

`make orchestrate`, `make experiment`, `make test`, `make import` and `make rerun` build the training
image with `podman build` and run it with `podman run`, **rootless**: no step needs `sudo`. The image,
the build cache and the containers are yours, and the container runs as you. What the machine needs once,
and how a run is started, is in
[`services/side_channel_core/deployment/docker/README.md`](../side_channel_core/deployment/docker/README.md).
Check:

```bash
podman info --format '{{.Host.Security.Rootless}}'                       # must print: true
python3 services/side_channel_core/deployment/docker/gpu_flags.py         # GPU machines: --device /dev/nvidia… flags
```

## 2.1 `podman not found`
Install podman (with `uidmap`, `passt` or `slirp4netns`, `fuse-overlayfs`): a one-time task for whoever
administers the machine. Without podman the `make` targets stop; a run can still be started on the host with `ALLOW_HOST_RUN=1`
(guide [01 §1.16](01_setting_up_the_sca_environment.md#116-training-on-the-host-without-podman)); such a run
records its Python environment in place of an image.

## 2.2 `podman cannot run containers for <user>`
`make` runs `podman info` before every run and prints its last line. The usual cause is a missing
sub-UID range: `grep "^$(id -un):" /etc/subuid /etc/subgid` must print one line each (the administrator adds
them, e.g. `usermod --add-subuids 100000-165535 --add-subgids 100000-165535 <user>`). Then:

```bash
podman system migrate
podman unshare id -u                     # must print: 0
```

## 2.3 The container does not see the GPU
The run stops with `GPU FAILED` when `device: cuda` finds no GPU; it never falls back to the CPU unasked.
`make run-stack` prints `GPU: <n> device nodes, <m> driver files`. With `0 device nodes`:

```bash
nvidia-smi                                                               # the driver answers on the host?
nvidia-ctk --version                                                      # the NVIDIA Container Toolkit is installed?
python3 services/side_channel_core/deployment/docker/gpu_flags.py         # the flags for podman
```

The flags are built from the driver installed now, so a driver upgrade needs nothing more. On a machine
where podman reads the NVIDIA CDI files itself, `GPU_DEVICES="--device nvidia.com/gpu=all"` uses them
instead (`podman run --rm --device nvidia.com/gpu=all ubuntu nvidia-smi` tests it).

## 2.4 DNS errors during the build
`podman build` downloads the Ubuntu packages and the Python wheels. A `Temporary failure in name
resolution` is the host's network: check `getent hosts download.pytorch.org` on the host, then build again
(`make build-image ENV=dev FORCE=1`).

## 2.5 A container is left over / the name is taken
`make orchestrate` stops and replaces the previous `sidechannel` container (`podman run --replace`). By hand:

```bash
podman ps -a --format '{{.Names}} {{.Status}}'
make stack-down ENV=dev                   # SIGINT, 60 s to stop, then removed
```

## 2.6 The run failed
`container sidechannel exit code=<n>` follows the run's own error in the output above it (often a
configuration error, guide [04](04_running_experiments.md)). The stopped container is kept until the next
run, so its output stays readable: `podman logs --tail 200 sidechannel`.

## 2.7 An image build hangs or must stop
```bash
make kill-build ENV=dev                   # the podman build and any build container it left
```

## 2.8 Disk full
The images live in `~/.local/share/containers/storage` (about 8 GB for one).

```bash
podman system df
podman images | grep sidechannel
podman rmi sidechannel:<old tag>          # one per old tag
podman image prune -f
make docker-teardown ENV=dev              # every sidechannel image and container, unused volumes, tmp/
```

`ENV=prod` prunes unused images before each build.

## 2.9 A code change is not picked up
A dev run mounts the checkout's code, so a change of `services/` is used by the next run without a
rebuild. The dev image is rebuilt only when the Dockerfile, `requirements.txt`, your ids or the timezone
change (its tag is their hash). The staging and prod images also copy the code, but `make run-stack` mounts
the checkout over that copy for every ENV (Makefile `run-stack`), so in every ENV the next run uses the
code on disk and no rebuild is needed. `FORCE=1` on `make orchestrate` also re-runs trials the registry
marks DONE (guide [04](04_running_experiments.md#44-nothing-runs-all-trials-are-done)).

## 2.10 What goes into the image
The build context is the repository root, filtered by `.dockerignore`: code only. Credentials, datasets
(`services/side_channel_core/data/`), `projects/` and `.git/` are excluded; `make run-stack` mounts the code
and `projects/` at run time. If a build step needs a file that `.dockerignore` excludes, add a `!path`
exception there rather than removing a whole rule.
