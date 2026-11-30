# services/side_channel_core/deployment/docker
The training container of TraceFlow. The root `Makefile` builds its image and runs every training, test and import in it with **podman, rootless**: no step needs `sudo`. The images, the build cache and the containers belong to the user who runs `make`; inside the container the processes run as that user, so every file a run writes is theirs, and they can stop any run or build themselves.

## Contents
```text
docker/
├── Dockerfile     # the image: Ubuntu 24.04, Python 3.12, PyTorch 2.9.1 with its CUDA 12.8 libraries; stages dev, staging, prod
├── gpu_flags.py   # the podman flags that give the container the NVIDIA GPUs (make run-stack)
├── tmp/           # the container's temporary folder (/app/tmp), created by make
└── README.md      # this file
```

## What the machine needs (once)
Whoever administers the machine installs these; using them needs no administrator.

| Need | Check (as the user) |
|---|---|
| podman 4.9 or later, rootless: `podman`, `uidmap` (newuidmap, newgidmap), `passt` or `slirp4netns`, `fuse-overlayfs` | `podman info --format '{{.Host.Security.Rootless}}'` prints `true` |
| a sub-UID and sub-GID range for the user (`/etc/subuid`, `/etc/subgid`; most systems add one with the user) | `podman unshare id -u` prints `0` |
| for GPUs: the NVIDIA driver and the NVIDIA Container Toolkit (`nvidia-ctk`) | `python3 services/side_channel_core/deployment/docker/gpu_flags.py` prints `--device /dev/nvidia…` flags |

Ubuntu 24.04 restricts user namespaces with AppArmor; its podman package carries the profile that allows them, so nothing else is set. Without podman the `make` targets stop; a run can still go on the host: services/doc/01_setting_up_the_sca_environment.md §1.16 (the conda environment, `ALLOW_HOST_RUN=1`), which records the Python environment in place of an image.

## Commands
```bash
make build-image ENV=dev                         # the image (make orchestrate builds it too, when missing)
make orchestrate ENV=dev PROJECT=<PROJECT>       # train and test in the container
podman logs -f --tail 100 sidechannel            # the running container's output
make stack-down ENV=dev                          # stop the training container (SIGINT, 60 s to stop)
make kill-build ENV=dev                          # cancel an image build
make docker-teardown ENV=dev [FORCE=1]           # remove the containers, sidechannel images, unused volumes, tmp/ and the build log
```
Every command above acts on the user's own containers, images and processes only.

## How a run is started (`make run-stack`)
| What | How |
|---|---|
| image | `sidechannel:<ENV>-<id>`. For dev, `<id>` is a hash of the Dockerfile, requirements.txt, the user's ids and the timezone: a commit never rebuilds it. staging and prod copy the code into the image (their tag is the commit), but `run-stack` mounts the checkout over that copy in every ENV, as for dev. |
| user | `--userns=keep-id --user <uid>:<gid>`: the container's user is the host user. |
| code and data | the checkout's `services/side_channel_core`, `mlops`, `visualization`, `graph_manager`, `model_judge` and `projects/` are mounted, so a dev run uses the code as it is on disk (its `device.yaml` records the commit and whether `services/` differed from it). |
| GPU | `gpu_flags.py`: the device nodes and driver files `nvidia-ctk cdi generate` names for the driver installed now, as plain `--device` and `-v` flags. podman 4.9 cannot parse the CDI files the toolkit writes today (cdiVersion 0.7), and the toolkit's OCI hook needs root on Ubuntu 24.04. `GPU_DEVICES="--device nvidia.com/gpu=all"` uses podman's own CDI support instead, where it reads them; `GPU_DEVICES=` runs without a GPU (a run that asks for `cuda` then stops with GPU FAILED, never on the CPU unasked). |
| other settings | `--network host`, `--shm-size 2g` (`SHM_SIZE=`), stop signal SIGINT with 60 s to stop, `--restart no` for dev (`unless-stopped` for staging and prod). |
| seals | the signing key (`TRACEFLOW_SEAL_DIR`, default `~/.config/traceflow/seal`, created by `make seal-key`) mounted read-only. |
| exit code | `podman run` returns the container's: a failed run fails `make`, and `make experiment` stops there. |
| output | each line prefixed with the container's name in bold cyan, as the panel and the tmux logs show it. |

`PODMAN=` selects another podman binary.

## Image record
Each run's `device.yaml` holds the image it ran in: the tag, the image ID (`sha256:…` of the image configuration, exact even for an image never pushed) and its repository digests, read on the host with `podman image inspect` before the run starts.

## Troubleshooting
- `podman cannot run containers for <user>`: run `podman info`; its last line names the missing piece (often the sub-UID range).
- No GPU in the container: run the GPU check above. Without output, `nvidia-ctk` is missing or no NVIDIA GPU answers (`nvidia-smi`).
- `projects/ holds files not owned by <user>`: a container that once ran as root (or another user) wrote them. TraceFlow cannot write or remove them; the machine's administrator can give them back (`chown -R <uid>:<gid> projects`).
- Disk: the images live in `~/.local/share/containers/storage` (about 8 GB for one image); `make docker-teardown ENV=dev` frees them.

## Used by
- The root `Makefile`: `build-image`, `run-stack`, `stack-down`, `kill-build`, `docker-teardown`, and every target that trains or tests (`orchestrate`, `experiment`, `rerun`, `test`, `import`, `reproduce`).
- The TraceFlow Monitor panel: the container's health (`podman ps -a`), the build progress (`logs/build_image.log`), Kill build and Docker tear down.

## TODOs
None.
