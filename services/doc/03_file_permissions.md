# 03 · File permissions

The training container runs as you (rootless podman, `--userns=keep-id`), so every file a run writes under
`projects/<P>/` is yours, and TraceFlow never needs `sudo`. A `Permission denied` comes from a file someone
else owns: written by a container that once ran as root, or by another user.

Run every command below from the repository root:

```bash
cd "$(git rev-parse --show-toplevel)"
```

## 3.1 Cannot delete or write project artifacts
Find what is not yours:

```bash
find projects -not -user "$(id -u)" | head
```

`make` prints the first such file before every target that writes to `projects/`, and goes on. TraceFlow
cannot take them over; the machine's administrator gives them back once:

```bash
chown -R <uid>:<gid> projects/<P>                 # run by the administrator; `id -u`, `id -g` give your ids
```

## 3.2 Stop pip from trying `--user` inside conda
When pip finds `site-packages` not writable it installs into `~/.local` instead of the environment. Create
the environment in your own conda (guide [01](01_setting_up_the_sca_environment.md)), where it is always
writable, rather than in a shared one.

## 3.3 A mount source is missing or not writable
`podman run` refuses a mount whose source does not exist. `make` creates what it mounts
(`deployment/docker/tmp/`, the seal key folder); a project folder must exist and be yours:

```bash
P=projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow     # your project
mkdir -p "$P/config" "$P/artifacts"
test -w "$P/artifacts" && echo "artifacts writable" || echo "artifacts NOT writable"
```

The image is built with your user and group ids (`make build-image` passes them), and the container's user
is mapped to you, so files written by a run are owned by you.

## 3.4 `Permission denied` on a `.sh` script
Every script is tracked as executable; a copy or an editor can drop the bit. Restore it:
```bash
chmod +x <the script>                          # or: git checkout -- <the script>
```
(`setup.sh` also sets the bit on `scripts/*.sh` and `infra/environment/*.sh`, but it is the whole installer and
stops when the `sca` environment exists: guide 01 §1.3.)

## 3.5 Stale lock files
| File | Written by | Safe to delete when |
|---|---|---|
| `projects/<P>/config/.graph_config.yaml.lock` | `make judge` updating job 0 | no `make judge` is running |
| `services/side_channel_core/deployment/docker/tmp/orchestrator.pid` | the orchestrator | no run is going: delete it by hand (`make docker-teardown` also removes it, with the images) |
| `services/side_channel_core/deployment/docker/tmp/cleanup.lock` | trial cleanup | no run is going |

Lock files are not errors by themselves; they are left over after a crash.
