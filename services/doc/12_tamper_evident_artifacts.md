# 12 · Tamper-evident artifacts

How TraceFlow makes every result file evident when it was changed after the run, and how to check a
run you receive.

Every file a run writes carries its own Ed25519 signature (`services/side_channel_core/utils/seal.py`),
in a place its readers ignore, so every tool reads it unchanged:

| Format | Where the seal is |
|---|---|
| YAML (`summary.yaml`, snapshot, `device.yaml`) | first line, `# tfseal1:<public key>:<signature>`, over every byte below it |
| JSON (registries, reports, manifest) | the key `"_tfseal"` |
| JSONL (history rows, `run_map.jsonl`) | `"_tfseal"` in every row, chained: a changed, deleted or reordered row breaks the chain |
| `.npy` (rank curves) | a trailer after the array data |
| `.pt`, `.keras`, `.npz` | the zip archive comment |
| `.h5` (splits, configuration-specific dataset) | the root attribute `tfseal` |
| `.log` | a `# tfseal1:...` line appended whenever a writer closes |

A figure's job folder (`graphs/jobs/job_NNN_*/`, and a facet's folder) holds a
signed `sources.json`: the runs it was drawn from (name, hash, key), every file
of theirs it read with its seal state, and the figures with their SHA-256, so a
figure traces to its runs and a changed figure is reported by `make verify`.

A signature also covers the file's path inside its run folder, so files cannot
be swapped; renaming the run folder keeps it valid. TraceFlow checks the seal
whenever it reads the file: a file changed outside TraceFlow stops the read with
`TamperedArtifactError`, naming the file. A run's `device.yaml` records the key
it was sealed with (`run_device.artifact_seal`): a file of the run without a
seal, or signed by another key, is refused too (but for a log a killed run
left open). Files written before seals
existed only warn. The snapshot is the one exception to the run's key: it
travels, so a reproduction accepts the author's valid signature, and its first
line names who wrote it.

**A run sealed by another key** (a run someone else made and shipped, such as the release's example runs)
cannot be continued with this machine's key: TraceFlow would refuse to append to its signed histories. When a
run of the same hash is about to write into such a folder (`FORCE=1`, an import done again), the folder is moved,
unchanged, to `artifacts/<env>/set_aside/<its key id>/generated_models/<run>/`, where `make verify` still checks
it with its own key, and the new run starts in an empty folder with the shipped frozen configuration
(`utils/artifact_utils.set_aside_if_sealed_by_another_key`).

There is nothing to set up and nothing to share. `make` creates the key on first
use in `~/.config/traceflow/seal/signing.key` (owner-only; `TRACEFLOW_SEAL_DIR=`
moves it) and mounts it read-only into the container. Each seal carries its
public key, so anyone who clones the repository or receives a run verifies it
without exchanging keys; publish the key id with the results for readers to
compare. Seals make a change evident, not impossible: whoever holds the key can
re-sign.

```bash
make seal-key ENV=dev                                  # the key id (created if missing)
make verify ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow   # every artifact's seal state; exit 1 on a changed file
make verify ENV=dev PROJECT=EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_TraceFlow MODEL=<run>
make seal ENV=dev PROJECT=<PROJECT>   # once: sign the runs written before seals existed
```

`make seal` signs the files of earlier runs as they are now (their `device.yaml`
records `sealed_after_run: true`); checkpoints, `.npz` and `.h5` files keep
their SHA-256 records instead (checkpoint manifest, split contracts), which a
seal inside them would change. A file whose seal is broken is reported, never
re-signed. The training image needs `cryptography` (`requirements.txt`); without
it, files are written unsealed and reads warn.
