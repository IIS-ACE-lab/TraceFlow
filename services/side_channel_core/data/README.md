# services/side_channel_core/data

The databases TraceFlow trains on. Each database type (`data[].type` in a project's
`params.yaml`, registered in `src/sca/dataset_types.py`) has its folder here. The databases are
not part of the repository: a run downloads the one it selects from its authors and checks it.
A checkout may also keep a copy of each as a git submodule (`../<NAME>-data.git` beside its own
repository, listed in `.gitmodules`), a backup for when a source cannot be reached.

| Type | Folder | Files | Key | Source |
|---|---|---|---|---|
| `ASCADf` | `ASCAD/ATMEGA_AES_v1/ATM_AES_v1_fixed_key/ASCAD_data` | `ASCAD_databases/ASCAD.h5`, `ASCAD_desync50.h5`, `ASCAD_desync100.h5`, `ATMega8515_raw_traces.h5` | one fixed key | ANSSI-FR/ASCAD, data.gouv.fr zip (SHA-256 published) |
| `ASCADr` | `ASCAD/ATMEGA_AES_v1/ATM_AES_v1_variable_key/ASCAD_data` | `ASCAD_databases/ASCAD.h5` (+ desync and raw files, fetched when used) | random per profiling trace, fixed in the attack set | ANSSI-FR/ASCAD, data.gouv.fr (SHA-256 published) |
| `CHES_CTF_2018` | `CHES_CTF_2018/CHES_CTF_2018_data` | `source/ches_ctf.h5` -> `CHES_CTF_2018.h5` (converted) | one fixed key for profiling, another for the attack | AISyLab/EnsembleSCA copy; licence not stated (original: CC-BY-4.0) |
| `AES_RD` | `AES_RD/AES_RD_data` | `source/ctraces_fm16x4_2.mat` -> `AES_RD.h5` (converted) | one fixed key (from the README) | ikizhvatov/randomdelays-traces; **CC BY-NC 4.0** |
| `DPAv4` | `DPAv4/DPAv4_data` | `source/DPAv4_dataset.zip` -> `DPAv4.h5` (converted) | one fixed key; known per-trace mask, label `Sbox[p0 ^ k0] ^ mask` (byte 0 only) | Zaid et al. 2020 (gabzai/Methodology-for-efficient-CNN-architectures-in-SCA); licence not stated |
| `AES_HD` | `AES_HD/AES_HD_data` | `source/traces_{1..5}.csv`, `labels.csv`, `AES_HD_dataset.zip` -> `AES_HD.h5` (converted) | one fixed last-round key, recorded as byte 0x00 (Zaid's convention); label `InvSbox[c11 ^ k] ^ c7` (byte 11 only) | official AESHD/AES_HD_Dataset traces and labels, ciphertext bytes from Zaid et al. 2020; licence not stated |

## How a database gets here

Nothing has to be downloaded by hand. A run that selects a data entry whose database is
missing fetches it once (`utils/dataset_fetch.py`):

1. its submodule, when the checkout has one (`.gitmodules`) and its server is reachable. `make
   orchestrate` does this on the host before the container starts (`make dataset-submodule`):
   the container mounts this folder but not the checkout's `.git`;
2. otherwise the official download, by the run (always, for a checkout without submodules).

Every file must match the SHA-256 its authors publish (for the AISyLab and AES_RD copies,
the digest of the file as first downloaded and checked) before it is put in place.
A converted type (`CHES_CTF_2018`, `AES_RD`, `DPAv4`, `AES_HD`) is then made once from its checked source in the
ASCAD layout the runtime reads (`src/sca/converters/<type>.py`); the file records its sources'
SHA-256 and the converter version, and the submodule ignores it. Only the database a run
selects is fetched; loading a configuration downloads nothing. A failure stops the run with
`status_reason: "DATA FAILED: ..."`.

Each run checks the database it opens again: a downloaded file against its published SHA-256,
a converted file against the sources and converter version of the registry. A changed or
replaced file stops the run (`DATA FAILED`, delete it and the run fetches or makes it again).
The run's `device.yaml` records the file and its SHA-256 under `run_device.database` (for a
converted file also its converter and sources; for a database outside the registry its
SHA-256). Digests are cached in `.traceflow_digests.json` here by size and modification time,
so the 6 GB raw ASCAD file is hashed once.

The entry's ranges are checked against the registered file's trace counts when the
configuration loads (`TRACE_COUNTS` in `src/sca/dataset_types.py`): `profiling_range` and
`attack_range` against its profiling and attack traces (a raw file's rows), `validation_range`
and `test_range` against the traces `attack_range` selects, `target_range` plus the largest
desync shift against its samples. ASCADr's desync and raw files are not listed yet; their
ranges are checked when the run reads them.

With submodules, one is fetched ahead of a run by `git submodule update --init <folder>`.

## Adding a database type

1. Its entry in `src/sca/dataset_types.py` `TYPES`: key mode (`fixed_key`), whether profiling
   and attack share the key (`shared_key`), random profiling keys (`random_profiling_keys`),
   the data-entry keys it requires and allows, and its sources (URL + SHA-256) or conversion.
   A label other than the first-round S-box output is a `target` (`sbox_masked`, `inv_sbox_hd`,
   `src/sca/leakage_models.py`) with the attack bytes it is defined for (`attack_bytes`); the
   attack scores every key guess with it, and LDD/Lm (S-box only) refuse it.
2. A converter in `src/sca/converters/` when the source is not in the ASCAD layout.
3. Optionally, its submodule here: `git submodule add ../<NAME>-data.git services/side_channel_core/data/<FAMILY>/<NAME>_data`.

ANSSI's own scripts for ASCAD (`ASCAD_generate.py`, `ASCAD_train_models.py`, ...) are at
https://github.com/ANSSI-FR/ASCAD.
