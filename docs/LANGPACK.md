# Sloth language pack format (`sloth-langpack` v1)

A language pack is a directory that users can import. The engine lists packs under a root directory and refuses to load a pack until the manifest, paths, sizes, and SHA-256 checksums match.

## Layout

```
packs/hi-mr-ur/
  pack.json
  hi-mr-ur.tzf
packs/tinyasr-tinylid/
  pack.json
  tinylid.bin
```

Create a pack from an official TinyASR runtime file:

```bash
python3 tools/make_langpack.py --src models/hi-mr-ur.tzf.gz --out packs/hi-mr-ur
python3 tools/make_langpack.py --src models/tinylid.bin.gz --out packs/tinyasr-tinylid
./tinyvoice --validate-pack packs/hi-mr-ur
./tinyvoice --list-packs packs
./tinyvoice --pack packs/hi-mr-ur --lang hi --audio speech.wav
```

## Manifest fields

| Field | Required | Meaning |
|---|---|---|
| `format` | yes | Must be `sloth-langpack` |
| `format_version` | yes | Must be `1` |
| `id` | yes | Stable pack id |
| `version` | yes | Pack version string |
| `license` | yes | SPDX id of the payload, e.g. `Apache-2.0` |
| `kind` | no | `asr` (default) or `lid` |
| `backend` | no | `tinyvoice-zipformer`, `tinyasr-zapformer`, or `tinylid` |
| `arch` | no | `zipformer` or `zapformer`; must match the TZF header when present |
| `source` | no | Upstream URL |
| `languages` | recommended | `{code, script, output}` entries |
| `files` | yes | `{role, path, sha256, size}` |

`path` must be a relative path inside the pack directory. Absolute paths, `..`, and backslashes are rejected.

## Engine API

```c
int tinyvoice_pack_validate(const char *pack_path, tinyvoice_pack_info *out, char *err, size_t err_len);
int tinyvoice_pack_list(const char *root, tinyvoice_pack_info *out, int cap, char *err, size_t err_len);
tinyasr_models *tinyvoice_pack_load(const char *pack_path, char *err, size_t err_len);
int tinyvoice_tzf_probe(const char *path, tinyvoice_tzf_info *out, char *err, size_t err_len);
int tinyvoice_lid_probe_file(const char *path, tinyvoice_lid_info *out, char *err, size_t err_len);
```

`tinyvoice_pack_load` validates first, then loads the ASR file through `tinyasr_load_file`, which on this branch includes the PR #1 overflow and hyperparameter checks.

## What the current C engine can run

- Zipformer packs (`hi-mr-ur.tzf`, TZF6) load and transcribe.
- Zapformer packs (`bn`, `ta-te-kn-ml`, `gu-bn-pa-si-or-as`, TZF7) validate as packs, then fail at load with `zapformer arch is not yet enabled`. Listing still reports their languages and architecture so the host can hide them or route them to another backend.

## Safety notes

Checksums stop accidental corruption and swapped files. They are not a signature scheme: a pack author who can write `pack.json` can also write a matching hash. Hosts that import untrusted packs should still treat the TZF parser as the security boundary and keep PR #1's loader checks.
