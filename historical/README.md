# Published research archive

Start with the [original report index](reports/cognition/README.md), the [frozen protocols](docs/experiments/) or the [MS2 decision and its exceptions](reports/cognition/ms2/README.md). For the red-road study (COG-EXP-012B), compare the [protocol](docs/experiments/cognition-slot-fidelity.md), [report](reports/cognition/slot-fidelity/README.md) and [measurements](reports/cognition/slot-fidelity/summary.json).

These are **unaltered records**, not instructions to launch runs. Follow links to scripts, tests and `src` in the [original tree](https://github.com/AtA-Systems/trashpanda-research/tree/294ea57bf02eac8c28ed1210bcb13bc440013d0d) or extract the archive below. Some original links still point to the Wiki. The cited publications remain authoritative; this copy does not retire or redirect them.

## Check the evidence offline

Use a full Git clone of Trashpanda on Linux (symlinks enabled), Bash, GNU coreutils, diffutils, Python 3.11 and pytest 9.0.2. Only pytest and its dependencies are needed for this selection. If necessary, prepare a disposable environment first (downloads may be required):

```bash
envdir=$(mktemp -d)
uv venv --python 3.11 "$envdir/venv"
uv pip install --python "$envdir/venv/bin/python" pytest==9.0.2
source "$envdir/venv/bin/activate"
```

From the Trashpanda root, run:

```bash
bash historical/verify.sh
```

Expect **21 passed**. The [checker](verify.sh) verifies the two SHA-256 anchors, checks the bundle against an empty repository, runs `git fsck`, checks both tips, compares the complete regular-file inventory and diffs the browsable copy. It reconstructs `upstream` from the local Git object store, not the working tree. All checkouts and test execution are under a fresh `/tmp` directory removed on exit. A shallow clone or source ZIP may lack the pin; use a full clone rather than substituting current software.

The original `test_published_evidence.py` and `test_cognition_milestone.py` check receipts, source hashes, the [comparison publication manifest](reports/cognition/comparison/publication-manifest.json) and MS1 summaries. `test_ms2_release.py` checks public 14E–H arithmetic including failed gates and invalid replay. Verified on CPython 3.11.18 / pytest 9.0.2: **17 passed** on `main` (first two files), **21 passed** on the publication (all three). No GPU, training, model downloads or checkpoint access. Hash agreement does not independently reproduce predictions, including 12B. To recompute the 90 cells from the 12B predictions, follow the [optional `--roads` setup](../docs/research/reproduce.md). The unrestricted suite includes training fixtures and is deliberately **not** invoked.

## Source boundary

[Trashpanda research](https://github.com/AtA-Systems/trashpanda-research) inventory, 2026-12-21. Local observations are read-only; the archive came from a separate clone of public Git refs, never from a working directory.

| Ref observed | Commit | Disposition |
| --- | --- | --- |
| `main`, cached `origin/main` and live `main` | `c526aa37602e4b22d423c1f8b935046b45647942` | Bundled baseline, 51 commits, 353 paths |
| Local `research/14a` | `156418252e124e2a588e7f18a3411137dfc7d906` | Ancestor only; not used as a release |
| Cached `origin/research/14a` | `2596f0ba5e091f7cecaa660123e42ed57a67a2b2` | Ancestor only; not a current remote observation |
| Published 14E–H closeout, also live `research/14a` at inventory | `294ea57bf02eac8c28ed1210bcb13bc440013d0d` | Bundled, exported and verified; 77 commits, 522 paths |
| Software gitlink `upstream` at both tips | `f90a4261c8c8f9723967ab5fec7432af5340a151` | Kept once in [Trashpanda history](https://github.com/AtA-Systems/trashpanda/commit/f90a4261c8c8f9723967ab5fec7432af5340a151); `src` is a symlink to `upstream/src` |

The closeout was **not merged into research `main`**. Its inclusion is based on explicit links to that exact commit in [COG-J-032](https://github.com/AtA-Systems/trashpanda/wiki/COG-J-032) and [COG-MS-002-Results](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-002-Results), checked at Wiki revision `eb18f4d109d692165a11a1583956ea0953fa29cb`, not on branch recency. No moving branch is an automatic update source. Review any later changes separately.

Compared with `main`, the publication adds 169 paths and changes only `reports/cognition/README.md`. Both versions are in Git; the newer index is displayed here. The [history map](history-map.txt) pairs pre-split software IDs with extracted research IDs. It is the original mapping, not a claim that subsequent research commits have software equivalents. The bundle retains commit metadata and parentage, including the credits to rawkintrevo, Trashpanda automation, Research Assistant and Trevor Grant.

## Path and integrity map

For an original `blob/<publication SHA>/<path>` URL under `docs/` or `reports/`, use `historical/<path>` in this repository. These exports are for browsing; they are not a second editable source. All paths in [SHA256SUMS](SHA256SUMS) are relative to the extracted research root. It covers 520 regular files; the original Git tree also records the symlink and gitlink above.

| Original paths | Study or role | Location |
| --- | --- | --- |
| `docs/experiments/`, `docs/implementation/` | Protocols, amendments and MS1 audit | [45 original files](docs/) |
| `reports/cognition/` | MS1, COG-EXP-001–011, 012/012B, 013 series, 014A–H and MS2 | [228 original files](reports/cognition/), including compressed evidence and the comparison worker log |
| `LICENSE`, `history-map.txt` | Rights and provenance | Same paths here and inside the bundle |
| `scripts/`, `tests/`, `pytest.ini` | 131 runner/support files, 109 test files and discovery configuration | Bundle only, outside current test discovery |
| `.github/`, `.gitignore`, `.gitmodules`, `README.md` | Original workflow, repository metadata and instructions | Bundle only, not installed in the host |

[research.bundle](research.bundle) stores complete reachable research history for just the two listed publication refs. Git bundles preserve the software gitlink, **not** its objects. Keep the full host Git history with this directory for offline use. This avoids copying the old combined software and reports again or grafting research commits into the active branch.

| Object | Digest |
| --- | --- |
| Bundle SHA-256 | `7c871cefc0e1597b57cf3433ccb2336c104fd1f1bfae01fb5488a8aff202efdd` |
| Inventory SHA-256 | `71797a0867f67c2ae9dff436193740dac20f713474dfff148895595b407346a1` |
| Research `main` Git tree | `cf44f22fb725290fc8967c098b122f4320c24058` |
| Research publication Git tree | `7e4ebfe76beff474e0fe678ce27d2f552a03550f` |
| Software Git tree | `8c42b8530434af0f1813b64be68236c02958884f` |

## Keep an isolated copy for inspection

After verification, from the full Trashpanda clone root:

```bash
host=$(pwd -P)
scratch=$(mktemp -d)
GIT_ALLOW_PROTOCOL=file git clone -b research/14a "$host/historical/research.bundle" "$scratch/research"
cd "$scratch/research"
git log --all --format=fuller -1
git diff --stat origin/main HEAD
pin=$(git rev-parse HEAD:upstream)
git init -q upstream
GIT_ALLOW_PROTOCOL=file git -C upstream fetch --no-tags --depth=1 "$host" "$pin"
git -C upstream checkout --detach "$pin"
readlink src                     # upstream/src
sha256sum --quiet -c "$host/historical/SHA256SUMS"
```

To inspect the baseline separately, clone with `-b main` into **another** new directory and repeat the pin setup. The publication inventory is specific to `294ea57`; use `git ls-tree -r origin/main` for baseline object IDs. Do not regenerate manifests or overwrite published outputs.

**Exclusions and rights.** Only published, tracked history reachable from the specified commits is included. No other branch tips, local changes, private panels, credentials, provider storage, model checkpoints or external datasets were collected. Historical references to unavailable inputs do not grant access. The [original Apache-2.0 license](LICENSE) is preserved; it does not confer redistribution rights to third-party data, weights, tokenizers or papers. See [MS2 custody and limitations](reports/cognition/ms2/README.md#reproducibility-and-custody).
