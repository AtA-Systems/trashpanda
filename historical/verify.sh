#!/usr/bin/env bash
# Read only the archive and the host's existing Git history. Never install or fetch online.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$here"
main=c526aa37602e4b22d423c1f8b935046b45647942
release=294ea57bf02eac8c28ed1210bcb13bc440013d0d
pin=f90a4261c8c8f9723967ab5fec7432af5340a151
export GIT_ALLOW_PROTOCOL=file GIT_NO_LAZY_FETCH=1
sha256sum -c <<'EOF'
7c871cefc0e1597b57cf3433ccb2336c104fd1f1bfae01fb5488a8aff202efdd  research.bundle
71797a0867f67c2ae9dff436193740dac20f713474dfff148895595b407346a1  SHA256SUMS
EOF
if ! git -C .. cat-file -e "$pin^{commit}" 2>/dev/null; then
    echo "Missing upstream $pin. Use a full Trashpanda clone (not a shallow checkout or ZIP)." >&2
    exit 1
fi
work=$(mktemp -d /tmp/trashpanda-evidence.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
git init -q --bare "$work/empty"
git -C "$work/empty" bundle verify "$here/research.bundle"
git clone -q --branch research/14a "$here/research.bundle" "$work/research"
cd "$work/research"
git fsck --full --no-progress
test "$(git rev-parse origin/main)" = "$main"
test "$(git rev-parse HEAD)" = "$release"
git merge-base --is-ancestor "$main" HEAD
test "$(git rev-parse HEAD:upstream)" = "$pin"
test "$(readlink src)" = upstream/src
# Compare the full regular-file inventory, not just the subset copied for browsing.
git ls-files -z -- ':!src' ':!upstream' | xargs -0 sha256sum | diff -u "$here/SHA256SUMS" -
for path in docs reports LICENSE history-map.txt; do
    diff -qr --no-dereference "$path" "$here/$path"
done
echo 'Verified both research refs, 520 regular files and the browsable export.'
# Materialize just the pinned software revision, never the host working tree.
git init -q upstream
git -C upstream fetch -q --no-tags --depth=1 "$here/.." "$pin"
git -C upstream checkout -q --detach "$pin"
test "$(git -C upstream rev-parse HEAD)" = "$pin"
test -d src/trashpanda
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
checks=(tests/test_published_evidence.py tests/test_cognition_milestone.py tests/test_ms2_release.py)
case "${1:-}" in
    --roads) checks+=(tests/test_slot_publication.py) ;;
    '') ;;
    *) echo 'Usage: bash historical/verify.sh [--roads]' >&2; exit 2 ;;
esac
python3 -I -B -m pytest -q -p no:cacheprovider --confcutdir=tests "${checks[@]}"
