#!/usr/bin/env bash
# Build the patched NextSYCL + Inkling-2-Mini + DSpark runtime for Intel Arc Pro B70 (BMG-G31).
# Applies patches 0054-0059 and 0061-0064 onto upstream nextsycl e3f1fd891b7fda6f478a326d913d28893a4e9811
# and verifies the resulting source tree hash (8acdce12676ac705d5fa36da7a89cd76cf2a80d4).
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
out_dir=${1:-"$repo_root/runtime-b70"}
work_src=${NEXTSYCL_SRC_WORK:-"$(mktemp -d "${TMPDIR:-/tmp}/nextsycl-pinkling-XXXXXX")"}
base_commit=e3f1fd891b7fda6f478a326d913d28893a4e9811
expected_tree=8acdce12676ac705d5fa36da7a89cd76cf2a80d4

if [[ ${1:-} == --help ]]; then
    echo "Usage: $0 [OUT_RUNTIME_DIR]"
    echo "Clones maxfridbe/nextsycl @ $base_commit, applies patches/0054..0064, verifies tree $expected_tree,"
    echo "and builds nextsycl + libnextsycl-llm.so + AOT bmg-g31 silo/libnextsycl-inkling2.so."
    exit 0
fi

if [[ ! -d "$work_src/.git" ]]; then
    git clone https://github.com/maxfridbe/nextsycl.git "$work_src"
fi
git -C "$work_src" checkout --detach "$base_commit"

for num in 0054 0055 0056 0057 0058 0059 0061 0062 0063 0064; do
    patch_file=$(ls "$repo_root"/patches/${num}-nextsycl-*.patch)
    echo "Applying $(basename "$patch_file")..."
    git -C "$work_src" apply "$patch_file"
done

actual_tree=$(git -C "$work_src" rev-parse "HEAD^{tree}" 2>/dev/null || true)
# git apply modifies the working tree without committing; hash via write-tree on a temporary index:
idx=$(mktemp)
GIT_INDEX_FILE="$idx" git -C "$work_src" read-tree HEAD
GIT_INDEX_FILE="$idx" git -C "$work_src" add -A
actual_tree=$(GIT_INDEX_FILE="$idx" git -C "$work_src" write-tree)
rm -f "$idx"

if [[ "$actual_tree" != "$expected_tree" ]]; then
    echo "Tree hash mismatch: got $actual_tree, expected $expected_tree" >&2
    exit 1
fi
echo "Verified patched source tree: $actual_tree"

AOT=${AOT:-bmg-g31} "$work_src/build.sh" all

mkdir -p "$out_dir/silo"
cp -f "$work_src/dist/nextsycl" "$out_dir/nextsycl"
cp -f "$work_src/dist/libnextsycl-llm.so" "$out_dir/libnextsycl-llm.so"
cp -f "$work_src/dist/silo/libnextsycl-inkling2.so" "$out_dir/silo/libnextsycl-inkling2.so"
echo "Runtime ready at: $out_dir"
