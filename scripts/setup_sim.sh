#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

repo=third_party/sts2-sim
tag=v0.111.0.4
commit=5ca9c4b12be6433eb1a0e6990d039327400ccdc9
patch="$PWD/patches/sts2-sim-hook-dispatch.patch"
if [[ ! -e "$repo" ]]; then
    taskset -c 0 git clone --depth 1 --branch "$tag" https://github.com/iRyougi/sts2-sim.git "$repo"
fi
actual=$(git -C "$repo" rev-parse HEAD)
if [[ "$actual" != "$commit" ]]; then
    echo "Expected sts2-sim $tag at $commit, found $actual" >&2
    exit 1
fi

dirty_checkout() {
    echo "$repo has local changes other than the exact hook dispatch patch. Leaving it untouched." >&2
    exit 1
}

# The patch only edits tracked files. Accept a clean tree or that exact unstaged diff.
export GIT_OPTIONAL_LOCKS=0
git -C "$repo" diff --cached --quiet || dirty_checkout
untracked=$(git -C "$repo" ls-files --others --exclude-standard)
[[ -z "$untracked" ]] || dirty_checkout
if git -C "$repo" diff --quiet; then
    git -C "$repo" apply "$patch"
elif ! git -C "$repo" diff --full-index -U2 --no-ext-diff --no-textconv --no-color \
        --src-prefix=a/ --dst-prefix=b/ | cmp -s - "$patch"; then
    dirty_checkout
fi

if ! command -v dotnet >/dev/null; then
    export PATH="$HOME/.dotnet:$PATH"
fi
# Keep restore and build outputs for both projects outside the pinned checkout.
taskset -c 0 dotnet build sim/Sts2Bench/Sts2Bench.csproj -c Release \
    --artifacts-path "$PWD/sim/artifacts" -p:NuGetAudit=false \
    -m:1 -p:UseSharedCompilation=false -nodeReuse:false
