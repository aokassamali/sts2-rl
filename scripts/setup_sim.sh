#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

repo=third_party/sts2-sim
tag=v0.111.0.4
commit=5ca9c4b12be6433eb1a0e6990d039327400ccdc9
patch="$PWD/patches/sts2-sim-speed.patch"
if [[ ! -e "$repo" ]]; then
    taskset -c 0 git clone --depth 1 --branch "$tag" https://github.com/iRyougi/sts2-sim.git "$repo"
fi
actual=$(git -C "$repo" rev-parse HEAD)
if [[ "$actual" != "$commit" ]]; then
    echo "Expected sts2-sim $tag at $commit, found $actual" >&2
    exit 1
fi

dirty_checkout() {
    echo "$repo has local changes outside the supported speed patches. Leaving it untouched." >&2
    exit 1
}

# Accept only the exact unstaged patch, its old hooks-only version, or a clean tree.
export GIT_OPTIONAL_LOCKS=0
git -C "$repo" diff --cached --quiet || dirty_checkout
untracked=$(git -C "$repo" ls-files --others --exclude-standard)
[[ -z "$untracked" ]] || dirty_checkout
changes=$(git -C "$repo" diff --full-index -U2 --no-ext-diff --no-textconv --no-color \
    --src-prefix=a/ --dst-prefix=b/)
map=src/Sts2Sim.Core/Map/MapPathPruning.cs
models=src/Sts2Sim.Core/Models/ModelDb.cs
if [[ -z "$changes" ]]; then
    git -C "$repo" apply "$patch"
elif [[ "$changes" != "$(cat "$patch")" ]]; then
    hooks=$(awk -v map="a/$map" -v models="a/$models" \
        '/^diff --git / { skip = ($3 == map || $3 == models) } !skip' "$patch")
    [[ "$changes" == "$hooks" ]] || dirty_checkout
    git -C "$repo" apply --include="$map" --include="$models" "$patch"
fi

if ! command -v dotnet >/dev/null; then
    export PATH="$HOME/.dotnet:$PATH"
fi
# Keep restore and build outputs for both projects outside the pinned checkout.
taskset -c 0 dotnet build sim/Sts2Bench/Sts2Bench.csproj -c Release \
    --artifacts-path "$PWD/sim/artifacts" -p:NuGetAudit=false \
    -m:1 -p:UseSharedCompilation=false -nodeReuse:false
