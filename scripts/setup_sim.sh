#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

repo=third_party/sts2-sim
tag=v0.111.0.4
commit=5ca9c4b12be6433eb1a0e6990d039327400ccdc9
speed="$PWD/patches/sts2-sim-speed.patch"
fixes="$PWD/patches/sts2-sim-fixes.patch"
if [[ ! -e "$repo" ]]; then
    taskset -c 0 git clone --depth 1 --branch "$tag" https://github.com/iRyougi/sts2-sim.git "$repo"
fi
actual=$(git -C "$repo" rev-parse HEAD)
if [[ "$actual" != "$commit" ]]; then
    echo "Expected sts2-sim $tag at $commit, found $actual" >&2
    exit 1
fi

dirty_checkout() {
    echo "$repo has local changes outside the supported patches. Leaving it untouched." >&2
    exit 1
}

# Accept exactly clean, the original hooks only, speed, or speed + fixes.
export GIT_OPTIONAL_LOCKS=0
git -C "$repo" diff --cached --quiet || dirty_checkout
untracked=$(git -C "$repo" ls-files --others --exclude-standard)
[[ -z "$untracked" ]] || dirty_checkout
diff_args=(--full-index -U2 --no-ext-diff --no-textconv --no-color --src-prefix=a/ --dst-prefix=b/)
changes=$(git -C "$repo" diff "${diff_args[@]}")
map=src/Sts2Sim.Core/Map/MapPathPruning.cs
models=src/Sts2Sim.Core/Models/ModelDb.cs
hooks=$(awk -v map="a/$map" -v models="a/$models" \
    '/^diff --git / { skip = ($3 == map || $3 == models) } !skip' "$speed")

if [[ -z "$changes" ]]; then
    git -C "$repo" apply "$speed" "$fixes"
elif [[ "$changes" == "$hooks" ]]; then
    git -C "$repo" apply --include="$map" --include="$models" "$speed"
    git -C "$repo" apply "$fixes"
elif [[ "$changes" == "$(cat "$speed")" ]]; then
    git -C "$repo" apply "$fixes"
else
    # Construct the expected combined diff without touching the working tree or index.
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
    combined=$(
        export GIT_INDEX_FILE="$tmp/index"
        git -C "$repo" read-tree HEAD &&
        git -C "$repo" apply --cached "$speed" "$fixes" &&
        git -C "$repo" diff --cached "${diff_args[@]}"
    )
    [[ "$changes" == "$combined" ]] || dirty_checkout
fi

if ! command -v dotnet >/dev/null; then
    export PATH="$HOME/.dotnet:$PATH"
fi
# Keep restore and build outputs for both projects outside the pinned checkout.
taskset -c 0 dotnet build sim/Sts2Bench/Sts2Bench.csproj -c Release \
    --artifacts-path "$PWD/sim/artifacts" -p:NuGetAudit=false \
    -m:1 -p:UseSharedCompilation=false -nodeReuse:false
