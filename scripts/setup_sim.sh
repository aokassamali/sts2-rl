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

# Only upgrade known patches on the pinned commit.
export GIT_OPTIONAL_LOCKS=0
git -C "$repo" diff --cached --quiet || dirty_checkout
untracked=$(git -C "$repo" ls-files --others --exclude-standard)
[[ -z "$untracked" ]] || dirty_checkout
diff_args=(--full-index -U2 --no-ext-diff --no-textconv --no-color --src-prefix=a/ --dst-prefix=b/)
changes=$(git -C "$repo" -c diff.suppressBlankEmpty=true diff "${diff_args[@]}")
if [[ -z "$changes" ]]; then
    git -C "$repo" apply "$speed" "$fixes"
elif [[ "$changes" == "$(cat "$speed")" ]]; then
    git -C "$repo" apply "$fixes"
else
    # Build the target in a disposable index, leaving the real index alone.
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
    (
        export GIT_INDEX_FILE="$tmp/index"
        git -C "$repo" read-tree HEAD
        git -C "$repo" apply --cached "$speed" "$fixes"
        if ! git -C "$repo" diff --quiet; then
            # Exact full-index diffs of earlier versions, in order:
            # original hooks, speed, speed + fixes, pre-regent-04, pre-three-act fixes, pre-A10 audit.
            case $(printf '%s\n' "$changes" | git -C "$repo" hash-object --stdin) in
                311fc894aaf315891ac8bf07f0cdc136b8a54e66|\
                d980de4c9a215ab7b335150a8ae5bbd5b2a8d6aa|\
                c0e20263e30aec29d05be8b2658de92c8f783fcf|\
                a70a62f89f04b1e80542b1b0e1a8ef4cff11281b|\
                838c1c755b8886ae259ff1ad2d34a2a6f26fdde4|\
                18cc3555f4d90047b57e1b887ea1935ed6a1fdf8)
                    git -C "$repo" diff -R "${diff_args[@]}" | git -C "$repo" apply - ;;
                *) dirty_checkout ;;
            esac
        fi
    )
fi

if ! command -v dotnet >/dev/null; then
    export PATH="$HOME/.dotnet:$PATH"
fi
# Keep restore and build outputs for both projects outside the pinned checkout.
taskset -c 0 dotnet build sim/Sts2Bench/Sts2Bench.csproj -c Release \
    --artifacts-path "$PWD/sim/artifacts" -p:NuGetAudit=false \
    -m:1 -p:UseSharedCompilation=false -nodeReuse:false
