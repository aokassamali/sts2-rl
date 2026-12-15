#!/usr/bin/env bash
# Run from WSL with the same environment used for the hand encoder.
set -euo pipefail
cd "$(dirname "$0")/.."

python_cmd=(python3)
if [[ -x .venv-sts2/bin/python ]]; then
    python_cmd=(.venv-sts2/bin/python)
elif ! python3 -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("torch") is None)'; then
    if [[ ${STS2_DEVICE:-auto} == cuda ]]; then
        echo 'Set up CUDA first with STS2_DEVICE=cuda bash scripts/inspect_hand.sh' >&2
        exit 1
    fi
    python_cmd=(uv run --no-project --quiet --with torch --with numpy
                --default-index https://download.pytorch.org/whl/cpu python)
fi

if [[ ${1:-} == --test ]]; then
    exec "${python_cmd[@]}" -m unittest discover -s tests -p test_enemies.py -v
fi
for arg in "$@"; do
    if [[ "$arg" == --sample || "$arg" == --help || "$arg" == -h ]]; then
        exec "${python_cmd[@]}" inspect_enemies.py "$@"
    fi
done

# Only a live inspection needs to change or build the local headless CLI.
cli=third_party/sts2-cli
patch_file="$PWD/patches/sts2-cli-enemies.patch"
if ! command -v dotnet >/dev/null; then
    export DOTNET_ROOT="$HOME/.dotnet"
    export PATH="$DOTNET_ROOT:$PATH"
fi
if ! git -C "$cli" apply --reverse --check "$patch_file" 2>/dev/null; then
    git -C "$cli" apply --check "$patch_file"
    git -C "$cli" apply "$patch_file"
fi
dotnet build "$cli/src/Sts2Headless/Sts2Headless.csproj" -c Debug --nologo -v:q
exec "${python_cmd[@]}" inspect_enemies.py "$@"
