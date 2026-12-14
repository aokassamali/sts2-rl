#!/usr/bin/env bash
# Run from WSL. Keep the existing CLI checkout and any previous fixes.
set -euo pipefail
cd "$(dirname "$0")/.."
cli=third_party/sts2-cli
if ! command -v dotnet >/dev/null; then
    export DOTNET_ROOT="$HOME/.dotnet"
    export PATH="$DOTNET_ROOT:$PATH"
fi

for patch_file in "$PWD"/patches/sts2-cli-{cards,potion}.patch; do
    if ! git -C "$cli" apply --reverse --check "$patch_file" 2>/dev/null; then
        git -C "$cli" apply --check "$patch_file"
        git -C "$cli" apply "$patch_file"
    fi
done
dotnet build "$cli/src/Sts2Headless/Sts2Headless.csproj" -c Debug --nologo -v:q

# Reuse the active Python when possible. Never change its installed packages.
device=${STS2_DEVICE:-auto}
if [[ "$device" == auto && -x .venv-sts2/bin/python ]]; then
    exec .venv-sts2/bin/python inspect_hand.py "$@"
fi
if [[ "$device" == cuda ]]; then
    if python3 -c 'import torch, sys; sys.exit(torch.version.cuda is None)' 2>/dev/null; then
        exec python3 inspect_hand.py "$@"
    fi
    if [[ ! -x .venv-sts2/bin/python ]]; then
        uv venv .venv-sts2
    fi
    uv pip install --python .venv-sts2/bin/python --torch-backend=auto torch numpy
    exec .venv-sts2/bin/python inspect_hand.py "$@"
fi
if python3 -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("torch") is None)'; then
    exec python3 inspect_hand.py "$@"
fi
# Keep the small CPU demo available without a multi-GB CUDA download.
exec uv run --no-project --quiet --with torch --with numpy \
    --default-index https://download.pytorch.org/whl/cpu python inspect_hand.py "$@"
