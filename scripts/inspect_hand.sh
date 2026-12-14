#!/usr/bin/env bash
# Run from WSL. Keep the existing CLI checkout and any previous fixes.
set -euo pipefail
cd "$(dirname "$0")/.."
cli=third_party/sts2-cli
patch_file="$PWD/patches/sts2-cli-cards.patch"
if ! command -v dotnet >/dev/null; then
    export DOTNET_ROOT="$HOME/.dotnet"
    export PATH="$DOTNET_ROOT:$PATH"
fi

if ! git -C "$cli" apply --reverse --check "$patch_file" 2>/dev/null; then
    git -C "$cli" apply --check "$patch_file"
    git -C "$cli" apply "$patch_file"
fi
dotnet build "$cli/src/Sts2Headless/Sts2Headless.csproj" -c Debug --nologo -v:q

if python3 -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("torch") is None)'; then
    exec python3 inspect_hand.py "$@"
fi
# The demo needs no GPU. uv caches a separate CPU install if torch is missing.
exec uv run --no-project --quiet --with torch --with numpy \
    --default-index https://download.pytorch.org/whl/cpu python inspect_hand.py "$@"
