#!/bin/sh
# Create the ConBO-LS environment: the benchmark's reference lock (Python 3.12) plus the packages of
# examples/conbo-ls/requirements.txt (including ConBO itself, from git), all installed without
# dependency resolution so that no package of the reference lock changes. Run from the repository root:
#
#   sh examples/conbo-ls/install.sh [VENV_DIR]        # default: .venv-conbo
#
# Set PYTHON to choose the interpreter (default: python3.12).
set -eu

VENV=${1:-.venv-conbo}
PYTHON=${PYTHON:-python3.12}

git submodule update --init examples/conbo-ls/ARCH-Comp-2024-Repeatability
"$PYTHON" -m venv "$VENV"
LOCK=requirements/py312-lock.txt
if [ "$(uname -s)" = Darwin ]; then
    # The lock pins the Linux CPU build torch==X+cpu, which has no macOS wheel: install plain torch==X.
    TORCH_VERSION=$(sed -n 's/^torch==\([^+]*\)+cpu$/\1/p' "$LOCK")
    [ -n "$TORCH_VERSION" ] || { echo "no torch==X+cpu pin found in $LOCK" >&2; exit 1; }
    MAC_LOCK=$(mktemp)
    trap 'rm -f "$MAC_LOCK"' EXIT
    grep -v '^torch==' "$LOCK" > "$MAC_LOCK"
    "$VENV/bin/pip" install -r "$MAC_LOCK" "torch==$TORCH_VERSION"
else
    "$VENV/bin/pip" install -r "$LOCK"
fi
# ConBO, part-x and psy-taliro 1.0.0b9 declare Requires-Python <3.11, which pip enforces even with
# --no-deps; they run on Python 3.12 (README, "Compatibility").
"$VENV/bin/pip" install --no-deps --ignore-requires-python -r examples/conbo-ls/requirements.txt
"$VENV/bin/pip" install --no-deps -e .
"$VENV/bin/python" -c "import sys; sys.path.insert(0, 'examples/conbo-ls'); import adapter, gpr; gpr.load_archcomp_module(); print('ConBO-LS environment ready:', adapter.CONBO_REVISION)"
