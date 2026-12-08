#!/usr/bin/env bash
# One-time setup. Builds the two Python environments of the pipeline inside this folder:
#   .venv            adaptive-steps + embodied-jev (MuJoCo Panda tasks, Jev and Astra calls)
#   .venv-metaworld  Meta-World simulator worker
# Package versions are the ones the original experiments ran with (requirements/*.lock.txt).
#
#   bash setup.sh                 # uses python3.11
#   PYTHON=/path/to/python3.11 bash setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

find_python() {
    if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
    if command -v python3.11 >/dev/null 2>&1; then command -v python3.11; return; fi
    if command -v uv >/dev/null 2>&1; then
        uv python install 3.11 >/dev/null 2>&1 || true
        uv python find 3.11 2>/dev/null && return
    fi
    return 1
}

PY="$(find_python)" || {
    echo "Python 3.11 was not found." >&2
    echo "Install it (for example: conda create -n py311 python=3.11) and run:" >&2
    echo "    PYTHON=/path/to/python3.11 bash setup.sh" >&2
    exit 1
}
VERSION="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "$VERSION" != "3.11" ]; then
    echo "Need Python 3.11 (the pinned packages were resolved for it); $PY is $VERSION." >&2
    exit 1
fi
echo "Using $PY ($("$PY" --version))"

echo "[1/3] .venv"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -c requirements/main.lock.txt \
    -e './embodied-jev[test,video]' -e './adaptive-steps[test,video]'

echo "[2/3] .venv-metaworld"
[ -x .venv-metaworld/bin/python ] || "$PY" -m venv .venv-metaworld
.venv-metaworld/bin/python -m pip install -q --upgrade pip
.venv-metaworld/bin/python -m pip install -q -r requirements/metaworld.lock.txt

echo "[3/3] key file"
if [ ! -e .secrets/keys.sh ]; then
    mkdir -p .secrets && chmod 700 .secrets
    cp keys.example.sh .secrets/keys.sh && chmod 600 .secrets/keys.sh
    echo "Created .secrets/keys.sh. Put your two API keys in it (git ignores this file)."
else
    echo ".secrets/keys.sh already exists, left as it is."
fi

echo
echo "Done. Next:"
echo "    bash check.sh        # verify the install (no API calls)"
echo "    source env.sh        # in every new shell, before running experiments"
