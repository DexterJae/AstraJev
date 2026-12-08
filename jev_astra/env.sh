# Source this in every new shell before running experiments:   source env.sh
# Activates .venv, loads the API keys and selects headless rendering on Linux.
_JEV_ASTRA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
if [ ! -f "$_JEV_ASTRA_ROOT/.venv/bin/activate" ]; then
    echo "No .venv here yet. Run: bash setup.sh" >&2
    return 1 2>/dev/null || exit 1
fi
. "$_JEV_ASTRA_ROOT/.venv/bin/activate"
[ -f "$_JEV_ASTRA_ROOT/.secrets/keys.sh" ] && . "$_JEV_ASTRA_ROOT/.secrets/keys.sh"
# MuJoCo needs an off-screen renderer on a Linux machine without a display.
if [ "$(uname -s)" = "Linux" ] && [ -z "${MUJOCO_GL:-}" ]; then export MUJOCO_GL=egl; fi
cd "$_JEV_ASTRA_ROOT"
