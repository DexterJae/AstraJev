#!/usr/bin/env bash
# Verifies the install. Makes no API call and costs nothing.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
. ./env.sh || exit 1
export PYTHONDONTWRITEBYTECODE=1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
FAILED=0
step() {
    local name="$1"; shift
    if "$@" >"$TMP/log" 2>&1; then echo "ok    $name"; else echo "FAIL  $name"; tail -n 15 "$TMP/log" | sed 's/^/      /'; FAILED=1; fi
}

step "adaptive-steps offline tests" python -m pytest -q -p no:cacheprovider adaptive-steps/tests
step "closed loop on the toy world (scripted models)" \
    python -m adaptive_steps.run --env toy --selector scripted --reviser rule --output "$TMP/toy"
step "MuJoCo Panda scene with both cameras" python -c '
from adaptive_steps.env import EmbodiedJevEnv
env = EmbodiedJevEnv(task="transfer", seed=7)
env.reset()
observation = env.observe()
assert len(observation.images) == 2, observation.images
env.close()'
step "tools import embodied-jev" python -c '
import sys; sys.path.insert(0, "tools")
import hier_closed_loop, metaworld_closed_loop, metaworld_primitives, metaworld_subgoals, run_hier_ablation
from embodied_jev import benchmark_hierarchy, evaluation, hierarchical, runtime'
step "video encoder (ffmpeg from imageio-ffmpeg)" python -c '
import subprocess, imageio_ffmpeg
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-version"], check=True, capture_output=True)'
step "Meta-World shelf-place-v3 and drawer-open-v3 (reset, step, render)" .venv-metaworld/bin/python -c '
import sys; sys.path.insert(0, "tools")
import metaworld_worker  # the worker the pipeline starts
import gymnasium as gym, metaworld, numpy as np
for name in ("shelf-place-v3", "drawer-open-v3"):
    env = gym.make("Meta-World/MT1", env_name=name, seed=0, render_mode="rgb_array")
    env.reset(seed=0)
    env.step(np.zeros(4, dtype=np.float32))
    assert env.render().ndim == 3
    env.close()'
cat > "$TMP/manifest.json" <<'JSON'
{"format": "embodied-jev-suite-v1", "name": "check", "backend": "metaworld", "split": "development",
 "cases": [{"id": "shelf-place-v3-0", "task": "shelf-place-v3", "seed": 0}]}
JSON
step "Meta-World episode through the simulator worker (built-in scripted policy)" \
    python tools/metaworld_subgoals.py --manifest "$TMP/manifest.json" --worker-python .venv-metaworld/bin/python \
        --policy scripted --max-steps 200 --output "$TMP/metaworld"

for name in TYPESAFE_API_KEY ASTRA_API_KEY; do
    if [ -n "${!name:-}" ]; then echo "ok    $name is set"; else echo "TODO  $name is empty: edit .secrets/keys.sh"; fi
done
[ "$FAILED" = 0 ] && echo "Install is complete." || { echo "Some checks failed (see above)."; exit 1; }
