# jev_astra: closed-loop manipulation with Jev and Astra

Everything needed to run the experiments is in this folder: the pipeline code, the simulator it
builds on, the pinned package versions and a setup script.

| Folder | Content |
| --- | --- |
| `adaptive-steps/` | The closed loop on the MuJoCo Panda tasks (Jev picks one of 21 primitives per step, Astra revises the step sizes after a failed attempt), its tests and the result viewer. Details: `adaptive-steps/README.md` |
| `tools/` | Experiment scripts: hierarchical closed loop, Meta-World closed loops, input ablation, converters for the viewer, task manifests |
| `embodied-jev/` | The simulator and Jev client the pipeline builds on (unmodified copy, see `embodied-jev/VENDORED.md`) |
| `requirements/` | Exact package versions of the two environments the experiments ran with |
| `report/` | Write-up and figure |

## Setup (once)

Needs Linux or macOS, Python 3.11 and about 1 GB of disk. No GPU is needed. On a Linux machine
without a display, MuJoCo renders through EGL (set automatically by `env.sh`).

```bash
git clone https://github.com/DexterJae/AstraJev.git
cd AstraJev/jev_astra
bash setup.sh          # builds .venv and .venv-metaworld here; takes a few minutes
```

If `python3.11` is not on the path: `PYTHON=/path/to/python3.11 bash setup.sh`.

Then put the two API keys into `.secrets/keys.sh` (created by `setup.sh`, ignored by git):

```bash
export TYPESAFE_API_KEY=...   # Jev
export ASTRA_API_KEY=...      # OpenAI-compatible key for Astra and the chat reviser
```

Check the install. This makes no API call:

```bash
bash check.sh
```

The setup was tested on Linux x86_64 with Python 3.11.16. It has not been tested on macOS.

## Run experiments

In every new shell:

```bash
source env.sh          # activates .venv, loads the keys, moves into this folder
```

Each command below calls the paid APIs. `--output` must be a folder that does not exist yet.

```bash
# 21 primitives on the MuJoCo Panda scene; Astra revises the three step sizes
python -m adaptive_steps.run --task transfer --seed 7 --cameras both --max-attempts 4 --max-steps 80 --output runs/transfer-s7

# Hierarchical controller of embodied-jev; a chat model revises the step limits
python tools/hier_closed_loop.py --task transfer --seed 7 --output runs/loop-transfer-s7

# Meta-World, hierarchical subgoals; a chat model revises the largest move per decision
python tools/metaworld_closed_loop.py --task shelf-place-v3 --seed 7 --output runs/loop-shelf-s7 --video

# Meta-World, 21 primitives, with and without step-size revision
python tools/metaworld_primitives.py --task shelf-place-v3 --seed 0 --output runs/prim-shelf-s0 --video
python tools/metaworld_primitives.py --task shelf-place-v3 --seed 0 --reviser none --output runs/prim-shelf-s0-fixed

# Input ablation on the hierarchical trial (what Jev is allowed to read)
python tools/run_hier_ablation.py --inputs sensors --provider jev --control-mode hierarchical \
    --observation privileged --cameras none --task transfer --seed 7 --max-cycles 100 --timeout 600 \
    --output runs_repo/ablation-sensors-s7
```

Every script explains its options at the top of the file and with `--help`.

Browse the results (step tables, images, videos):

```bash
python -m adaptive_steps.viewer --runs runs --port 8765     # then open http://localhost:8765
```

## Models

| Variable | Used by | Default |
| --- | --- | --- |
| `TYPESAFE_MODEL` | Jev | `jev-latest` |
| `ASTRA_MODEL`, `ASTRA_REASONING_EFFORT` | reviser in `adaptive_steps.run` | `gpt-6-astra`, effort not sent |
| `SELECTOR_MODEL`, `SELECTOR_REASONING_EFFORT` | `adaptive_steps.run --selector chat` | `gpt-6.1-sol`, effort not sent |
| `REVISER_MODEL`, `REVISER_REASONING_EFFORT` | reviser in the `tools/` closed loops | `gpt-6.1-sol`, `high` |
| `ASTRA_API_BASE` | all chat-model calls | `https://api.openai.com/v1` |

## Not in the repository

The logs, images and videos of the original runs (`runs/`, `runs_batch/`, `runs_repo/`, about
1.1 GB) are not included. New runs write to these folders, and git ignores them.
