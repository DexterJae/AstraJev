# adaptive-steps

Closed loop for robot manipulation with two models:

- **Jev** (TypeSafe) picks one of 21 motion primitives at every step from the task, the camera images and the robot state.
- **Astra** (a vision-language model) is called only after a failed attempt. It reads the failure record and sets new step sizes (in mm) for the primitives. The task is then retried.

The 21 primitives and the step-by-step loop follow the "step-by-step XYZ" mode of
[embodied-jev](https://github.com/FBddcz/embodied-jev): move ±X/±Y/±Z by a coarse, medium or fine step (18 moves), open gripper, close gripper, hold. There the step sizes are fixed at 40/10/2 mm; here they are the parameter Astra revises.

## Status

- The loop logic, the request formats and the validation are covered by offline tests (`tests/`, 15 tests, no network and no MuJoCo).
- The MuJoCo adapter and live calls to Jev and to a chat model have been run end to end on the `transfer` task.

## Setup

```bash
git clone https://github.com/FBddcz/embodied-jev.git
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ./embodied-jev
pip install -e ./adaptive-steps
```

Keys are read from the environment and never written to logs:

| Variable | Used for | Default |
| --- | --- | --- |
| `TYPESAFE_API_KEY` | Jev | none (required) |
| `TYPESAFE_MODEL` | Jev model name | `jev-latest` |
| `ASTRA_API_KEY` | Astra | none (required) |
| `ASTRA_API_BASE` | OpenAI-compatible base URL | `https://api.openai.com/v1` |
| `ASTRA_MODEL` | Astra model name | `gpt-6-astra` |
| `ASTRA_REASONING_EFFORT` | reasoning effort sent to the reviser model, e.g. `high` | unset (not sent) |

## Run

Offline check (scripted stand-ins for both models, toy world):

```bash
python -m adaptive_steps.run --env toy --selector scripted --reviser rule --output runs/toy
```

Real run (API charges apply):

```bash
python -m adaptive_steps.run --task transfer --seed 7 --cameras both --max-attempts 4 --max-steps 80 --output runs/transfer-seed7
```

Baseline with fixed step sizes and no Astra: add `--reviser none`.

Let a chat model pick the primitive instead of Jev (same state, options and images): add
`--selector chat`. It reads `SELECTOR_MODEL` (default `gpt-6.1-sol`) and
`SELECTOR_REASONING_EFFORT`, and uses the key and base URL of the reviser.

Each run writes `settings.json`, `summary.json`, `usage.json` (calls, tokens, wall time) and one
folder per attempt with every step (`attempt.json`), the before/after camera images and `video.mp4`.

## Videos and the result viewer

Videos are rendered after each MuJoCo run by replaying the logged primitives (no API calls); the
replay is checked against the logged positions. Render or re-render by hand:

```bash
MUJOCO_GL=egl python -m adaptive_steps.video runs/transfer-seed7
```

Browse all runs (results, step tables, images, videos) in a browser:

```bash
python -m adaptive_steps.viewer --runs runs --port 8765
```

The viewer listens on 127.0.0.1. From another computer run
`ssh -N -L 8765:127.0.0.1:8765 <user>@<server>` and open http://localhost:8765.

## How an attempt ends

| Outcome | Condition |
| --- | --- |
| success | the environment's physical success check passes |
| `step_budget_exhausted` | `--max-steps` primitives were used |
| `stalled` | three identical primitives in a row changed nothing |
| `unsafe_contact` | the arm touched the table or an obstacle while executing |
| `selector_error` | Jev was unreachable or chose an option that was not offered |

The outer loop stops on success, after `--max-attempts`, when Astra's answer breaks the
constraints (`0.5 <= fine < medium < coarse <= 60` mm; values are rejected, never clipped),
or when Astra returns the step sizes that just failed.

## Layout

| File | Content |
| --- | --- |
| `primitives.py` | `StepSizes`, the 21 primitives, the option menu |
| `selector.py` | `JevSelector` (System One Choice question, images as assets), `ChatSelector`, `ScriptedSelector` |
| `reviser.py` | `AstraReviser` (chat completions with images), `RuleReviser` |
| `env.py` | `EmbodiedJevEnv` (MuJoCo Panda), `ToyEnv` (offline tests only) |
| `loop.py` | `run_attempt` (inner loop), `run_closed_loop` (outer loop), logging |
| `run.py` | command line |
| `video.py` | attempt videos by deterministic replay |
| `viewer.py` | local web viewer for runs |
