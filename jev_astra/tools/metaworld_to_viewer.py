"""Show a Meta-World trace from ``embodied-jev evaluate`` in the adaptive-steps viewer.

Replays the recorded actions in Meta-World with the same seed (no model call),
checks every replayed hand position against the trace, and writes a viewer run
folder with an MP4. Run with the Meta-World environment's Python:

    MUJOCO_GL=egl .venv-metaworld/bin/python tools/metaworld_to_viewer.py \
        <evaluate output folder> <case id> runs/<new run name> <path to ffmpeg>

With a fifth argument N it writes only ``attempt_NN`` (used by tools/metaworld_closed_loop.py,
which writes the run-level files itself); pass "none" as ffmpeg path to skip the video.
"""
import json
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import metaworld  # noqa: F401
import numpy as np

FPS, SIZE, HOLD = 20, 480, 12
SIGN = {"positive": "+", "negative": "−"}


def label(row):
    if "primitive" in row["decisions"]:                       # 21-primitive runs (tools/metaworld_primitives.py)
        return f"{row['subgoal']['choice']}: {row.get('primitive_label') or row['decisions']['primitive']['choice']}"
    moves = [f"{a.upper()}{SIGN[row['decisions'][a]['choice']]}" for a in "xyz" if row["decisions"][a]["choice"] in SIGN]
    return f"{row['subgoal']['choice']}: " + (", ".join(moves) if moves else "no motion")


def main(source, case_id, target, ffmpeg, attempt=None):
    source, target = Path(source), Path(target)
    index = int(attempt) if attempt else 1
    report = json.loads((source / "summary.json").read_text())
    case = next(c for c in report["manifest"]["cases"] if c["id"] == case_id)
    rows = [json.loads(line) for line in (source / f"{case_id}-trace.jsonl").open()]
    attempt_dir = target / f"attempt_{index:02d}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    if ffmpeg != "none":
        render(case, rows, attempt_dir, ffmpeg)
    write_attempt(source, target, attempt_dir, report, case, case_id, rows, index, run_files=attempt is None)


def render(case, rows, attempt_dir, ffmpeg):
    env = gym.make("Meta-World/MT1", env_name=case["task"], seed=case["seed"], render_mode="rgb_array",
                   camera_name="corner2", width=SIZE, height=SIZE)
    env.reset(seed=case["seed"])
    process = subprocess.Popen([ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
                                "-r", str(FPS), "-i", "-", "-vf", "vflip", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                                "-movflags", "+faststart", str(attempt_dir / "video.mp4")], stdin=subprocess.PIPE)
    count, marks, worst = 0, [], 0.0

    def write(repeat=1):
        nonlocal count
        frame = np.ascontiguousarray(env.render(), dtype=np.uint8).tobytes()
        for _ in range(repeat):
            process.stdin.write(frame)
            count += 1

    write(HOLD)
    for row in rows:
        if row.get("subgoal"):
            marks.append({"step": len(marks) + 1, "start_seconds": round(count / FPS, 2)})
        observation, *_ = env.step(np.asarray(row["action"], dtype=np.float32))
        worst = max(worst, float(np.max(np.abs(np.asarray(observation[:3]) - np.asarray(row["after"]["tcp"])))))
        write()
    write(FPS * 2)
    process.stdin.close()
    if process.wait():
        raise SystemExit("ffmpeg could not encode the video")
    env.close()
    matches = worst < 1e-4
    (attempt_dir / "video.json").write_text(json.dumps(
        {"fps": FPS, "seconds": round(count / FPS, 2), "views": ["corner2"], "steps": marks,
         "replay_matches_log": matches, "largest_replay_difference_m": worst}, indent=2) + "\n")
    print(f"video: {count / FPS:.1f} s, replay matches log={matches}", file=sys.stderr)


def write_attempt(source, target, attempt_dir, report, case, case_id, rows, index, run_files):
    episode = next(e for e in report.get("episodes", report.get("results", [])) if e["id"] == case_id) \
        if any(k in report for k in ("episodes", "results")) else {}
    rows = [row for row in rows if row.get("executed")]
    decisions = [(i, row) for i, row in enumerate(rows) if row.get("subgoal")]
    steps = []
    for number, (position, row) in enumerate(decisions, 1):
        end = decisions[number][0] - 1 if number < len(decisions) else len(rows) - 1
        before, after = row["observation"], rows[end]["after"]
        state = lambda o: {"task": "Open the drawer by pulling its handle.", "tcp": o["tcp"],
                           "gripper": "open" if o["gripper_open_fraction"] > .5 else "closed", "held": False,
                           "object": o["object_slots"][0]["position"], "destination": o["goal"]}
        steps.append({"step": number, "choice": row["subgoal"]["choice"], "subgoal": row["subgoal"]["choice"], "label": label(row),
                      "probability": (row["decisions"]["primitive"] if "primitive" in row["decisions"] else row["subgoal"]).get("selected_probability"), "confidence": None,
                      "latency_ms": round(row["subgoal"].get("latency_ms", 0) + sum(d.get("latency_ms", 0) for d in row["decisions"].values()) / max(1, len(row["decisions"])), 1),
                      "executed": True, "rejection": None, "env_steps": end - position + 1,
                      "before": state(before), "after": state(after),
                      "tcp_delta_m": [round(a - b, 6) for a, b in zip(after["tcp"], before["tcp"])]})
    success = bool(rows and rows[-1]["evaluation"]["success"])
    config = report["configuration"]
    sizes = {"coarse": f"amplitude {config['action_scale']} x {config['action_repeat']} env steps", "medium": "–", "fine": "–"}
    summary = {"attempt": index, "step_sizes_mm": sizes, "success": success,
               "failure_reason": None if success else episode.get("status", "step_limit"), "steps_used": len(steps),
               "detail": f"{len(rows)} environment steps; one row = one Jev decision; probability = subgoal probability"}
    (attempt_dir / "attempt.json").write_text(json.dumps({**summary, "final_state": steps[-1]["after"], "steps": steps}, indent=2) + "\n")
    if not run_files:
        print(json.dumps(summary))
        return
    (target / "summary.json").write_text(json.dumps({"success": success, "stop_reason": "success" if success else "failed",
                                                     "attempts": [summary], "revisions": []}, indent=2) + "\n")
    (target / "usage.json").write_text(json.dumps({"wall_seconds": episode.get("wall_seconds", 0), "selector_calls": 2 * len(steps)}, indent=2) + "\n")
    (target / "settings.json").write_text(json.dumps(
        {"env": "embodied", "task": f"Meta-World {case['task']}", "seed": case["seed"], "cameras": "none (simulator coordinates)",
         "selector": "jev", "selector_model": f"{episode.get('model', 'jev')} · hierarchical", "selector_reasoning_effort": "",
         "reviser": "none", "reviser_model": "none", "reviser_reasoning_effort": "",
         "max_attempts": 1, "max_steps": f"{config['max_steps']} env", "source": str(source)}, indent=2) + "\n")
    print(f"{target}: {len(steps)} decisions, {len(rows)} env steps, success={success}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
