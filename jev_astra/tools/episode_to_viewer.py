"""Show a saved embodied-jev hierarchical episode in the adaptive-steps viewer.

``attempt_record`` turns an episode into the viewer's attempt.json content and
``render_video`` redraws the recorded joint positions as an MP4. Neither makes
a model call or a physics step.

    MUJOCO_GL=egl python tools/episode_to_viewer.py runs_repo/<episode folder> runs/<new run name>
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

FPS, WIDTH, HEIGHT, CAPTION = 25, 768, 576, 44
SIGN = {"positive": "+", "negative": "−"}
KEEP = ("task", "tcp", "gripper", "held", "finger_contacts", "grasp_secured", "support_contact",
        "forbidden_contact", "sim_seconds", "object", "destination")


def label(step):
    action = step["action"]
    moves = [f"{axis.upper()}{SIGN[action['channels'][axis]]}" for axis in "xyz" if action["channels"][axis] in SIGN]
    gripper = action["channels"]["gripper"]
    parts = moves + ([f"gripper {gripper}"] if gripper != "hold" else [])
    return f"{action['subgoal']}: " + (", ".join(parts) if parts else "no motion")


def attempt_record(episode, index=1, step_sizes=None):
    """Return (summary, full attempt.json content) for one episode."""
    history = episode["history"]
    steps = []
    for step in history:
        channels = step["decision"].get("channel_decisions", {})
        latency = step["intent"].get("latency_ms", 0) + step["decision"].get("latency_ms", 0)
        steps.append({
            "step": step["cycle"], "choice": step["action"]["id"], "subgoal": step["action"]["subgoal"], "label": label(step),
            "probability": step["intent"].get("selected_probability"), "confidence": step["intent"].get("provider_confidence"),
            "latency_ms": round(latency, 1), "executed": step["executed"], "rejection": step["rejection"],
            "subgoal_probabilities": step["intent"].get("probabilities"),
            "channel_probabilities": {name: answer.get("probabilities") for name, answer in channels.items()},
            "before": {k: step["before"][k] for k in KEEP if k in step["before"]},
            "after": {k: step["after"][k] for k in KEEP if k in step["after"]},
            "tcp_delta_m": [round(a - b, 6) for a, b in zip(step["after"]["tcp"], step["before"]["tcp"])]})
    if step_sizes is None:
        step_sizes = {"coarse": history[0]["action"]["max_axis_step_mm"] if history else "", "medium": "–", "fine": "–"}
    reason = None if episode["success"] else {"exhausted": "step_budget_exhausted"}.get(episode["status"], episode["status"])
    summary = {"attempt": index, "step_sizes_mm": step_sizes, "success": bool(episode["success"]), "failure_reason": reason,
               "steps_used": len(steps), "detail": "hierarchical mode; probability column = subgoal probability"}
    return summary, {**summary, "final_state": steps[-1]["after"] if steps else {}, "steps": steps}


def render_video(episode, attempt_dir):
    import mujoco
    from imageio_ffmpeg import get_ffmpeg_exe
    from PIL import Image, ImageDraw, ImageFont
    from embodied_jev.physics import ASSETS, build_scene

    history, frames = episode["history"], episode["frames"]
    xml, _, _ = build_scene(episode["task"], episode["seed"], episode["scene_config"])
    if hashlib.sha256(xml.replace(str(ASSETS), "ASSETS").encode()).hexdigest() != episode["scene_hash"]:
        raise RuntimeError("The scene differs from the one the episode was recorded in")
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.global_.offwidth, model.vis.global_.offheight = max(WIDTH, model.vis.global_.offwidth), max(HEIGHT, model.vis.global_.offheight)
    data, renderer, camera = mujoco.MjData(model), mujoco.Renderer(model, width=WIDTH, height=HEIGHT), mujoco.MjvCamera()
    camera.lookat[:] = [.43, 0, .035]
    camera.distance, camera.azimuth, camera.elevation = 1., 180., -65.
    text_font = ImageFont.load_default()
    for path in ("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            text_font = ImageFont.truetype(path, 20)
            break
        except OSError:
            continue
    by_cycle = {step["cycle"]: step for step in history}
    process = subprocess.Popen(
        [get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT + CAPTION}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "20", "-movflags", "+faststart", str(Path(attempt_dir) / "video.mp4")], stdin=subprocess.PIPE)
    count, marks = 0, []

    def write(frame, caption, repeat=1):
        nonlocal count
        data.qpos[:] = frame["qpos"]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera)
        canvas = Image.new("RGB", (WIDTH, HEIGHT + CAPTION), (17, 20, 24))
        canvas.paste(Image.fromarray(renderer.render()), (0, CAPTION))
        ImageDraw.Draw(canvas).text((12, 10), caption, font=text_font, fill=(235, 238, 240))
        for _ in range(repeat):
            process.stdin.write(canvas.tobytes())
            count += 1

    write(frames[0], "Start", repeat=12)
    for frame in frames:
        step = by_cycle.get(frame["cycle"])
        if step is None:
            continue
        if not marks or marks[-1]["step"] != step["cycle"]:
            marks.append({"step": step["cycle"], "start_seconds": round(count / FPS, 2)})
        held = "holding" if frame["observation"]["held"] else "not holding"
        write(frame, f"Step {step['cycle']}/{len(history)}  ·  {label(step)}  ·  {held}")
    write(frames[-1], "Success: block placed, gripper open, hand raised" if episode["success"] else "Not completed", repeat=FPS * 2)
    process.stdin.close()
    if process.wait():
        raise RuntimeError("ffmpeg could not encode the video")
    renderer.close()
    (Path(attempt_dir) / "video.json").write_text(json.dumps(
        {"fps": FPS, "seconds": round(count / FPS, 2), "views": ["free camera"], "steps": marks,
         "replay_matches_log": True, "source": "redrawn from recorded joint positions"}, indent=2) + "\n")
    return count / FPS


def main(source, target):
    source, target = Path(source), Path(target)
    episode = json.loads((source / "episode.json").read_text())
    attempt_dir = target / "attempt_01"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    seconds = render_video(episode, attempt_dir)
    summary, attempt = attempt_record(episode)
    (attempt_dir / "attempt.json").write_text(json.dumps(attempt, indent=2, ensure_ascii=False) + "\n")
    (target / "summary.json").write_text(json.dumps(
        {"success": episode["success"], "stop_reason": "success" if episode["success"] else episode["status"],
         "attempts": [summary], "revisions": []}, indent=2, ensure_ascii=False) + "\n")
    (target / "usage.json").write_text(json.dumps(
        {"wall_seconds": episode["wall_seconds"], "selector_calls": episode["model_calls"],
         "selector_input_tokens": episode["input_tokens"], "selector_output_tokens": episode["output_tokens"]}, indent=2) + "\n")
    (target / "settings.json").write_text(json.dumps(
        {"env": "embodied", "task": episode["task"], "seed": episode["seed"],
         "cameras": "none (simulator coordinates)", "selector": "jev",
         "selector_model": f"{episode['model']} · {episode['policy_version']}", "selector_reasoning_effort": "",
         "reviser": "none", "reviser_model": "none", "reviser_reasoning_effort": "",
         "max_attempts": 1, "max_steps": episode["max_cycles"], "source_episode": str(source)}, indent=2) + "\n")
    print(f"{target}: {len(attempt['steps'])} steps, {seconds:.1f} s video, success={episode['success']}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
