"""Render one MP4 per attempt by replaying the logged primitives in MuJoCo.

The simulation is deterministic, so replaying the choices stored in
``attempt.json`` reproduces the attempt without calling Jev or Astra again.
Every replayed step is checked against the logged TCP position; a mismatch is
reported in ``video.json`` and on the command line.

    python -m adaptive_steps.video runs/transfer-seed7

Needs embodied-jev, Pillow and imageio-ffmpeg, and MUJOCO_GL=egl on a headless machine.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
from pathlib import Path

from .primitives import StepSizes, build_primitives

FRAME_TICKS = 20                # RobotWorld.motion yields once per 20 simulation ticks
HOLD_FRAMES = 12                # still frames before the first and after the last step
CAPTION_HEIGHT = 44
REPLAY_TOLERANCE_M = 1e-4
CAMERAS = {"none": ["external"], "external": ["external"], "wrist": ["wrist"], "both": ["external", "wrist"]}


def _font(size):
    from PIL import ImageFont
    for path in ("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class _Recorder:
    def __init__(self, world, observer, views, path, fps):
        from imageio_ffmpeg import get_ffmpeg_exe
        self.world, self.observer, self.views = world, observer, views
        self.width, self.height = observer.width * len(views), observer.height + CAPTION_HEIGHT
        self.font, self.frames, self.fps = _font(20), 0, fps
        self.process = subprocess.Popen(
            [get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{self.width}x{self.height}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def frame(self, caption, repeat=1):
        import numpy as np
        from PIL import Image, ImageDraw
        data = copy.copy(self.world.data)
        tiles = [self.observer._executor.submit(self.observer._render, data, view).result(timeout=30).rgb
                 for view in self.views]
        canvas = Image.new("RGB", (self.width, self.height), (17, 20, 24))
        canvas.paste(Image.fromarray(np.concatenate(tiles, axis=1)), (0, CAPTION_HEIGHT))
        ImageDraw.Draw(canvas).text((14, 10), caption, fill=(236, 239, 244), font=self.font)
        raw = canvas.tobytes()
        for _ in range(repeat):
            self.process.stdin.write(raw)
        self.frames += repeat

    @property
    def seconds(self):
        return self.frames / self.fps

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("ffmpeg could not encode the video")


def render_attempt(folder: Path, task, seed, cameras):
    """Replay ``folder/attempt.json`` and write ``video.mp4`` and ``video.json`` next to it."""
    from embodied_jev.perception import ImageObserver
    from embodied_jev.physics import DT, RobotWorld
    attempt = json.loads((folder / "attempt.json").read_text())
    sizes = StepSizes.from_mapping(attempt["step_sizes_mm"])
    views = CAMERAS[cameras]
    world = RobotWorld(task, seed)
    observer = ImageObserver(world, camera_views=views)
    recorder = _Recorder(world, observer, views, folder / "video.mp4", round(1 / (DT * FRAME_TICKS)))
    head = f"Attempt {attempt['attempt']}  |  steps {sizes.coarse_mm:g}/{sizes.medium_mm:g}/{sizes.fine_mm:g} mm"
    marks, worst = [], 0.0
    try:
        recorder.frame(f"{head}  |  start", HOLD_FRAMES)
        for record in attempt["steps"]:
            caption = f"{head}  |  step {record['step']}: {record['label']}"
            marks.append({"step": record["step"], "start_seconds": round(recorder.seconds, 3)})
            if not record["executed"]:
                recorder.frame(caption + "  (rejected)", 8)
                continue
            chosen = next(p for p in build_primitives(record["before"]["tcp"], sizes) if p.id == record["choice"])
            for _ in world.motion(chosen.target, chosen.gripper, chosen.seconds, emit=False):
                recorder.frame(caption)
            worst = max(worst, math.dist(world.observe()["tcp"], record["after"]["tcp"]))
        outcome = "success" if attempt["success"] else f"failed: {attempt['failure_reason']}"
        recorder.frame(f"{head}  |  {outcome}", HOLD_FRAMES)
    finally:
        try:
            recorder.close()
        finally:
            observer.close()
    info = {"fps": recorder.fps, "seconds": round(recorder.seconds, 3), "views": views, "steps": marks,
            "replay_max_tcp_error_m": round(worst, 6), "replay_matches_log": worst <= REPLAY_TOLERANCE_M}
    (folder / "video.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def render_run(run_dir, force=False):
    """Render every attempt of a run that has no video yet. Returns {attempt folder name: info}."""
    run_dir = Path(run_dir)
    settings = json.loads((run_dir / "settings.json").read_text())
    if settings.get("env") != "embodied":
        raise ValueError("Videos need a run on the MuJoCo environment (--env embodied)")
    done = {}
    for folder in sorted(run_dir.glob("attempt_*")):
        if (folder / "attempt.json").exists() and (force or not (folder / "video.mp4").exists()):
            done[folder.name] = render_attempt(folder, settings["task"], settings["seed"], settings["cameras"])
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="run directories written by adaptive_steps.run")
    parser.add_argument("--force", action="store_true", help="render again even if video.mp4 exists")
    args = parser.parse_args(argv)
    mismatch = False
    for run in args.runs:
        for name, info in render_run(run, args.force).items():
            ok = info["replay_matches_log"]
            mismatch |= not ok
            print(f"{run}/{name}/video.mp4  {info['seconds']:.1f} s  "
                  + ("replay matches the log" if ok else
                     f"REPLAY DIFFERS from the log by {info['replay_max_tcp_error_m'] * 1000:.2f} mm"))
    return 1 if mismatch else 0


if __name__ == "__main__":
    raise SystemExit(main())
