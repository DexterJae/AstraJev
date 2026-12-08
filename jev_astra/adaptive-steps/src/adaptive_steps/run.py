"""Command line entry point.

Offline check of the loop logic (no network, no MuJoCo):
    python -m adaptive_steps.run --env toy --selector scripted --reviser rule --output runs/toy

Real run (needs embodied-jev installed, TYPESAFE_API_KEY and ASTRA_API_KEY; incurs API charges):
    python -m adaptive_steps.run --task transfer --seed 7 --output runs/transfer-seed7
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .env import EmbodiedJevEnv, ToyEnv
from .loop import run_closed_loop
from .primitives import DEFAULT_STEP_SIZES, StepSizes
from .reviser import AstraReviser, RuleReviser
from .selector import ChatSelector, JevSelector, ScriptedSelector

CAMERAS = {"none": [], "external": ["external"], "wrist": ["wrist"], "both": ["external", "wrist"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="new directory for logs and images")
    parser.add_argument("--env", choices=["embodied", "toy"], default="embodied")
    parser.add_argument("--task", choices=["transfer", "stack", "barrier"], default="transfer")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cameras", choices=list(CAMERAS), default="both")
    parser.add_argument("--selector", choices=["jev", "chat", "scripted"], default="jev",
                        help="'chat' lets a chat model (SELECTOR_MODEL, default gpt-6.1-sol) pick the primitive")
    parser.add_argument("--reviser", choices=["astra", "rule", "none"], default="astra",
                        help="'none' runs one attempt with fixed step sizes (baseline)")
    parser.add_argument("--step-sizes", type=float, nargs=3, metavar=("COARSE", "MEDIUM", "FINE"),
                        default=DEFAULT_STEP_SIZES.as_list(), help="initial step sizes in mm")
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=80, help="primitive budget per attempt")
    parser.add_argument("--no-video", action="store_true", help="do not render attempt videos after the run")
    parser.add_argument("--no-preview", action="store_true", help="skip the simulated safety rehearsal")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    if args.selector == "scripted" and args.env != "toy":
        parser.error("The scripted selector only works with --env toy")
    try:
        initial = StepSizes(*args.step_sizes)
    except ValueError as exc:
        parser.error(str(exc))

    env = ToyEnv() if args.env == "toy" else EmbodiedJevEnv(
        args.task, args.seed, CAMERAS[args.cameras], preview=not args.no_preview)
    selector = {"scripted": ScriptedSelector, "jev": JevSelector, "chat": ChatSelector}[args.selector]()
    reviser = {"astra": AstraReviser, "rule": RuleReviser, "none": lambda: None}[args.reviser]()
    if args.selector == "jev" and not selector.api_key:
        parser.error("Set TYPESAFE_API_KEY for the Jev selector")
    if args.selector == "chat" and not selector.api_key:
        parser.error("Set ASTRA_API_KEY for the chat selector")
    if args.reviser == "astra" and not reviser.api_key:
        parser.error("Set ASTRA_API_KEY for the Astra reviser")

    args.output.mkdir(parents=True)
    (args.output / "settings.json").write_text(json.dumps(
        {**{k: v for k, v in vars(args).items() if k != "output"},
         "selector_model": getattr(selector, "model", "scripted"),
         "selector_reasoning_effort": getattr(selector, "reasoning_effort", ""),
         "reviser_model": getattr(reviser, "model", args.reviser),
         "reviser_reasoning_effort": getattr(reviser, "reasoning_effort", "")}, indent=2) + "\n")
    started = time.perf_counter()
    result = run_closed_loop(env, selector, reviser, initial_step_sizes=initial,
                             max_attempts=args.max_attempts, max_steps=args.max_steps, log_dir=args.output)
    usage = {"wall_seconds": round(time.perf_counter() - started, 1)}
    for role, model in (("selector", selector), ("reviser", reviser)):
        for name in ("calls", "input_tokens", "output_tokens"):
            if hasattr(model, name):
                usage[f"{role}_{name}"] = getattr(model, name)
    (args.output / "usage.json").write_text(json.dumps(usage, indent=2) + "\n")
    print(json.dumps({**result.summary(), "usage": usage}, indent=2, ensure_ascii=False))
    if args.env == "embodied" and not args.no_video:
        try:
            from .video import render_run
            for name, info in render_run(args.output).items():
                note = "" if info["replay_matches_log"] else "  (replay differs from the log)"
                print(f"video: {args.output / name / 'video.mp4'}{note}")
        except Exception as exc:  # a missing encoder must not turn a finished run into a failure
            print(f"video: not rendered ({type(exc).__name__}: {exc})")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
