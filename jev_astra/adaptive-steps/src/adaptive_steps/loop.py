"""The two nested loops.

Inner loop (``run_attempt``): observe, let the selector pick one of the 21
primitives, execute it, observe again, until success or failure.
Outer loop (``run_closed_loop``): after a failed attempt, hand the failure
record to the reviser, rebuild the primitive set with its step sizes, retry.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .env import UnsafeContact
from .primitives import DEFAULT_STEP_SIZES, StepSizes, build_primitives, menu
from .records import FailureRecord, ReviserError, SelectorError

GOAL_CONDITIONS = {"object": "resting stably in or on the requested destination",
                   "gripper": "open and no longer holding the object",
                   "final_tcp_z_min_m": 0.17}
STALL_WINDOW = 3            # identical consecutive primitives with no effect end the attempt
STALL_MOVEMENT_M = 1e-4
_CONTACT_KEYS = ("gripper", "held", "finger_contacts", "support_contact")


@dataclass
class AttemptResult:
    index: int
    step_sizes: StepSizes
    success: bool
    failure_reason: str | None
    steps: list = field(default_factory=list)
    before_images: list = field(default_factory=list)
    after_images: list = field(default_factory=list)
    final_state: dict = field(default_factory=dict)
    detail: str = ""

    def summary(self):
        return {"attempt": self.index, "step_sizes_mm": self.step_sizes.as_dict(), "success": self.success,
                "failure_reason": self.failure_reason, "steps_used": len(self.steps), "detail": self.detail}


@dataclass
class LoopResult:
    success: bool
    attempts: list
    revisions: list            # one entry per failed attempt that was followed by a revision request
    stop_reason: str           # success | max_attempts | reviser_error | unchanged_step_sizes | no_reviser

    def summary(self):
        return {"success": self.success, "stop_reason": self.stop_reason,
                "attempts": [a.summary() for a in self.attempts], "revisions": self.revisions}


def selector_state(observation_state, history, step_sizes, primitives):
    """The JSON state the selector sees: sensors, the current menu and the last six outcomes."""
    return {"observation": observation_state,
            "goal_conditions": GOAL_CONDITIONS,
            "step_sizes_mm": step_sizes.as_dict(),
            "offered_moves_m": {p.id: p.delta_m for p in primitives if p.admitted and any(p.delta_m)},
            "recent_outcomes": [_outcome(record) for record in history[-6:]]}


def _outcome(record):
    result = {"step": record["step"], "option": record["choice"], "executed": record["executed"],
              "tcp_delta_m": record["tcp_delta_m"], "gripper_after": record["after"].get("gripper"),
              "held_after": record["after"].get("held")}
    if record["rejection"]:
        result["rejection"] = record["rejection"]
    return result


def _stalled(history):
    if len(history) < STALL_WINDOW:
        return False
    recent = history[-STALL_WINDOW:]
    if len({record["choice"] for record in recent}) != 1:
        return False
    for record in recent:
        if math.hypot(*record["tcp_delta_m"]) >= STALL_MOVEMENT_M:
            return False
        if any(record["before"].get(k) != record["after"].get(k) for k in _CONTACT_KEYS):
            return False
    return True


def run_attempt(env, selector, step_sizes: StepSizes, *, max_steps=80, index=0) -> AttemptResult:
    env.reset()
    observation = env.observe()
    result = AttemptResult(index, step_sizes, False, None, before_images=list(observation.images))
    history = result.steps
    try:
        for step in range(1, max_steps + 1):
            primitives = build_primitives(observation.state["tcp"], step_sizes)
            options = menu(primitives)
            state = selector_state(observation.state, history, step_sizes, primitives)
            decision = selector.select(state, options, observation.images)
            chosen = next(p for p in primitives if p.id == decision.choice)
            executed = env.execute(chosen)
            after = env.observe()
            history.append({
                "step": step, "choice": chosen.id, "label": chosen.label,
                "probability": decision.probabilities.get(chosen.id), "confidence": decision.confidence,
                "latency_ms": round(decision.latency_ms, 1),
                "executed": executed.executed, "rejection": executed.rejection,
                "before": observation.state, "after": after.state,
                "tcp_delta_m": [round(a - b, 6) for a, b in zip(after.state["tcp"], observation.state["tcp"])]})
            observation = after
            if env.success():
                result.success = True
                break
            if _stalled(history):
                result.failure_reason = "stalled"
                result.detail = f"{STALL_WINDOW} identical primitives in a row had no effect"
                break
        else:
            result.failure_reason = "step_budget_exhausted"
    except SelectorError as exc:
        result.failure_reason, result.detail = "selector_error", str(exc)
    except UnsafeContact as exc:
        result.failure_reason, result.detail = "unsafe_contact", str(exc)
        observation = env.observe()
    result.after_images = list(observation.images)
    result.final_state = observation.state
    return result


def failure_record(attempt: AttemptResult, max_steps, previous_attempts) -> FailureRecord:
    usage = Counter(record["choice"] for record in attempt.steps)
    return FailureRecord(
        task=str(attempt.final_state.get("task", "")), reason=attempt.failure_reason,
        step_sizes=attempt.step_sizes, steps_used=len(attempt.steps), step_budget=max_steps,
        final_state=attempt.final_state, primitive_usage=dict(usage.most_common()),
        rejected_steps=sum(not record["executed"] for record in attempt.steps),
        recent_outcomes=[_outcome(record) for record in attempt.steps[-12:]],
        previous_attempts=previous_attempts,
        before_images=attempt.before_images, after_images=attempt.after_images)


def run_closed_loop(env, selector, reviser=None, *, initial_step_sizes: StepSizes = DEFAULT_STEP_SIZES,
                    max_attempts=4, max_steps=80, log_dir=None) -> LoopResult:
    """Retry the task up to ``max_attempts`` times, revising the step sizes after each failure.

    With ``reviser=None`` the loop runs a single attempt with fixed step sizes
    (the baseline without Astra).
    """
    if max_attempts < 1 or max_steps < 1:
        raise ValueError("max_attempts and max_steps must be at least 1")
    log_dir = Path(log_dir) if log_dir else None
    step_sizes, attempts, revisions, tried = initial_step_sizes, [], [], []
    stop_reason = "max_attempts"
    try:
        for index in range(1, max_attempts + 1):
            attempt = run_attempt(env, selector, step_sizes, max_steps=max_steps, index=index)
            attempts.append(attempt)
            _write_attempt(log_dir, attempt)
            if attempt.success:
                stop_reason = "success"
                break
            if reviser is None:
                stop_reason = "no_reviser"
                break
            if index == max_attempts:
                break
            record = failure_record(attempt, max_steps, list(tried))
            tried.append({"step_sizes_mm": step_sizes.as_dict(), "failure_reason": attempt.failure_reason})
            entry = {"after_attempt": index, "previous_step_sizes_mm": step_sizes.as_dict()}
            revisions.append(entry)
            try:
                revision = reviser.revise(record)
            except ReviserError as exc:
                entry["error"] = str(exc)
                stop_reason = "reviser_error"
                break
            entry.update(step_sizes_mm=revision.step_sizes.as_dict(), diagnosis=revision.diagnosis)
            if revision.step_sizes == step_sizes:
                stop_reason = "unchanged_step_sizes"
                break
            step_sizes = revision.step_sizes
    finally:
        env.close()
    result = LoopResult(bool(attempts and attempts[-1].success), attempts, revisions, stop_reason)
    if log_dir:
        (log_dir / "summary.json").write_text(json.dumps(result.summary(), indent=2, ensure_ascii=False) + "\n")
    return result


def _write_attempt(log_dir, attempt: AttemptResult):
    if not log_dir:
        return
    folder = log_dir / f"attempt_{attempt.index:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "attempt.json").write_text(json.dumps(
        {**attempt.summary(), "final_state": attempt.final_state, "steps": attempt.steps},
        indent=2, ensure_ascii=False) + "\n")
    for moment, images in (("before", attempt.before_images), ("after", attempt.after_images)):
        for image in images:
            (folder / f"{moment}_{image.view}.png").write_bytes(image.png)
