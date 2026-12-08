"""Plain data records shared by the selector, the reviser and the loop."""
from __future__ import annotations

from dataclasses import dataclass, field

from .env import CameraImage
from .primitives import StepSizes


@dataclass
class Decision:
    choice: str
    probabilities: dict = field(default_factory=dict)
    confidence: float | None = None
    latency_ms: float = 0.0


@dataclass
class FailureRecord:
    """Everything Astra receives after a failed attempt."""
    task: str
    reason: str                      # step_budget_exhausted | stalled | unsafe_contact | selector_error
    step_sizes: StepSizes
    steps_used: int
    step_budget: int
    final_state: dict
    primitive_usage: dict            # primitive id -> times selected
    rejected_steps: int
    recent_outcomes: list
    previous_attempts: list          # [{"step_sizes_mm": {...}, "failure_reason": str}, ...]
    before_images: list[CameraImage] = field(default_factory=list)
    after_images: list[CameraImage] = field(default_factory=list)

    def as_text_payload(self):
        from .primitives import MAX_STEP_MM, MIN_STEP_MM
        return {"task": self.task, "failure_reason": self.reason,
                "steps_used": self.steps_used, "step_budget": self.step_budget,
                "current_step_sizes_mm": self.step_sizes.as_dict(),
                "allowed_range_mm": {"min": MIN_STEP_MM, "max": MAX_STEP_MM},
                "final_state": self.final_state, "primitive_usage": self.primitive_usage,
                "rejected_steps": self.rejected_steps, "recent_outcomes": self.recent_outcomes,
                "previous_attempts": self.previous_attempts}


@dataclass
class Revision:
    step_sizes: StepSizes
    diagnosis: str = ""


class SelectorError(RuntimeError):
    """Jev could not be reached or returned an answer outside the offered options."""


class ReviserError(RuntimeError):
    """Astra could not be reached or proposed step sizes that break the constraints."""
