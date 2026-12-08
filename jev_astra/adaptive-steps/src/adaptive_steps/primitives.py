"""The 21-option primitive set and its three adjustable step sizes.

The layout follows the step-by-step XYZ mode of embodied-jev
(``incremental_candidates``): 18 Cartesian moves (three axes, two directions,
three step sizes) plus gripper open, gripper close and hold. The only change is
that the three step sizes are a parameter instead of the constants 40/10/2 mm.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# Workspace box of the embodied-jev Panda scene, in metres (world frame).
WORKSPACE_LOW = (0.20, -0.32, 0.020)
WORKSPACE_HIGH = (0.65, 0.34, 0.42)

# Limits for any step size Astra may propose, in millimetres.
MIN_STEP_MM = 0.5
MAX_STEP_MM = 60.0

SIZE_NAMES = ("coarse", "medium", "fine")
MOVE_SECONDS, GRIPPER_SECONDS, HOLD_SECONDS = 0.45, 0.65, 0.3


@dataclass(frozen=True)
class StepSizes:
    """Three step sizes in millimetres, strictly ordered coarse > medium > fine."""
    coarse_mm: float
    medium_mm: float
    fine_mm: float

    def __post_init__(self):
        values = self.as_list()
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Step sizes must be finite numbers")
        if not MIN_STEP_MM <= self.fine_mm < self.medium_mm < self.coarse_mm <= MAX_STEP_MM:
            raise ValueError(
                f"Step sizes must satisfy {MIN_STEP_MM} <= fine < medium < coarse <= {MAX_STEP_MM} mm, "
                f"got coarse={self.coarse_mm}, medium={self.medium_mm}, fine={self.fine_mm}")

    def as_list(self):
        return [self.coarse_mm, self.medium_mm, self.fine_mm]

    def as_dict(self):
        return dict(zip(SIZE_NAMES, self.as_list()))

    @classmethod
    def from_mapping(cls, value):
        if not isinstance(value, dict) or set(value) != set(SIZE_NAMES):
            raise ValueError("Step sizes need exactly the keys coarse, medium and fine")
        return cls(*(value[name] for name in SIZE_NAMES))


DEFAULT_STEP_SIZES = StepSizes(40.0, 10.0, 2.0)


@dataclass
class Primitive:
    id: str
    label: str
    target: list[float]          # absolute TCP target in metres
    delta_m: list[float]         # commanded TCP displacement in metres
    gripper: str | None          # "open", "close" or None (unchanged)
    seconds: float
    admitted: bool = True
    rejection: str | None = None

    def serialise(self):
        return asdict(self)


def build_primitives(tcp, step_sizes: StepSizes):
    """Return all 21 primitives for the measured TCP position.

    A move whose target leaves the workspace stays in the list, marked as not
    admitted. It is never clipped or shortened, so the menu Jev sees always
    means exactly what it says.
    """
    point = [float(v) for v in tcp]
    if len(point) != 3 or not all(math.isfinite(v) for v in point):
        raise ValueError("TCP must contain three finite coordinates")
    result = []
    for axis, name in enumerate("xyz"):
        for sign, direction in ((1, "pos"), (-1, "neg")):
            for size_name, millimetres in zip(SIZE_NAMES, step_sizes.as_list()):
                delta = [0.0, 0.0, 0.0]
                delta[axis] = sign * millimetres / 1000.0
                target = [p + d for p, d in zip(point, delta)]
                result.append(Primitive(
                    f"{name}_{direction}_{size_name}",
                    f"Move {'+' if sign > 0 else '-'}{name.upper()} by {millimetres:g} mm",
                    target, delta, None, MOVE_SECONDS))
    zero = [0.0, 0.0, 0.0]
    result.extend([
        Primitive("open", "Open the gripper", list(point), zero, "open", GRIPPER_SECONDS),
        Primitive("close", "Close the gripper", list(point), zero, "close", GRIPPER_SECONDS),
        Primitive("hold", "Hold the current pose", list(point), zero, None, HOLD_SECONDS),
    ])
    for option in result:
        if any(t < low or t > high for t, low, high in zip(option.target, WORKSPACE_LOW, WORKSPACE_HIGH)):
            option.admitted = False
            option.rejection = "Target outside workspace; the step was not clipped"
    return result


def menu(primitives):
    """Option id -> description, for the admitted primitives only."""
    return {option.id: option.label + "." for option in primitives if option.admitted}
