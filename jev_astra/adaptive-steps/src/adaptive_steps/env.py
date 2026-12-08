"""Environments the loop can drive.

``EmbodiedJevEnv`` wraps the MuJoCo Panda scene of embodied-jev.
``ToyEnv`` is a dependency-free point-gripper world for offline tests of the
loop logic. It is not a physics simulation and produces no research results.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

from .primitives import WORKSPACE_HIGH, WORKSPACE_LOW, Primitive


class UnsafeContact(RuntimeError):
    """The executed motion touched the table or an obstacle; the attempt must stop."""


@dataclass
class CameraImage:
    view: str            # "external" or "wrist"
    png: bytes
    capture_id: str = ""


@dataclass
class Observation:
    state: dict                              # JSON-serialisable sensor state; must contain "tcp" and "task"
    images: list[CameraImage] = field(default_factory=list)


@dataclass
class ExecutionResult:
    executed: bool
    rejection: str | None = None


# Sensor fields passed on from an embodied-jev observation. Object and
# destination coordinates appear only in privileged (no-camera) mode.
_SENSOR_KEYS = ("task", "tcp", "gripper", "held", "finger_contacts", "grasp_secured",
                "support_contact", "forbidden_contact", "sim_seconds", "object", "destination")


class EmbodiedJevEnv:
    """MuJoCo Franka Panda tasks from embodied-jev (transfer, stack, barrier).

    cameras: any of "external" and "wrist". With cameras the observation holds
    RGB images and no object coordinates (the repository's direct-image mode).
    With no cameras it holds the simulator's object and destination coordinates.
    preview: rehearse each selected primitive on a copy of the simulation and
    reject it if the arm would touch the table or an obstacle.
    """

    def __init__(self, task="transfer", seed=0, cameras=("external", "wrist"), preview=True):
        self.task, self.seed, self.cameras, self.preview = task, seed, list(cameras), preview
        self.world = None
        self.observer = None

    def reset(self):
        from embodied_jev.physics import RobotWorld
        self.close()
        self.world = RobotWorld(self.task, self.seed)
        if self.cameras:
            from embodied_jev.perception import ImageObserver
            self.observer = ImageObserver(self.world, camera_views=self.cameras)

    def observe(self):
        raw = self.observer.observe() if self.observer else self.world.observe()
        state = {key: copy.deepcopy(raw[key]) for key in _SENSOR_KEYS if key in raw}
        images = []
        if self.observer:
            capture = self.observer.camera_snapshot()
            views = capture.get("views", {"external": capture})
            capture_id = str(capture["metadata"]["capture_id"])
            images = [CameraImage(view, views[view]["rgb"], capture_id) for view in self.cameras]
        return Observation(state, images)

    def execute(self, primitive: Primitive):
        if not primitive.admitted:
            return ExecutionResult(False, primitive.rejection)
        try:
            shadow = self.world.clone()
            if self.preview:
                contacts = shadow.unsafe_contacts
                for _ in shadow.motion(primitive.target, primitive.gripper, primitive.seconds, emit=False):
                    pass
                if shadow.unsafe_contacts > contacts:
                    return ExecutionResult(False, "Rehearsal touched the table or an obstacle")
            else:
                _, error = shadow.solve_ik(primitive.target)
                if error > 0.004:
                    return ExecutionResult(False, "Target is not reachable")
        except (ValueError, RuntimeError):
            return ExecutionResult(False, "The primitive failed the feasibility check")
        contacts = self.world.unsafe_contacts
        for _ in self.world.motion(primitive.target, primitive.gripper, primitive.seconds, emit=False):
            pass
        if self.world.unsafe_contacts > contacts:
            raise UnsafeContact("The arm touched the table or an obstacle during execution")
        return ExecutionResult(True)

    def success(self):
        return bool(self.world.success())

    def close(self):
        if self.observer:
            self.observer.close()
        self.observer = None


class ToyEnv:
    """Point gripper, one cube, one destination. For offline tests only.

    The gripper grasps the cube only if it is aligned within ``grasp_tolerance``
    in X and Y, so a too-coarse fine step makes the grasp impossible.
    """

    def __init__(self, cube=(0.507, 0.10, 0.026), destination=(0.45, -0.14, 0.026),
                 start=(0.38, -0.08, 0.22), grasp_tolerance=0.0006):
        self._cube0, self._destination, self._start = list(cube), list(destination), list(start)
        self.grasp_tolerance = grasp_tolerance
        self.reset()

    def reset(self):
        self.tcp, self.cube = list(self._start), list(self._cube0)
        self.closed = self.held = self.placed = False

    def observe(self):
        return Observation({
            "task": "Put the cube on the destination, open the gripper and move up.",
            "tcp": [round(v, 6) for v in self.tcp], "gripper": "closed" if self.closed else "open",
            "held": self.held, "support_contact": self.placed,
            "object": [round(v, 6) for v in self.cube], "destination": list(self._destination)})

    def execute(self, primitive: Primitive):
        if not primitive.admitted:
            return ExecutionResult(False, primitive.rejection)
        if any(t < low or t > high for t, low, high in zip(primitive.target, WORKSPACE_LOW, WORKSPACE_HIGH)):
            return ExecutionResult(False, "Target outside workspace")
        offset = [c - t for c, t in zip(self.cube, self.tcp)]
        self.tcp = list(primitive.target)
        if self.held:
            self.cube = [t + o for t, o in zip(self.tcp, offset)]
        if primitive.gripper == "close":
            self.closed = True
            aligned = all(abs(self.tcp[i] - self.cube[i]) <= self.grasp_tolerance + 1e-9 for i in (0, 1))
            self.held = aligned and abs(self.tcp[2] - self.cube[2]) <= 0.003 + 1e-9
            if self.held:
                self.placed = False
        elif primitive.gripper == "open":
            if self.held:
                near = math.dist(self.cube[:2], self._destination[:2]) < 0.025
                low = abs(self.cube[2] - self._destination[2]) < 0.012
                self.placed = near and low
                self.cube[2] = self._destination[2] if near else self._cube0[2]
            self.closed = self.held = False
        return ExecutionResult(True)

    def success(self):
        return self.placed and not self.closed and self.tcp[2] >= 0.17

    def close(self):
        pass
