"""Hierarchical subgoals for Meta-World tasks that embodied-jev does not cover: drawer-open-v3 and shelf-place-v3.

embodied-jev ships subgoals for reach, push and pick-place only. This adds two
tasks at run time (the repository files are not modified) and then calls the
normal ``embodied-jev evaluate`` command, so the episode loop, the Jev
requests, the worker and the official success check are the repository's.

Waypoints and switching distances follow Meta-World's own scripted policies:
  drawer-open  align the hand over the handle, lower onto it, pull toward -Y with open fingers.
  shelf-place  grasp the block, then align its X with the shelf goal and raise it to shelf height,
               and only then move it into the shelf along +Y.

    python tools/metaworld_subgoals.py --manifest tools/manifests/shelf-place-10.json \
        --worker-python .venv-metaworld/bin/python --policy jev --control-mode hierarchical \
        --max-steps 200 --max-calls 80 --action-repeat 5 --action-scale 0.5 --output runs_repo/<new folder>
"""
from __future__ import annotations

import math
import sys

# drawer-open: same switching distances as the scripted policy (60 mm in XY, 40 mm in Z). The pull target is
# 60 mm in front of the handle, so a tighter XY limit makes the hand look "off the handle" while it is pulling.
OVER_HANDLE_MM, HANDLE_HEIGHT_MM, DRAWER_OPEN_MM = 60.0, 40.0, 30.0
# shelf-place: the scripted policy centres X within 20 mm before raising; official success is 70 mm from the goal.
SHELF_X_MM, SHELF_BELOW_GOAL_MM, SHELF_DONE_MM = 20.0, 20.0, 70.0

DESCRIPTIONS = {
    "drawer-open-v3": "Open the drawer by pulling its handle to the handle goal position.",
    "shelf-place-v3": "Grasp the movable object and put it on the shelf at the object goal position.",
}
QUESTIONS = {
    "drawer-open-v3": (
        "Choose the next immediate subgoal for opening the drawer from current measured geometry. "
        "The drawer opens when its handle is pulled in the negative Y direction until it reaches handle_goal_mm. "
        "The hand must first be over the handle, then be lowered onto it, and only then pull. "
        "Choose approach until hand_over_handle is true; then lower until hand_at_handle_height is true; "
        "then pull until drawer_open is true; then finish. If the hand has lost the handle, approach again. "
        "Use each option's conditions; all subgoals remain available each cycle."),
    "shelf-place-v3": (
        "Choose the next immediate subgoal for putting the object on the shelf from current measured geometry and contact. "
        "The goal is a destination for the OBJECT. The shelf is entered horizontally along positive Y at shelf height. "
        "Closed fingers alone do not prove a grasp. A lost grasp requires recovery with approach. "
        "Without a measured grasp, choose approach until grasp_pose_reached is true, then grasp. "
        "With a measured grasp, choose lift until object_x_aligned_with_goal and at_shelf_height are both true, "
        "then insert until object_at_goal is true, then finish. "
        "Use each option's conditions; all subgoals remain available each cycle."),
}


def _mm(values):
    return [round(v * 1000, 2) for v in values]


def _drawer(h, observation, initial, history):
    hand = h.point(observation["manipulation"]["hand_position_m"])
    handle = h.point(observation["object_slots"][0]["position"])
    goal = h.point(observation["goal"])
    start = h.point(initial["object_slots"][0]["position"])
    grip = [handle[0], handle[1], handle[2] - .02]            # same contact point as the scripted policy
    xy, z_error, to_goal = math.dist(hand[:2], grip[:2]), hand[2] - grip[2], math.dist(handle, goal)
    subgoals = {}

    def option(name, description, target):
        subgoals[name] = {"description": description, "target_hand_m": h.point(target), "finger_intent": "open"}

    option("approach", "hand_over_handle is false: with open fingers, align the hand's X and Y with grip_point_mm "
                       "while staying above the handle.", [grip[0], grip[1], max(hand[2], grip[2] + .08)])
    option("lower", "hand_over_handle is true and hand_at_handle_height is false: lower the hand onto grip_point_mm.", grip)
    option("pull", "hand_over_handle and hand_at_handle_height are true and drawer_open is false: pull the handle "
                   "toward negative Y. Keep pulling as the handle moves.", [grip[0], grip[1] - .06, grip[2]])
    option("finish", "drawer_open is true: hold.", hand)
    return {
        "version": "metaworld-drawer-subgoal-v2", "task": DESCRIPTIONS["drawer-open-v3"], "task_id": "drawer-open-v3",
        "units": "millimetres; world XYZ",
        "hand_mm": _mm(hand), "handle_mm": _mm(handle), "grip_point_mm": _mm(grip), "handle_goal_mm": _mm(goal),
        "hand_grip_xy_error_mm": round(xy * 1000, 2), "hand_above_grip_mm": round(z_error * 1000, 2),
        "hand_over_handle": xy * 1000 <= OVER_HANDLE_MM,
        "hand_at_handle_height": abs(z_error) * 1000 <= HANDLE_HEIGHT_MM,
        "handle_goal_distance_mm": round(to_goal * 1000, 2),
        "handle_moved_mm": round(math.dist(handle, start) * 1000, 2),
        "drawer_open": to_goal * 1000 <= DRAWER_OPEN_MM,
        "recent_actions": history[-4:],
    }, subgoals


def _shelf(h, observation, initial, history):
    facts = observation["manipulation"]
    hand, fingers = h.point(facts["hand_position_m"]), h.point(facts["finger_center_m"])
    obj, goal = h.point(observation["object_slots"][0]["position"]), h.point(observation["goal"])
    start = h.point(initial["object_slots"][0]["position"])
    offset = h.difference(hand, fingers)
    held = bool(facts["bilateral_contact"]) and math.dist(fingers, obj) < .09      # same rule as the repository's pick-place
    carry = h.difference(hand, obj) if held else offset                           # hand position relative to the object
    xy = math.dist(fingers[:2], obj[:2])
    grasp_z = obj[2] + .005
    x_aligned = abs(obj[0] - goal[0]) * 1000 <= SHELF_X_MM
    at_height = obj[2] >= goal[2] - SHELF_BELOW_GOAL_MM / 1000
    to_goal = math.dist(obj, goal)
    subgoals = {}

    def option(name, description, target, finger):
        subgoals[name] = {"description": description, "target_hand_m": h.point(target), "finger_intent": finger}

    option("approach", "Object is not held and grasp_pose_reached is false: open fingers, align XY with the object while "
                       "holding height, then descend within this same subgoal. Recover a lost grasp here.",
           h.add([obj[0], obj[1], fingers[2] if xy > .012 else grasp_z], offset), "open")
    option("grasp", "grasp_pose_reached is true but the grasp is not secured: hold XYZ and close until bilateral contact is measured.",
           hand, "close")
    option("lift", "With measured bilateral grasp, while object_x_aligned_with_goal or at_shelf_height is false: keep Y, "
                   "align the object's X with the goal and raise it to the goal height.",
           [goal[0] + carry[0], hand[1], goal[2] + carry[2]], "close")
    option("insert", "With measured grasp, object_x_aligned_with_goal and at_shelf_height both true: move the object "
                     "along positive Y to the goal, keeping its height.", h.add(goal, carry), "close")
    option("finish", "object_at_goal is true: hold. Evaluation belongs to the environment.", hand, "close" if held else "open")
    return {
        "version": "metaworld-shelf-subgoal-v1", "task": DESCRIPTIONS["shelf-place-v3"], "task_id": "shelf-place-v3",
        "units": "millimetres; world XYZ",
        "hand_mm": _mm(hand), "finger_center_mm": _mm(fingers), "object_mm": _mm(obj), "object_goal_mm": _mm(goal),
        "gripper_open_fraction": observation["gripper_open_fraction"],
        "object_xy_aligned": xy <= .012,
        "grasp_pose_reached": xy <= .012 and abs(fingers[2] - grasp_z) <= .018,
        "bilateral_contact": facts["bilateral_contact"], "grasp_with_contact": held,
        "finger_object_xy_error_mm": round(xy * 1000, 2),
        "finger_grasp_z_error_mm": round(abs(fingers[2] - grasp_z) * 1000, 2),
        "object_rise_mm": round((obj[2] - start[2]) * 1000, 2),
        "object_goal_x_error_mm": round((goal[0] - obj[0]) * 1000, 2),
        "object_below_goal_mm": round((goal[2] - obj[2]) * 1000, 2),
        "object_x_aligned_with_goal": x_aligned, "at_shelf_height": at_height,
        "object_goal_distance_mm": round(to_goal * 1000, 2),
        "object_at_goal": to_goal * 1000 <= SHELF_DONE_MM,
        "recent_actions": history[-4:],
    }, subgoals


BUILDERS = {"drawer-open-v3": _drawer, "shelf-place-v3": _shelf}


def install():
    from pathlib import Path
    from embodied_jev import benchmark_hierarchy as hierarchy, evaluation
    original, original_question = hierarchy.prepare, hierarchy.QUESTION
    hierarchy.TASKS.update(DESCRIPTIONS)

    def prepare(observation, initial_observation, history):
        task = observation["task"]
        # evaluate reads hierarchy.QUESTION right after prepare(), so it is set per task here.
        hierarchy.QUESTION = QUESTIONS.get(task, original_question)
        if task in BUILDERS:
            return BUILDERS[task](hierarchy, observation, initial_observation, history)
        return original(observation, initial_observation, history)

    hierarchy.prepare = prepare

    # The repository's worker crashes on drawer-open's contact query; see tools/metaworld_worker.py.
    worker_script = Path(__file__).resolve().with_name("metaworld_worker.py")

    class Worker(evaluation.Worker):
        def __init__(self, python, log, *, script=None):
            super().__init__(python, log, script=script or worker_script)

    evaluation.Worker = Worker


if __name__ == "__main__":
    install()
    from embodied_jev.cli import main
    sys.argv = ["embodied-jev", "evaluate", *sys.argv[1:]]
    main()
