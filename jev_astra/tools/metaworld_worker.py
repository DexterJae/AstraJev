"""Simulator worker for Meta-World tasks whose contact query is broken upstream.

embodied-jev's worker reads ``env.touching_main_object`` in hierarchical mode.
For drawer-open-v3, Meta-World 3.1.1 implements that with a MuJoCo call that no
longer exists, so the worker crashes on reset. Here the query returns False
when it cannot be made (the drawer subgoals do not use contact), and everything
else is the repository's unmodified worker. Runs inside the Meta-World environment.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "embodied-jev" / "src" / "embodied_jev"))
import benchmark_worker  # noqa: E402
from metaworld.sawyer_xyz_env import SawyerXYZEnv  # noqa: E402

_touching = SawyerXYZEnv.touching_main_object.fget


def _safe_touching(self):
    try:
        return _touching(self)
    except AttributeError:
        return False


SawyerXYZEnv.touching_main_object = property(_safe_touching)

if __name__ == "__main__":
    benchmark_worker.main()
