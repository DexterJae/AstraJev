"""Print one line per episode of an ``embodied-jev evaluate`` output folder (hierarchical Meta-World runs)."""
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
report = json.loads((folder / "summary.json").read_text())
wins = 0
for case in report["manifest"]["cases"]:
    path = folder / f"{case['id']}-trace.jsonl"
    if not path.exists():
        print(case["id"], "no trace")
        continue
    rows = [json.loads(line) for line in path.open()]
    decisions = [row for row in rows if row.get("subgoal")]
    order = []
    for row in decisions:
        choice = row["subgoal"]["choice"]
        if not order or order[-1][0] != choice:
            order.append([choice, 0])
        order[-1][1] += 1
    executed = [row for row in rows if row.get("executed")]
    success = bool(executed and executed[-1]["evaluation"]["success"])
    wins += success
    last = executed[-1]["after"] if executed else rows[-1]["observation"]
    gap = sum((a - b) ** 2 for a, b in zip(last["object_slots"][0]["position"], last["goal"])) ** .5
    print(case["id"], "success" if success else "FAIL", "env steps", len(executed), "decisions", len(decisions),
          f"object-goal {gap * 1000:.0f} mm", " ".join(f"{name}×{count}" for name, count in order))
print(f"total {wins}/{len(report['manifest']['cases'])}")
