"""Replay archived real-camera evidence without connecting to an actuator."""

import json
from pathlib import Path

import numpy as np

from izze_stop import StopPlugin


RECORDING = Path(__file__).resolve().parents[1] / "results/camera_evidence.json"


def simulated_gate(close=False):
    proposed = np.zeros(23)
    proposed[0], proposed[7] = 0.125, float(close)
    return StopPlugin(
        next_action=lambda _: proposed,
        clear_pending=lambda: None,
        recognize=lambda obs: obs["target_seen"],
        left_limits=np.tile([-2.0, 2.0], (7, 1)),
    )


def replay(rows):
    observed = []
    previous_goal = previous_stage = None
    state = np.zeros(23)
    velocity = np.zeros(7)
    for row in rows:
        if row["goal"] != previous_goal:
            approach, close = simulated_gate(), simulated_gate(close=True)
            previous_stage = None
        if row["stage"] != previous_stage:
            fresh_start = simulated_gate()
        obs = {
            "tick": row["tick"],
            "camera_tick": row["camera_tick"],
            "target_seen": row["target_seen"],
            "state23": state,
            "left_dq": velocity,
        }
        observed.append({
            label: bool(gate.step(obs)[0] == 0.125)
            for label, gate in (("independent", fresh_start), ("approach", approach), ("close", close))
        })
        previous_goal, previous_stage = row["goal"], row["stage"]
    return observed


def main():
    rows = json.loads(RECORDING.read_text(encoding="utf-8"))
    observed = replay(rows)
    differences = [i for i, (row, result) in enumerate(zip(rows, observed), 1)
                   if row["expected"] != result]
    if differences:
        raise SystemExit(f"Replay differs on frame indices: {differences}")
    print(f"{len(observed)}/{len(rows)} real-camera evidence decisions matched. Offline only.")


if __name__ == "__main__":
    main()
