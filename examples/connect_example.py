"""Run directly for an offline wiring demo, or import connect() in the control client."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from izze_stop import StopPlugin


class PolicyQueue:
    """Only the control thread reads or changes the active future and command queue."""

    def __init__(self, submit, idle_command, cancel_robot_queue):
        self.submit = submit
        self.idle_command = idle_command
        self.cancel_robot_queue = cancel_robot_queue
        self.commands = deque()
        self.pending = None

    def clear(self):
        self.commands.clear()
        if self.pending is not None:
            self.pending.cancel()
            # A running request may still finish. Its result is no longer consumed.
            self.pending = None
        self.cancel_robot_queue()

    def next_action(self, obs):
        if self.commands:
            return self.commands.popleft()
        if self.pending is None:
            # The host supplies an immutable snapshot, including all policy cameras.
            self.pending = self.submit(obs)
        if not self.pending.done():
            return self.idle_command(obs)
        pending, self.pending = self.pending, None
        chunk = np.asarray(pending.result(), dtype=np.float32)
        if chunk.shape != (50, 23) or not np.isfinite(chunk).all():
            raise ValueError("Expected 50 executable actions with 23 finite values each")
        self.commands.extend(chunk[:30])
        return self.commands.popleft()


def connect(*, infer_chunk, idle_command, cancel_robot_queue, send_one, recognize,
            left_limits, enabled=True):
    """Create once per task. tick and close are called by the same control thread."""
    worker = ThreadPoolExecutor(max_workers=1)
    queue = PolicyQueue(lambda obs: worker.submit(infer_chunk, obs), idle_command, cancel_robot_queue)
    plugin = StopPlugin(next_action=queue.next_action, clear_pending=queue.clear,
                        recognize=recognize, left_limits=left_limits, enabled=enabled)

    def tick(observation):
        send_one(plugin.step(observation))

    def close():
        try:
            queue.clear()
        finally:
            worker.shutdown(wait=True)

    return tick, close


def demo():
    from concurrent.futures import Future
    requests, sent, cancelled = [], [], []

    def submit(obs):
        f = Future()
        f.set_running_or_notify_cancel()
        requests.append((obs["tick"], f))
        return f

    def command(value):
        a = np.zeros(23, dtype=np.float32)
        a[0] = value
        return a

    queue = PolicyQueue(submit, lambda obs: obs["state23"].copy(), lambda: cancelled.append(t))
    gate = StopPlugin(next_action=queue.next_action, clear_pending=queue.clear,
                      recognize=lambda obs: obs["visible_sku"] == "Izze_Grapefruit",
                      left_limits=np.tile([-2., 2.], (7, 1)))
    for t in range(1060):
        sku = "Izze_Blackberry" if 63 <= t < 990 else "Izze_Grapefruit"
        obs = dict(tick=t, camera_tick=t, visible_sku=sku, state23=command(0),
                   left_dq=np.zeros(7))
        if t == 75:
            requests[0][1].set_result(np.tile(command(.1), (50, 1)))
        if len(requests) == 2 and not requests[1][1].done():
            requests[1][1].set_result(np.tile(command(.2), (50, 1)))
        before = gate.mode
        sent.append(gate.step(obs))
        if gate.mode != before:
            print(f"{t/30:.1f} s  {before} -> {gate.mode}")
    a = np.stack(sent)
    assert np.all(a[66:990, [0, 7]] == 0)
    assert not np.any(np.isclose(a[:, 0], .1))
    assert np.any(np.isclose(a[:, 0], .2))
    assert [tick for tick, _ in requests] == [60, 1056]
    assert 66 in cancelled
    print("PASS: held open for 30 s, discarded late reply, requested fresh actions.")


if __name__ == "__main__":
    demo()
