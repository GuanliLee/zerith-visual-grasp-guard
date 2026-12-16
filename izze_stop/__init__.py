"""Pre-grasp observation and recovery for a synchronous 30 Hz control loop."""
import numpy as np


class StopPlugin:
    """One instance per task. next_action proposes one unsent command."""

    def __init__(self, *, next_action, clear_pending, recognize=None, left_limits=None, enabled=True):
        self.next_action = next_action
        self.clear_pending = clear_pending
        self.recognize = recognize
        self.enabled = enabled
        self.mode = "observe" if enabled else "off"
        self.limits = np.asarray(left_limits, dtype=float)
        if enabled and (not callable(recognize) or self.limits.shape != (7, 2)
                        or not np.isfinite(self.limits).all()
                        or np.any(self.limits[:, 0] >= self.limits[:, 1])):
            raise ValueError("Provide a recognizer and seven valid left-arm joint limits")
        self.anchor = None
        self.last_tick = -1
        self.frame = -1
        self.next_check = 0
        self.hits = self.misses = 0
        self.seen = False

    def _hold(self, obs, tick):
        if self.anchor is None:
            self.clear_pending()
            q = np.array(obs["state23"], dtype=np.float32, copy=True)
            dq = np.array(obs["left_dq"], dtype=np.float32, copy=True)
            if q.shape != (23,) or dq.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(dq).all():
                raise ValueError("Invalid robot feedback")
            duration = min(.2, .032 / max(float(np.abs(dq).max()), .001))
            self.anchor = (q, dq, duration, tick)
        q, dq, duration, start = self.anchor
        dt = min((tick - start + 1) / 30, duration)
        cmd = q.copy()
        cmd[:7] = np.clip(q[:7] + dq*(dt-.5*dt**2/duration), *self.limits.T)
        cmd[7] = 0.
        cmd[21:23] = 0.
        return cmd

    def step(self, obs):
        if not self.enabled or self.mode == "carry":
            return self.next_action(obs)
        tick = obs["tick"]
        if not isinstance(tick, (int, np.integer)) or tick <= self.last_tick:
            raise ValueError("Expected a strictly increasing 30 Hz control index")
        self.last_tick = tick
        if obs["state23"][7] >= .75:
            self.mode = "carry"
            return self.next_action(obs)

        stamp = obs["camera_tick"]
        fresh = 0 <= tick - stamp <= 2
        if tick >= self.next_check or not fresh:
            period = 30 if self.mode == "observe" else 3
            contiguous = tick < self.next_check + period
            self.seen = bool(fresh and stamp > self.frame and self.recognize(obs))
            if fresh:
                self.frame = max(self.frame, stamp)
            self.hits = (self.hits if contiguous else 0) + 1 if self.seen else 0
            self.misses = 0 if self.seen else self.misses + 1
            self.next_check = tick + period

        if self.mode == "observe":
            if self.hits < 3:
                return self._hold(obs, tick)
            self.clear_pending()
            self.anchor = None
            self.mode = "approach"
            self.next_check = tick + 3

        if self.misses < 2 and fresh:
            action = self.next_action(obs)
            if action[7] < .75 or (self.seen and tick-self.frame <= 2):
                return action
        self.mode = "observe"
        self.hits = 0
        self.next_check = tick + 30
        return self._hold(obs, tick)
