"""What would run in reBot_cine's executor (V4), tested here in simulation only (V3.5 sim2sim).

DeployLoop runs one 5 ms cycle at a time like the real executor:
  measure → (every 2nd cycle) build the observation, run the numpy policy → safety layer →
  q* = q_ref + residual, dq* = dq_ref, tau = baseline B feed-forward (+ gravity at the measured q).

SafetyLayer, all in plain numpy:
  - non-finite policy output → residual 0, latch the fallback;
  - residual clipped to ±RES_SCALE and rate-limited per cycle;
  - watchdog: any joint off its reference by more than err_trip rad, the residual pinned at its limit
    for longer than sat_s, or the policy output chattering (mean |Δa| over the last 0.3 s above
    chatter) → fallback: the residual ramps to 0 over ramp_s and stays 0 (latched) until reset;
  - q* clipped to the joint limits.
With the fallback latched the arm is exactly on baseline B, which needs nothing learned.
"""

from __future__ import annotations

import time

import numpy as np

from . import refs as R
from .control import BaselineModel
from .envs import EI_TAU, FILTER, RES_SCALE, track_obs
from .sim import N, ArmSim, Params


class SafetyLayer:
    def __init__(self, q_min, q_max, err_trip=0.05, sat_s=0.5, ramp_s=0.2, rate=0.25, dt=0.005, chatter=0.5):
        self.q_min, self.q_max = np.asarray(q_min), np.asarray(q_max)
        self.err_trip, self.sat_n, self.ramp = err_trip, int(sat_s / dt), dt / ramp_s
        self.max_step = rate * RES_SCALE          # per cycle
        self.chatter = chatter
        self.reset()

    def reset(self):
        self.res = np.zeros(N)
        self.gain = 1.0
        self.tripped = None
        self.sat_count = 0
        self.da = []
        self.a_last = None

    def filter_action(self, a):
        """Per policy step (10 ms)."""
        if not np.all(np.isfinite(a)):
            self.trip("non-finite policy output")
            return np.zeros(N)
        a = np.clip(a, -1, 1)
        if self.a_last is not None:
            self.da = (self.da + [float(np.mean(np.abs(a - self.a_last)))])[-30:]
            if len(self.da) == 30 and np.mean(self.da) > self.chatter:
                self.trip("policy output chattering")
        self.a_last = a
        return a

    def trip(self, why):
        if self.tripped is None:
            self.tripped = why

    def step(self, target_res, q_ref, q_meas):
        """Per cycle: returns the residual to add to q_ref."""
        if np.max(np.abs(q_ref - q_meas)) > self.err_trip:
            self.trip(f"tracking error > {self.err_trip} rad")
        sat = np.any(np.abs(target_res) >= 0.98 * RES_SCALE)
        self.sat_count = self.sat_count + 1 if sat else 0
        if self.sat_count > self.sat_n:
            self.trip("residual saturated")
        if self.tripped:
            self.gain = max(0.0, self.gain - self.ramp)
        target = np.clip(target_res, -RES_SCALE, RES_SCALE) * self.gain
        self.res = self.res + np.clip(target - self.res, -self.max_step, self.max_step)
        return self.res

    def clip_q(self, q):
        return np.clip(q, self.q_min, self.q_max)


class DeployLoop:
    def __init__(self, sim: ArmSim, policy, latency_cycles=1, miss_prob=0.0, jitter_sub=0, use_policy=True,
                 seed=0):
        self.sim, self.policy = sim, policy
        self.latency = latency_cycles
        self.miss_prob, self.jitter_sub = miss_prob, jitter_sub
        self.use_policy = use_policy
        self.rng = np.random.default_rng(seed)
        self.safety = SafetyLayer(sim.q_min, sim.q_max)
        self.every = sim.cfg["policy_every"]
        self.infer_s = []

    def run(self, ref: R.Ref, params: Params, seed=0, glitch_at=None, garbage_from=None, garbage="nan",
            log=False):
        s = self.sim
        s.rng = np.random.default_rng(seed)
        s.apply(params)
        base = BaselineModel(s, ref)
        s.reset(ref.q[0])
        self.safety.reset()
        sub0 = s.sub
        ei = np.zeros(N)
        a_prev = np.zeros(N)
        a_f = np.zeros(N)
        pending = []            # (cycle when it takes effect, residual target)
        res_target = np.zeros(N)
        last = None
        pe, qs, tool, gains = [], [], [], []
        for k in range(ref.T - 1):
            qm, dqm = s.measure()
            if glitch_at is not None and k == glitch_at:
                qm = qm + np.array([0, 0.1, 0, 0, 0, 0])          # one bad encoder frame
            if self.use_policy and k % self.every == 0:
                obs = track_obs(ref, k, qm, dqm, ei, a_prev)
                t0 = time.perf_counter()
                a = self.policy(obs)
                self.infer_s.append(time.perf_counter() - t0)
                if garbage_from is not None and k >= garbage_from:
                    a = np.full(N, np.nan) if garbage == "nan" else self.rng.uniform(-1, 1, N) * 50
                a = self.safety.filter_action(a)
                a_f = FILTER * a_f + (1 - FILTER) * a
                a_prev = a
                pending.append((k + self.latency, a_f * RES_SCALE))
            while pending and pending[0][0] <= k:
                res_target = pending.pop(0)[1]
            res = self.safety.step(res_target, ref.q[k], qm)
            q_cmd, dq_cmd, tau = base(k, qm, dqm)
            cmd = (self.safety.clip_q(q_cmd + res), dq_cmd, tau, qm)
            if last is not None and self.rng.random() < self.miss_prob:
                cmd = last                                        # frame lost: the motors keep the last one
            last = cmd
            if self.jitter_sub:
                s.sub = sub0 + int(self.rng.integers(-self.jitter_sub, self.jitter_sub + 1))
            s.cycle(cmd[0], cmd[1], cmd[2], q_meas=cmd[3])
            s.sub = sub0
            kk = min(k + 1, ref.T - 1)
            ei += (s.ctrl_dt / EI_TAU) * ((ref.q[kk] - qm) - ei)
            p, _ = s.tool_pose()
            pe.append(np.linalg.norm(p - ref.pos[kk]))
            if log:
                qs.append(s.d.qpos.copy())
                tool.append(p)
                gains.append(self.safety.gain)
            if s.contact:
                break
        pe = np.array(pe)
        out = {"pos_rms_mm": float(np.sqrt(np.mean(pe ** 2)) * 1000), "pos_max_mm": float(pe.max() * 1000),
               "contact": bool(s.contact), "tripped": self.safety.tripped,
               "max_joint_err": float(np.max(np.abs(ref.q[1:len(pe) + 1] - np.array(qs)))) if log else None}
        if log:
            out.update(q=np.array(qs), tool=np.array(tool), pe=pe, gain=np.array(gains))
        return out
