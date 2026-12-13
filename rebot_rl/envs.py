"""Gymnasium environments. One env step = policy_every (2) control cycles = 10 ms.

ReachEnv (V1):  the policy commands joint velocities; the executor integrates them into q* and sends
                (q*, dq*) with the gravity feed-forward, like cine's joint teleop. Goal: tool0 to a random
                reachable point within 4 s, no contact.
TrackEnv (V2/V3): the policy adds a residual Δq to a baseline tracking controller (default B: model
                feed-forward) following a reference trajectory. Zero action = the baseline exactly.

Observations use only what the real executor has: measured q, dq (delayed, quantised, noisy), the
reference, and the policy's own previous action. Rewards may use the true state (training only).
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np

from . import refs as R
from .control import BaselineCine, BaselineModel, nominal_params, random_params, rot_err
from .sim import N, ArmSim

ROOT = Path(__file__).resolve().parents[1]
RES_SCALE = np.array([0.025, 0.012, 0.025, 0.04, 0.04, 0.04])   # rad; × kp ≈ 3, 3, 3, 2.4, 2.4, 2.4 N·m


def track_obs(rf: R.Ref, k_cyc: int, qm, dqm, ei, a_prev) -> np.ndarray:
    """The TrackEnv observation; also built by the deployment loop (deploy.py), so both stay identical."""
    k = min(k_cyc, rf.T - 1)
    f1 = min(k + 10, rf.T - 1)
    f2 = min(k + 20, rf.T - 1)
    e = rf.q[k] - qm
    return np.concatenate([
        e * 100, (rf.dq[k] - dqm) * 5, ei * 100, qm, np.sin(qm),
        rf.dq[k], rf.ddq[k] * 0.3, (rf.q[f1] - rf.q[k]) * 20, (rf.q[f2] - rf.q[k]) * 10, a_prev,
    ]).astype(np.float32)


EI_TAU = 0.3   # s, leaky integral of the joint error (an observation)
FILTER = 0.5   # residual low-pass per policy step: a_f = FILTER·a_f + (1 − FILTER)·a


class ReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dr: bool = False, seed: int | None = None, episode_s: float = 4.0):
        self.sim = ArmSim(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.dr = dr
        self.every = self.sim.cfg["policy_every"]
        self.steps = int(episode_s / (self.sim.ctrl_dt * self.every))
        self.v_max = np.array(self.sim.cfg["v_max"])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (6 * 5 + 13,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (N,), np.float32)

    def _obs(self):
        qm, dqm = self.qm, self.dqm
        p, _ = self.sim.fk(qm)
        e = self.target - p
        fine = np.clip(e * 100, -1, 1)                      # millimetre-scale error, saturates at 1 cm
        return np.concatenate([qm, dqm * 0.5, (self.q_cmd - qm) * 10, self.a_prev, np.sin(qm),
                               p * 2, self.target * 2, e * 10, fine,
                               [np.log(np.linalg.norm(e) + 1e-4)]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sim.rng = np.random.default_rng(seed + 1)
        s = self.sim
        p = random_params(s, self.rng) if self.dr else nominal_params(s)
        s.apply(p)
        q0 = R.safe_pose(s, self.rng, margin=0.2)
        while True:
            qt = R.safe_pose(s, self.rng, margin=0.25, z_min=0.1)
            self.target = s.fk(qt)[0]
            d = np.linalg.norm(self.target - s.fk(q0)[0])
            if 0.05 < d < 0.45:
                break
        s.reset(q0)
        self.q_cmd = q0.copy()
        self.a_prev = np.zeros(N)
        self.k = 0
        self.qm, self.dqm = s.measure()
        self.d0 = d
        self.d_prev = d
        return self._obs(), {}

    def step(self, a):
        s = self.sim
        a = np.clip(np.asarray(a, float), -1, 1)
        v = a * np.abs(a) * self.v_max          # squared: finer control of small speeds near the target
        for _ in range(self.every):
            qm, dqm = s.measure()
            self.q_cmd = np.clip(self.q_cmd + v * s.ctrl_dt, s.q_min, s.q_max)
            self.q_cmd = np.clip(self.q_cmd, qm - 0.15, qm + 0.15)      # no wind-up against contacts
            s.cycle(self.q_cmd, v, None, q_meas=qm)
            if s.contact:
                break
        self.qm, self.dqm = s.measure()
        self.k += 1
        p, _ = s.tool_pose()
        dist = np.linalg.norm(self.target - p)
        # non-negative progress terms, so ending an episode early (a contact) never pays
        # progress (potential-based) + non-negative closeness terms, so ending early never pays
        r = (20.0 * (self.d_prev - dist) + 0.5 * np.exp(-dist / 0.08) + np.exp(-dist / 0.01)
             + 2.0 * np.exp(-dist / 0.002) - 0.05 * np.sum((a - self.a_prev) ** 2) - 0.005 * np.sum(a ** 2))
        self.d_prev = dist
        self.a_prev = a
        terminated = bool(s.contact)
        if terminated:
            r -= 10.0
        truncated = self.k >= self.steps
        info = {"dist": dist, "success": bool(dist < 0.005 and np.linalg.norm(s.d.qvel) < 0.1)}
        return self._obs(), float(r), terminated, truncated, info


class TrackEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dr: bool = False, push: float = 0.0, base: str = "B", seed: int | None = None,
                 bank: str | None = "data/refs/train_bank.npz", payload_max: float = 0.3, residual: bool = True,
                 latency: int | None = 0, rate_w: float = 0.1, vel_w: float = 0.0):
        self.sim = ArmSim(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.dr, self.push, self.base, self.payload_max = dr, push, base, payload_max
        self.residual = residual
        self.latency = latency        # cycles before a new residual takes effect; None = random 0 or 1
        self.rate_w = rate_w          # weight of the action-change penalty (smoothness)
        self.vel_w = vel_w            # weight of the tool velocity-error penalty (high-frequency shake)
        self._vel = np.zeros(6)
        self.every = self.sim.cfg["policy_every"]
        self.bank_q = None
        if bank:
            z = np.load(ROOT / bank)
            self.bank_q = [z[f"q{i}"] for i in range(len(z["kinds"]))]
            self.bank_kinds = [str(k) for k in z["kinds"]]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (6 * 10,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (N,), np.float32)
        self.ref = None

    def set_ref(self, ref: R.Ref):
        self._fixed_ref = ref

    def _obs(self):
        return track_obs(self.ref, self.k_cyc, self.qm, self.dqm, self.ei, self.a_prev)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sim.rng = np.random.default_rng(seed + 1)
        s = self.sim
        if getattr(self, "_fixed_ref", None) is not None:
            self.ref = self._fixed_ref
        elif self.bank_q is not None:
            i = int(self.rng.integers(len(self.bank_q)))
            self.ref = R._finish(s, self.bank_kinds[i], self.bank_q[i])
        else:
            self.ref = R.sample_ref(s, self.rng)
        if options and "params" in options:
            p = options["params"]
        elif self.dr:
            p = random_params(s, self.rng, payload_max=self.payload_max, push_force=self.push)
        else:
            p = nominal_params(s)
        self.params = p
        s.apply(p)
        self.ref_vel = np.gradient(self.ref.pos, s.ctrl_dt, axis=0)
        base = BaselineModel if self.base == "B" else BaselineCine
        self.ctrl = base(s, self.ref)
        q0 = self.ref.q[0] + (self.rng.normal(0, 0.003, N) if self.dr else 0)
        s.reset(q0)
        self.k_cyc = 0
        self.a_prev = np.zeros(N)
        self.a_f = np.zeros(N)
        self.res_cur = np.zeros(N)
        self.lat = int(self.rng.integers(0, 2)) if self.latency is None else self.latency
        self.ei = np.zeros(N)
        self.qm, self.dqm = s.measure()
        return self._obs(), {}

    def step(self, a):
        s, rf = self.sim, self.ref
        a = np.clip(np.asarray(a, float), -1, 1) if self.residual else np.zeros(N)
        self.a_f = FILTER * self.a_f + (1 - FILTER) * a
        dq_res = self.a_f * RES_SCALE
        for c in range(self.every):
            if c == self.lat:
                self.res_cur = dq_res            # the policy's output reaches the command after `lat` cycles
            qm, dqm = s.measure()
            q_cmd, dq_cmd, tau = self.ctrl(self.k_cyc, qm, dqm)
            s.cycle(q_cmd + self.res_cur, dq_cmd, tau, q_meas=qm)
            self.k_cyc += 1
            k = min(self.k_cyc, rf.T - 1)
            self.ei += (s.ctrl_dt / EI_TAU) * ((rf.q[k] - qm) - self.ei)
            if s.contact:
                break
        self.qm, self.dqm = s.measure()
        k = min(self.k_cyc, rf.T - 1)
        p, Rm = s.tool_pose()
        pe = np.linalg.norm(p - rf.pos[k])
        ae = rot_err(Rm, rf.rot[k])
        r = (np.exp(-pe / 0.002) + 0.5 * np.exp(-ae / 0.005) - 100.0 * pe
             - self.rate_w * np.sum((a - self.a_prev) ** 2) - 0.01 * np.sum(a ** 2))
        if self.vel_w:
            import mujoco
            mujoco.mj_objectVelocity(s.m, s.d, mujoco.mjtObj.mjOBJ_SITE, s.tool, self._vel, 0)
            ve = np.linalg.norm(self._vel[3:] - self.ref_vel[k])
            r -= self.vel_w * ve / 0.01
        self.a_prev = a
        terminated = bool(s.contact) or bool(np.max(np.abs(rf.q[k] - s.d.qpos)) > 0.2)
        if terminated:
            r -= 50.0
        truncated = self.k_cyc >= rf.T - 1
        return self._obs(), float(r), terminated, truncated, {"pos_err": pe, "ang_err": ae}
