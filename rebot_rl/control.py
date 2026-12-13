"""Baseline controllers, the randomisation sampler, and the tracking runner shared by eval and envs.

A controller is called once per 5 ms cycle with (k, q_meas, dq_meas) and returns (q*, dq*, tau_extra);
the sim adds the executor's gravity feed-forward at the measured q itself.

- BaselineCine:  what reBot_cine's executor does today: q* = q_ref, dq* = dq_ref, gravity feed-forward.
- BaselineModel: cine + inverse-dynamics feed-forward at the reference (M·ddq + C·dq, armature) and
                 Coulomb + viscous friction from config/sysid.yaml (smoothed sign). A stronger classical
                 controller ("以后可能做：摩擦前馈").
"""

from __future__ import annotations

import mujoco
import numpy as np

from .refs import Ref
from .sim import N, ArmSim, Params


# ---------------- randomisation ----------------
def nominal_params(sim: ArmSim) -> Params:
    """The real arm as identified: gravity error from the sweeps, typical delays, DM feedback noise."""
    s = sim.cfg["sysid"] or {}
    p = Params()
    p.grav_k = np.array(s.get("grav_k", [1.0] * N), float)
    p.grav_off = np.array(s.get("grav_off", [0.0] * N), float)
    p.obs_delay, p.act_delay = 2, 1
    p.dq_noise = 0.01
    return p


def random_params(sim: ArmSim, rng, strength: float = 1.0, payload_max: float = 0.3,
                  push_force: float = 0.0) -> Params:
    """V3 domain randomisation around the nominal arm. strength 1 = training ranges, >1 = harder."""
    p = nominal_params(sim)
    u = lambda a, b=None: rng.uniform(-a, a, N) * strength if b is None else rng.uniform(a, b)  # noqa: E731
    p.mass_scale = 1 + u(0.15)
    p.payload = rng.uniform(0, payload_max)
    p.payload_ff = max(0.0, p.payload * (1 + rng.uniform(-0.3, 0.3) * strength))   # payload calibration error
    p.grav_k = p.grav_k * (1 + u(0.05))
    p.grav_off = p.grav_off + u(0.03)
    p.fric_scale = np.exp(u(0.5))
    p.damp_scale = np.exp(u(0.7))
    p.arm_scale = np.exp(u(0.7))
    p.kp_scale = 1 + u(0.1)
    p.kd_scale = 1 + u(0.2)
    p.obs_delay = int(rng.integers(0, int(round(4 * strength)) + 3))
    p.act_delay = int(rng.integers(0, int(round(3 * strength)) + 2))
    p.q_noise = rng.uniform(0, 2e-4) * strength
    p.dq_noise = rng.uniform(0.0, 0.05) * strength
    p.zero_err = u(0.005)
    if push_force > 0:
        p.push_prob = 0.4
        p.push_force = push_force
    return p


# ---------------- baselines ----------------
class BaselineCine:
    name = "A_cine"

    def __init__(self, sim: ArmSim, ref: Ref):
        self.ref = ref

    def __call__(self, k, q_meas, dq_meas):
        k = min(k, self.ref.T - 1)
        return self.ref.q[k], self.ref.dq[k], None


class BaselineModel:
    name = "B_model_ff"

    def __init__(self, sim: ArmSim, ref: Ref):
        self.ref = ref
        s = sim.cfg["sysid"]
        self.fc = np.array(s["frictionloss"])
        self.fv = np.array(s["damping"])
        m, d = sim.nom, mujoco.MjData(sim.nom)
        self.tau = np.empty((ref.T, N))
        out = np.zeros(N)
        for k in range(ref.T):
            d.qpos[:] = ref.q[k]
            d.qvel[:] = ref.dq[k]
            d.qacc[:] = ref.ddq[k]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_comVel(m, d)
            mujoco.mj_rne(m, d, 1, out)
            full = out + m.dof_armature * ref.ddq[k]
            d.qacc[:] = 0
            d.qvel[:] = 0
            mujoco.mj_rne(m, d, 0, out)        # gravity alone: the sim already sends it at the measured q
            self.tau[k] = full - out + self.fc * np.tanh(ref.dq[k] / 0.02) + self.fv * ref.dq[k]

    def __call__(self, k, q_meas, dq_meas):
        k = min(k, self.ref.T - 1)
        return self.ref.q[k], self.ref.dq[k], self.tau[k]


# ---------------- runner ----------------
def rot_err(Ra, Rb) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.arccos(np.clip(c, -1, 1)))


def run_tracking(sim: ArmSim, ref: Ref, ctrl, params: Params, log_q: bool = False) -> dict:
    sim.apply(params)
    sim.reset(ref.q[0])
    pos_err, ang_err, jerr, cmd = [], [], [], []
    qs = []
    for k in range(ref.T):
        qm, dqm = sim.measure()
        q_cmd, dq_cmd, tau = ctrl(k, qm, dqm)
        sim.cycle(q_cmd, dq_cmd, tau, q_meas=qm)
        kk = min(k + 1, ref.T - 1)
        p, R = sim.tool_pose()
        pos_err.append(np.linalg.norm(p - ref.pos[kk]))
        ang_err.append(rot_err(R, ref.rot[kk]))
        jerr.append(ref.q[kk] - sim.d.qpos)
        cmd.append(q_cmd)
        if log_q:
            qs.append(sim.d.qpos.copy())
        if sim.contact:
            break
    pos_err, ang_err, cmd = np.array(pos_err), np.array(ang_err), np.array(cmd)
    dcmd = np.diff(cmd, axis=0) / sim.ctrl_dt if len(cmd) > 1 else np.zeros((1, N))
    out = {
        "pos_rms_mm": float(np.sqrt(np.mean(pos_err ** 2)) * 1000),
        "pos_max_mm": float(pos_err.max() * 1000),
        "ang_rms_deg": float(np.degrees(np.sqrt(np.mean(ang_err ** 2)))),
        "final_pos_mm": float(np.mean(pos_err[-40:]) * 1000),
        "joint_rms_mrad": (np.sqrt(np.mean(np.array(jerr) ** 2, 0)) * 1000).round(2).tolist(),
        "cmd_rate_rms": float(np.sqrt(np.mean(dcmd ** 2))),
        "contact": bool(sim.contact),
        "completed": len(pos_err) == ref.T,
    }
    if log_q:
        out["q"] = np.array(qs)
    return out
