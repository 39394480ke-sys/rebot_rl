"""The arm as the real control loop sees it.

One call to cycle() is one 5 ms executor cycle of the real arm:
- the executor sends (q*, dq*) and the gravity feed-forward, computed from the *nominal* model at the
  *measured* q, times gravity_scale, exactly like reBot_cine's executor;
- the command reaches the motors after act_delay (ms);
- the motors run the MIT law at the physics rate (MuJoCo actuators, see model.py);
- measurements are delayed (obs_delay, ms), quantised like DM MIT feedback (16 bit over ±12.5 rad,
  12 bit over ±V_MAX) and noisy.

The simulated "true" arm can differ from the nominal one (domain randomisation, Params): link masses,
payload, gravity error per joint (k·g(q + offset), the form the PD-sweep fit uses), friction, damping,
armature, actual kp/kd, delays, noise, encoder zero errors, pushes on tool0.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from .model import FULL_XML, TRAIN_XML, load_cfg

N = 6
P_MAX = 12.5
V_MAX = np.array([10.0, 10.0, 10.0, 30.0, 30.0, 30.0])  # DM4340P / DM4310 MIT velocity range


@dataclass
class Params:
    mass_scale: np.ndarray = field(default_factory=lambda: np.ones(N))  # per link1..link6
    payload: float = 0.0          # kg at tool0 (camera), true
    payload_ff: float = 0.0       # kg the feed-forward assumes (payload calibration result)
    grav_k: np.ndarray = field(default_factory=lambda: np.ones(N))      # true gravity = k·g(q + off)
    grav_off: np.ndarray = field(default_factory=lambda: np.zeros(N))
    fric_scale: np.ndarray = field(default_factory=lambda: np.ones(N))
    damp_scale: np.ndarray = field(default_factory=lambda: np.ones(N))
    arm_scale: np.ndarray = field(default_factory=lambda: np.ones(N))
    kp_scale: np.ndarray = field(default_factory=lambda: np.ones(N))
    kd_scale: np.ndarray = field(default_factory=lambda: np.ones(N))
    obs_delay: int = 1            # ms
    act_delay: int = 1            # ms
    q_noise: float = 0.0          # rad, std on top of quantisation
    dq_noise: float = 0.0         # rad/s
    zero_err: np.ndarray = field(default_factory=lambda: np.zeros(N))   # encoder zero error, rad
    push_prob: float = 0.0        # chance per second that a push starts
    push_force: float = 0.0       # N, max
    quantise: bool = True

    def copy(self) -> "Params":
        return replace(self, **{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()})


class ArmSim:
    def __init__(self, xml: str | None = None, cfg: dict | None = None, seed: int | None = None):
        self.cfg = cfg or load_cfg()
        xml = str(xml or TRAIN_XML)
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        self.nom = mujoco.MjModel.from_xml_path(xml)   # the controller's model, never randomised
        self.nd = mujoco.MjData(self.nom)
        self.chk = mujoco.MjModel.from_xml_path(str(FULL_XML))   # collision checker: CAD convex pieces
        self.cd = mujoco.MjData(self.chk)
        self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.kp = np.array(c["kp"], float)
        self.kd = np.array(c["kd"], float)
        self.gscale = np.array(c["gravity_scale"], float)
        self.q_min = np.array(c["q_min"], float)
        self.q_max = np.array(c["q_max"], float)
        self.ctrl_dt = c["control_dt"]
        self.sub = int(round(self.ctrl_dt / self.m.opt.timestep))
        self.ms_per_step = self.m.opt.timestep * 1000.0
        self.tool = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "tool0")
        self.payload_body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.link_bodies = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"link{i}") for i in range(1, 7)]
        self.floor = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._base = {k: getattr(self.m, k).copy() for k in
                      ("body_mass", "body_inertia", "dof_frictionloss", "dof_damping", "dof_armature",
                       "actuator_gainprm", "actuator_biasprm")}
        self.p = Params()
        self.apply(self.p)

    # ---------- parameters ----------
    def apply(self, p: Params) -> None:
        m, b = self.m, self._base
        self.p = p
        m.body_mass[:] = b["body_mass"]
        m.body_inertia[:] = b["body_inertia"]
        for i, bid in enumerate(self.link_bodies):
            m.body_mass[bid] = b["body_mass"][bid] * p.mass_scale[i]
            m.body_inertia[bid] = b["body_inertia"][bid] * p.mass_scale[i]
        self._set_payload(m, p.payload)
        self._set_payload(self.nom, p.payload_ff)
        m.dof_frictionloss[:] = b["dof_frictionloss"] * p.fric_scale
        m.dof_damping[:] = b["dof_damping"] * p.damp_scale
        m.dof_armature[:] = b["dof_armature"] * p.arm_scale
        m.actuator_gainprm[:N, 0] = self.kp * p.kp_scale
        m.actuator_biasprm[:N, 1] = -self.kp * p.kp_scale
        m.actuator_biasprm[:N, 2] = -self.kd * p.kd_scale

    def _set_payload(self, m, mass):
        mass = max(mass, 1e-3)
        m.body_mass[self.payload_body] = mass
        # a 6 cm cube-ish camera
        m.body_inertia[self.payload_body] = mass * 0.06 ** 2 / 6.0

    # ---------- state ----------
    def reset(self, q: np.ndarray, dq: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = q
        self.d.qvel[:] = 0.0 if dq is None else dq
        mujoco.mj_forward(self.m, self.d)
        self.t = 0.0
        hist_len = max(self.p.obs_delay, 1) + 2
        self.hist = deque([(self.d.qpos.copy(), self.d.qvel.copy())] * hist_len, maxlen=hist_len)
        self.pending = deque()             # (ms remaining, ctrl vector)
        self.push = np.zeros(3)
        self.push_left = 0.0
        self.contact = False
        self.tau_last = np.zeros(N)
        g = self.gravity_ff(q)
        self._set_ctrl(q, np.zeros(N), g)
        self.cmd_q = q.copy()

    def _set_ctrl(self, q_cmd, dq_cmd, tau_ff):
        self.d.ctrl[:N] = q_cmd
        self.d.ctrl[N:] = self.kd * self.p.kd_scale * dq_cmd + tau_ff

    def gravity_ff(self, q_meas: np.ndarray) -> np.ndarray:
        """What the real executor sends: gravity_scale · g_nominal(q_measured)."""
        return self.gscale * self._gravity(self.nom, self.nd, q_meas)

    @staticmethod
    def _gravity(m, d, q):
        d.qpos[:] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        out = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, out)
        return out

    def _true_gravity_error(self, q):
        p = self.p
        if np.all(p.grav_k == 1.0) and np.all(p.grav_off == 0.0):
            return np.zeros(N)
        tmp = getattr(self, "_td", None) or mujoco.MjData(self.m)
        self._td = tmp
        g0 = self._gravity(self.m, tmp, q)
        g1 = self._gravity(self.m, tmp, q + p.grav_off)
        return g0 - p.grav_k * g1   # added as qfrc_applied: true gravity becomes k·g(q+off)

    def measure(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.p
        q, dq = self.hist[-1 - min(p.obs_delay, len(self.hist) - 1)]
        q = q + p.zero_err + self.rng.normal(0, p.q_noise, N) if p.q_noise else q + p.zero_err
        dq = dq + self.rng.normal(0, p.dq_noise, N) if p.dq_noise else dq.copy()
        if p.quantise:
            q = np.round(q / (2 * P_MAX / 65535)) * (2 * P_MAX / 65535)
            vs = 2 * V_MAX / 4095
            dq = np.round(dq / vs) * vs
        return q, dq

    # ---------- one 5 ms cycle ----------
    def cycle(self, q_cmd: np.ndarray, dq_cmd: np.ndarray, tau_extra: np.ndarray | None = None,
              q_meas: np.ndarray | None = None) -> None:
        """Send one command, as the executor would, and advance 5 ms."""
        if q_meas is None:
            q_meas, _ = self.measure()
        tau_ff = self.gravity_ff(q_meas)
        if tau_extra is not None:
            tau_ff = tau_ff + tau_extra
        ctrl = np.concatenate([q_cmd, self.kd * self.p.kd_scale * dq_cmd + tau_ff])
        self.pending.append([self.p.act_delay, ctrl])
        self.cmd_q = np.asarray(q_cmd, float).copy()
        self.d.qfrc_applied[:] = self._true_gravity_error(self.d.qpos.copy())
        self._update_push()
        for _ in range(self.sub):
            while self.pending and self.pending[0][0] <= 0:
                self.d.ctrl[:] = self.pending.popleft()[1]
            mujoco.mj_step(self.m, self.d)
            for item in self.pending:
                item[0] -= self.ms_per_step
            self.hist.append((self.d.qpos.copy(), self.d.qvel.copy()))
        self.contact = self.d.ncon > 0 or self.in_collision(self.d.qpos)
        self.tau_last = self.d.qfrc_actuator.copy()
        self.t += self.ctrl_dt

    def _update_push(self):
        p = self.p
        self.d.xfrc_applied[:] = 0.0
        if self.push_left > 0:
            self.push_left -= self.ctrl_dt
        elif p.push_prob > 0 and self.rng.random() < p.push_prob * self.ctrl_dt:
            v = self.rng.normal(size=3)
            self.push = v / np.linalg.norm(v) * self.rng.uniform(0.3, 1.0) * p.push_force
            self.push_left = self.rng.uniform(0.1, 0.4)
        if self.push_left > 0:
            self.d.xfrc_applied[self.payload_body, :3] = self.push

    # ---------- helpers ----------
    def tool_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.d.site_xpos[self.tool].copy(), self.d.site_xmat[self.tool].reshape(3, 3).copy()

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.nd
        d.qpos[:] = q
        mujoco.mj_kinematics(self.nom, d)
        return d.site_xpos[self.tool].copy(), d.site_xmat[self.tool].reshape(3, 3).copy()

    def in_collision(self, q: np.ndarray) -> bool:
        """Any contact at this pose: CAD convex pieces, the floor, reBot_cine's planner pair rules."""
        d = self.cd
        d.qpos[:] = q
        mujoco.mj_kinematics(self.chk, d)
        mujoco.mj_collision(self.chk, d)
        return d.ncon > 0
