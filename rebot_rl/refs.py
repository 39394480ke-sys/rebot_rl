"""Reference trajectories, sampled at the 5 ms control rate: q, dq, ddq (and tool pose for scoring).

Kinds:
- circle / eight: tool0 draws a circle or a figure eight in a vertical plane, orientation held; joint
  angles from damped least-squares IK on the nominal model.
- random: smooth sums of sines around a random collision-free pose, scaled to the speed/accel limits.
- shot: the 6-joint camera moves saved in reBot_cine projects (data/refs/shots_rebot.json), node to node
  with quintic segments timed by v_max / a_max (cine's own planner is richer; this keeps only its limits).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .sim import ArmSim

ROOT = Path(__file__).resolve().parents[1]
DT = 0.005


@dataclass
class Ref:
    kind: str
    q: np.ndarray     # (T, 6)
    dq: np.ndarray
    ddq: np.ndarray
    pos: np.ndarray   # (T, 3) tool0
    rot: np.ndarray   # (T, 3, 3)

    @property
    def T(self) -> int:
        return len(self.q)


def _finish(sim: ArmSim, kind: str, q: np.ndarray) -> Ref:
    dq = np.gradient(q, DT, axis=0)
    ddq = np.gradient(dq, DT, axis=0)
    pos = np.empty((len(q), 3))
    rot = np.empty((len(q), 3, 3))
    for i, qi in enumerate(q):
        pos[i], rot[i] = sim.fk(qi)
    return Ref(kind, q, dq, ddq, pos, rot)


def safe_pose(sim: ArmSim, rng, margin=0.15, z_min=0.08, tries=2000) -> np.ndarray:
    lo, hi = sim.q_min + margin, sim.q_max - margin
    for _ in range(tries):
        q = rng.uniform(lo, hi)
        if sim.fk(q)[0][2] > z_min and not sim.in_collision(q) and _clear(sim, q):
            return q
    raise RuntimeError("no safe pose found")


def _clear(sim: ArmSim, q, dist=0.03) -> bool:
    """No collision with the boxes grown by `dist` (cheap proxy: also check small perturbations)."""
    for dq in (np.full(6, dist), -np.full(6, dist)):
        if sim.in_collision(q + dq):
            return False
    return True


def path_ok(sim: ArmSim, q: np.ndarray, every=8) -> bool:
    if np.any(q < sim.q_min) or np.any(q > sim.q_max):
        return False
    for qi in q[::every]:
        if sim.in_collision(qi) or sim.fk(qi)[0][2] < sim.cfg["z_min"] + 0.03:
            return False
    return True


def _limits(sim):
    return np.array(sim.cfg["v_max"]), np.array(sim.cfg["a_max"])


def random_ref(sim: ArmSim, rng, duration: float, speed: float = 1.0) -> Ref:
    v_max, a_max = _limits(sim)
    t = np.arange(0, duration, DT)
    for _ in range(200):
        qc = safe_pose(sim, rng, margin=0.4)
        q = np.tile(qc, (len(t), 1))
        for _k in range(3):
            f = rng.uniform(0.08, 0.5, 6)
            ph = rng.uniform(0, 2 * np.pi, 6)
            amp = rng.uniform(0.05, 0.6, 6)
            q = q + amp * np.sin(2 * np.pi * f * t[:, None] + ph)
        # start at rest: blend in over the first second
        w = np.clip(t / 1.0, 0, 1)[:, None]
        w = w * w * (3 - 2 * w)
        q = qc + (q - qc) * w
        q = q - (q[0] - qc)
        dq = np.gradient(q, DT, axis=0)
        ddq = np.gradient(dq, DT, axis=0)
        s = max(np.max(np.abs(dq) / (v_max * speed)), np.sqrt(np.max(np.abs(ddq) / (a_max * speed))), 1e-6)
        q = qc + (q - qc) / max(s, 1.0) * rng.uniform(0.6, 1.0)
        if path_ok(sim, q):
            return _finish(sim, "random", q)
    raise RuntimeError("random_ref failed")


def ik(sim: ArmSim, q0, pos, rot, iters=60):
    m, d = sim.nom, sim.nd
    q = q0.copy()
    jacp = np.zeros((3, 6))
    jacr = np.zeros((3, 6))
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p = d.site_xpos[sim.tool]
        R = d.site_xmat[sim.tool].reshape(3, 3)
        ep = pos - p
        er = 0.5 * (np.cross(R[:, 0], rot[:, 0]) + np.cross(R[:, 1], rot[:, 1]) + np.cross(R[:, 2], rot[:, 2]))
        e = np.concatenate([ep, er * 0.2])
        if np.linalg.norm(e) < 1e-6:
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, sim.tool)
        Jm = np.vstack([jacp, jacr * 0.2])
        q = q + Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-4 * np.eye(6), e)
    return q, np.linalg.norm(e)


def shape_ref(sim: ArmSim, rng, kind: str, duration: float, speed: float = 1.0) -> Ref:
    v_max, a_max = _limits(sim)
    t = np.arange(0, duration, DT)
    for _ in range(100):
        q0 = safe_pose(sim, rng, margin=0.5, z_min=0.15)
        p0, R0 = sim.fk(q0)
        r = rng.uniform(0.03, 0.10)
        period = rng.uniform(2.5, 6.0)
        th = rng.uniform(0, np.pi)            # plane through world z, rotated about z
        u = np.array([np.cos(th), np.sin(th), 0.0])
        w = np.array([0.0, 0.0, 1.0])
        ramp = np.clip(t / 1.0, 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        phase = 2 * np.pi * np.cumsum(ramp) * DT / period
        if kind == "circle":
            off = r * (np.cos(phase)[:, None] - 1) * u + r * np.sin(phase)[:, None] * w
        else:
            off = r * np.sin(phase)[:, None] * u + 0.5 * r * np.sin(2 * phase)[:, None] * w
        q = np.empty((len(t), 6))
        qi = q0
        ok = True
        for i in range(len(t)):
            qi, err = ik(sim, qi, p0 + off[i], R0, iters=20 if i else 60)
            if err > 1e-3:
                ok = False
                break
            q[i] = qi
        if not ok:
            continue
        dq = np.gradient(q, DT, axis=0)
        ddq = np.gradient(dq, DT, axis=0)
        if np.any(np.abs(dq) > v_max * speed * 1.05) or np.any(np.abs(ddq) > a_max * speed * 2.0):
            continue
        if path_ok(sim, q):
            return _finish(sim, kind, q)
    raise RuntimeError(f"{kind} ref failed")


def quintic_path(nodes: list[np.ndarray], dwell: list[float], v_max, a_max, speed=1.0) -> np.ndarray:
    out = [nodes[0][None, :]]
    for a, b, dw in zip(nodes[:-1], nodes[1:], dwell[:-1]):
        if dw > 0:
            out.append(np.tile(a, (int(dw / DT), 1)))
        dlt = np.abs(b - a)
        T = max(np.max(1.875 * dlt / (v_max * speed)), np.max(np.sqrt(5.774 * dlt / (a_max * speed))), 0.2)
        s = np.arange(DT, T + 1e-9, DT) / T
        h = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        out.append(a + (b - a) * h[:, None])
    out.append(np.tile(nodes[-1], (int(0.5 / DT), 1)))
    return np.vstack(out)


def load_shots() -> list[dict]:
    return json.load(open(ROOT / "data" / "refs" / "shots_rebot.json"))


def shot_ref(sim: ArmSim, shot: dict, speed: float = 1.0) -> Ref:
    v_max, a_max = _limits(sim)
    nodes = [np.clip(np.array(q), sim.q_min, sim.q_max) for q in shot["q"]]
    q = quintic_path(nodes, shot.get("dwell", [0] * len(nodes)), v_max, a_max, speed)
    q = np.vstack([np.tile(q[0], (int(0.3 / DT), 1)), q])
    return _finish(sim, "shot", q)


def sample_ref(sim: ArmSim, rng, duration=6.0, speed=1.0, kinds=("random", "circle", "eight")) -> Ref:
    kind = kinds[rng.integers(len(kinds))]
    if kind == "random":
        return random_ref(sim, rng, duration, speed)
    return shape_ref(sim, rng, kind, duration, speed)


def build_bank(n: int, seed: int, duration=6.0, speed=1.0, kinds=("random", "circle", "eight")) -> list[Ref]:
    sim = ArmSim(seed=seed)
    rng = np.random.default_rng(seed)
    bank = []
    while len(bank) < n:
        try:
            bank.append(sample_ref(sim, rng, duration, speed, kinds))
        except RuntimeError:
            pass
    return bank


def save_bank(bank: list[Ref], path: Path) -> None:
    np.savez_compressed(path, kinds=np.array([r.kind for r in bank]),
                        **{f"q{i}": r.q for i, r in enumerate(bank)})


def load_bank(path: Path, sim: ArmSim | None = None) -> list[Ref]:
    sim = sim or ArmSim()
    z = np.load(path)
    kinds = z["kinds"]
    return [_finish(sim, str(kinds[i]), z[f"q{i}"]) for i in range(len(kinds))]
