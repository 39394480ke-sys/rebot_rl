"""V0 system identification from the real PD sweeps (data/real/pdsweep_*_cine2_*.json, 2026-11-17).

Step 1, quasi-static fit per swept joint (same form as Rebot's fit_sweeps.py, gravity from our MJCF):
    tau_pd ≈ k·g_j(q + off·e_j) + fc·sign(v) + fv·v + c
  tau_pd is the PD torque the motor was told to make (kp·(tgt − q) + kd·(vdes − v)); the motor's own
  torque feedback is fitted the same way as a cross-check.
Step 2, replay: every sweep is run again in the simulator with the logged PD command (no feed-forward),
  the other joints pinned to their logged angles, with and without the fitted friction; the simulated
  angle is compared with the real one.

Writes config/sysid.yaml (used by model.py and the sim's nominal "true arm") and results/v0_sysid.json/.png.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl.model import TRAIN_XML, build, load_cfg  # noqa: E402

J = {"joint2": 1, "joint3": 2, "joint4": 3}
QMAX_FIT = {"joint2": -0.3}   # j2 near the folded pose: data not clean (reBot_cine AGENTS.md)
ARMATURE = [0.024, 0.024, 0.024, 0.0011, 0.0011, 0.0011]  # rotor inertia × ratio², estimate, not identified


def load_sweeps():
    out = {}
    for f in sorted(glob.glob(str(ROOT / "data" / "real" / "pdsweep_*_cine2_*.json"))):
        d = json.load(open(f))
        s = d["samples"]
        out[d["joint"]] = {
            "file": Path(f).name, "kp": d["kp"], "kd": d["kd"],
            "t": np.array([x["t"] for x in s]) - s[0]["t"],
            "seg": np.array([x["seg"] for x in s]),
            "q6": np.array([x["q6"] for x in s]), "q": np.array([x["q"] for x in s]),
            "v": np.array([x["v"] for x in s]), "tgt": np.array([x["tgt"] for x in s]),
            "vdes": np.array([x["vdes"] for x in s]), "tau_pd": np.array([x["tau_pd"] for x in s]),
            "torq": np.array([x["torq"] for x in s]),
        }
    return out


def gravity(m, d, q6, j, off):
    g = np.empty(len(q6))
    for i, q in enumerate(q6):
        qq = q.copy()
        qq[j] += off
        d.qpos[:] = qq
        d.qvel[:] = 0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        r = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, r)
        g[i] = r[j]
    return g


def fit_static(m, d, sw, name):
    j = J[name]
    v, q = sw["v"], sw["q"]
    mask = np.abs(v) > 0.02
    if name in QMAX_FIT:
        mask &= q < QMAX_FIT[name]
    best = None
    for src in ("tau_pd", "torq"):
        y = sw[src][mask]
        for off in np.linspace(-0.15, 0.15, 61):
            g = gravity(m, d, sw["q6"][mask], j, off)
            A = np.stack([g, np.sign(v[mask]), v[mask], np.ones(mask.sum())], 1)
            x, *_ = np.linalg.lstsq(A, y, rcond=None)
            rms = float(np.sqrt(np.mean((A @ x - y) ** 2)))
            r = {"src": src, "off": float(off), "k": float(x[0]), "fc": float(x[1]), "fv": float(x[2]),
                 "c": float(x[3]), "rms": rms, "n": int(mask.sum())}
            if best is None or (src, rms) < (best.get(src, {}).get("src", src), best.get(src, {}).get("rms", 1e9)):
                best = best or {}
                if src not in best or rms < best[src]["rms"]:
                    best[src] = r
    return best


def replay(sw, name, fc, fv, k, off, arm):
    """Simulate the sweep with pure PD (logged command), other joints pinned. Returns sim q."""
    m = mujoco.MjModel.from_xml_path(str(TRAIN_XML))
    # no contacts: the sweeps were done in clear poses; the boxes are conservative
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    d = mujoco.MjData(m)
    td = mujoco.MjData(m)
    j = J[name]
    m.dof_frictionloss[:] = 0
    m.dof_damping[:] = 0
    m.dof_frictionloss[j] = fc
    m.dof_damping[j] = fv
    m.dof_armature[j] = arm
    m.actuator_gainprm[:6, 0] = 3000.0     # other joints: locked by a stiff PD (the real ones were held too)
    m.actuator_biasprm[:6, :] = 0
    m.actuator_biasprm[:6, 1] = -3000.0
    m.actuator_biasprm[:6, 2] = -40.0
    m.actuator_gainprm[j, 0] = sw["kp"]
    m.actuator_biasprm[j, 1] = -sw["kp"]
    m.actuator_biasprm[j, 2] = -sw["kd"]
    t, q6, tgt, vdes = sw["t"], sw["q6"], sw["tgt"], sw["vdes"]
    d.qpos[:] = q6[0]
    m.jnt_range[:, 0] -= 1.0      # the stiff PD may overshoot a pinned joint at its range end
    m.jnt_range[:, 1] += 1.0
    mujoco.mj_forward(m, d)
    out = np.empty(len(t))
    dt = m.opt.timestep
    tt = 0.0
    for i in range(len(t)):
        t_next = t[i + 1] if i + 1 < len(t) else t[i] + 0.01
        out[i] = d.qpos[j]
        d.ctrl[j] = tgt[i]
        while tt < t_next:
            pinned = [a for a in range(6) if a != j]
            d.ctrl[pinned] = q6[i, pinned]
            # true gravity k·g(q + off): add (k·g(q+off) − g(q)) as applied force, opposite sign of bias
            g0 = gravity(m, td, d.qpos[None, :].copy(), j, 0.0)[0]
            g1 = gravity(m, td, d.qpos[None, :].copy(), j, off)[0]
            d.qfrc_applied[:] = 0
            d.qfrc_applied[j] = g0 - k * g1
            d.ctrl[6 + j] = sw["kd"] * vdes[i]
            mujoco.mj_step(m, d)
            tt += dt
    return out


def main():
    cfg = load_cfg()
    cfg["sysid"] = None
    build(False, cfg)          # model without previous sysid values
    m = mujoco.MjModel.from_xml_path(str(TRAIN_XML))
    d = mujoco.MjData(m)
    sweeps = load_sweeps()
    fits, rep = {}, {}
    for name, sw in sweeps.items():
        f = fit_static(m, d, sw, name)
        fits[name] = f
        p = f["tau_pd"]
        print(f"{name}: tau_pd fit k={p['k']:.3f} off={p['off']:+.3f} fc={p['fc']:.3f} fv={p['fv']:.3f} "
              f"c={p['c']:+.3f} rms={p['rms']:.3f} | torq fit k={f['torq']['k']:.3f} off={f['torq']['off']:+.3f} "
              f"fc={f['torq']['fc']:.3f}")
    # Replay, downsampled to keep it quick: segments 0..5, every sample (100 Hz)
    for name, sw in sweeps.items():
        p = fits[name]["tau_pd"]
        j = J[name]
        q_real = sw["q"]
        res = {}
        for label, args in {
            "fitted": (p["fc"], max(p["fv"], 0.0), p["k"], p["off"], ARMATURE[j]),
            "no_friction": (0.0, 0.0, p["k"], p["off"], ARMATURE[j]),
            "model_as_is": (p["fc"], max(p["fv"], 0.0), 1.0, 0.0, ARMATURE[j]),
        }.items():
            qs = replay(sw, name, *args)
            err = qs - q_real
            res[label] = {"rms_rad": float(np.sqrt(np.mean(err ** 2))), "max_rad": float(np.max(np.abs(err)))}
            res[label + "_trace"] = qs
        rep[name] = res
        print(name, {k: v for k, v in res.items() if not k.endswith("_trace")})

    # ---- write sysid.yaml ----
    fc = [0.6, 0, 0, 0, 0.14, 0.14]
    fv = [0.05, 0, 0, 0, 0.02, 0.02]
    gk, go = [1.0] * 6, [0.0] * 6
    for name, j in J.items():
        p = fits[name]["tau_pd"]
        fc[j], fv[j], gk[j], go[j] = p["fc"], max(p["fv"], 0.0), p["k"], p["off"]
    out = {
        "source": "data/real/pdsweep_*_cine2_* (2026-11-17), fitted by scripts/sysid.py",
        "frictionloss": [round(x, 4) for x in fc],
        "damping": [round(x, 4) for x in fv],
        "armature": ARMATURE,
        "grav_k": [round(x, 4) for x in gk],
        "grav_off": [round(x, 4) for x in go],
        "notes": {
            "joint1": "no sweep (vertical axis): friction guessed 0.6 N·m, randomised widely",
            "joint5_6": "no sweep: friction taken from joint4 (same DM4310 motor)",
            "armature": "not identifiable from slow sweeps; rotor inertia × ratio² estimate, randomised 0.5–2×",
            "grav_k_off": "the true arm's gravity = k·g_model(q + off), used as the nominal true arm in sim. "
                          "The zero offsets were re-read on the real arm on 2026-11-22, after these sweeps, so off "
                          "is only partly encoder zero; it is randomised around this value.",
        },
    }
    (ROOT / "config" / "sysid.yaml").write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    build(False)
    build(True)
    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)
    json.dump({"fits": fits, "replay": {n: {k: v for k, v in r.items() if not k.endswith("_trace")}
                                        for n, r in rep.items()}},
              open(res_dir / "v0_sysid.json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(sweeps), 1, figsize=(11, 3.2 * len(sweeps)))
    for ax, (name, sw) in zip(np.atleast_1d(axes), sweeps.items()):
        ax.plot(sw["t"], sw["q"], "k", lw=1.2, label="real")
        ax.plot(sw["t"], rep[name]["fitted_trace"], "C0", lw=0.9, label="sim, fitted friction + gravity")
        ax.plot(sw["t"], rep[name]["no_friction_trace"], "C3", lw=0.7, alpha=0.7, label="sim, no friction")
        ax.plot(sw["t"], sw["tgt"], "C2--", lw=0.6, label="PD target")
        ax.set_title(f"{name}  replay rms: fitted {rep[name]['fitted']['rms_rad']*1000:.1f} mrad, "
                     f"no friction {rep[name]['no_friction']['rms_rad']*1000:.1f} mrad")
        ax.set_ylabel("rad")
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(res_dir / "v0_sysid_replay.png", dpi=110)
    print("wrote config/sysid.yaml, results/v0_sysid.json, results/v0_sysid_replay.png")


if __name__ == "__main__":
    main()
