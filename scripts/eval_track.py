"""V2/V3 evaluation: A (cine today), B (model feed-forward), and RL residual policies on B, same
references, same randomised arms, same noise seeds.

python scripts/eval_track.py --policies v2_track,v3_robust [--n 60]
Conditions:
  nominal      the identified arm (sysid), no payload
  randomised   V3 training ranges (masses ±15 %, friction ×0.6–1.65, delays, noise, kp/kd errors,
               payload 0–0.3 kg with ±30 % calibration error)
  hard         1.5× the training ranges, payload up to 0.5 kg (outside training)
  push         randomised + 15 N pushes on the camera
Policy latency: 1 cycle by default (as deployed). osc = RMS of the error minus its 0.2 s moving
average: high-frequency shake, what a camera shows as vibration.
References: 120 held-out generated ones (test_bank) + the reBot_cine shots that pass the collision check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl import refs as R  # noqa: E402
from rebot_rl.control import nominal_params, random_params  # noqa: E402
from rebot_rl.envs import TrackEnv  # noqa: E402
from rebot_rl.policy import NumpyPolicy  # noqa: E402

CONDITIONS = ("nominal", "randomised", "hard", "push")


def params_for(sim, cond, rng):
    if cond == "nominal":
        return nominal_params(sim)
    if cond == "randomised":
        return random_params(sim, rng)
    if cond == "hard":
        return random_params(sim, rng, strength=1.5, payload_max=0.5)
    return random_params(sim, rng, push_force=15.0)


def run(env, ref, params, seed, policy=None, log=False):
    env.set_ref(ref)
    o, _ = env.reset(seed=seed, options={"params": params})
    pe, ae, acts, qs, tool, push = [], [], [], [], [], []
    term = False
    while True:
        a = policy(o) if policy is not None else np.zeros(6)
        o, r, term, trunc, info = env.step(a)
        pe.append(info["pos_err"])
        ae.append(info["ang_err"])
        acts.append(a)
        if log:
            qs.append(env.sim.d.qpos.copy())
            tool.append(env.sim.tool_pose()[0])
            push.append(env.sim.d.xfrc_applied[env.sim.payload_body, :3].copy())
        if term or trunc:
            break
    pe, ae = np.array(pe), np.array(ae)
    sm = np.convolve(pe, np.ones(20) / 20, "same")           # 0.2 s moving average
    osc = float(np.sqrt(np.mean((pe - sm)[20:-20] ** 2)) * 1000) if len(pe) > 60 else 0.0
    out = {"pos_rms_mm": float(np.sqrt(np.mean(pe ** 2)) * 1000), "pos_max_mm": float(pe.max() * 1000), "osc_mm": osc,
           "ang_rms_deg": float(np.degrees(np.sqrt(np.mean(ae ** 2)))), "failed": bool(term),
           "act_rate": float(np.sqrt(np.mean(np.diff(np.array(acts), axis=0) ** 2))) if len(acts) > 1 else 0.0}
    if log:
        out.update(q=np.array(qs), tool=np.array(tool), pe=pe, push=np.array(push))
    return out


def test_refs(sim, n):
    bank = R.load_bank(ROOT / "data/refs/test_bank.npz", sim)[:n]
    shots = []
    for sh in R.load_shots():
        r = R.shot_ref(sim, sh)
        if R.path_ok(sim, r.q):
            shots.append(r)
    return bank, shots


def summarise(rows):
    a = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    return {"pos_rms_mm_mean": float(a("pos_rms_mm").mean()), "pos_rms_mm_p90": float(np.percentile(a("pos_rms_mm"), 90)),
            "pos_max_mm_mean": float(a("pos_max_mm").mean()), "ang_rms_deg_mean": float(a("ang_rms_deg").mean()),
            "fail_rate": float(a("failed").mean()), "n": len(rows), "osc_mm_mean": float(a("osc_mm").mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="track_eval")
    ap.add_argument("--latency", type=int, default=1, help="policy latency in cycles (1 = as deployed)")
    a = ap.parse_args()
    envA = TrackEnv(base="A", bank=None, residual=False, seed=1, latency=a.latency)
    envB = TrackEnv(base="B", bank=None, residual=False, seed=1, latency=a.latency)
    envP = TrackEnv(base="B", bank=None, residual=True, seed=1, latency=a.latency)
    ctrls = {"A_cine": (envA, None), "B_model_ff": (envB, None)}
    for p in filter(None, a.policies.split(",")):
        ctrls[f"RL_{p}"] = (envP, NumpyPolicy(ROOT / "results" / "policies" / f"{p}.npz"))
    bank, shots = test_refs(envA.sim, a.n)
    print("refs:", len(bank), "generated,", len(shots), "cine shots")
    res = {}
    for cond in CONDITIONS:
        res[cond] = {}
        for subset, refs in (("generated", bank), ("shots", shots)):
            rng = np.random.default_rng(42)
            plist = [params_for(envA.sim, cond, rng) for _ in refs]
            for name, (env, pol) in ctrls.items():
                rows = [run(env, r, p.copy(), 9000 + i, pol) for i, (r, p) in enumerate(zip(refs, plist))]
                res[cond].setdefault(name, {})[subset] = summarise(rows)
                s = res[cond][name][subset]
                print(f"{cond:10s} {subset:9s} {name:18s} rms {s['pos_rms_mm_mean']:6.2f} mm  p90 {s['pos_rms_mm_p90']:6.2f}"
                      f"  max {s['pos_max_mm_mean']:6.2f}  ang {s['ang_rms_deg_mean']:5.2f}°  osc {s['osc_mm_mean']:.3f}  fail {s['fail_rate']:.2f}")
    json.dump(res, open(ROOT / "results" / f"{a.out}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
