"""V3.5: pre-hardware check of an exported policy, in a simulator setup it was NOT trained in.

- model: rebot_full.xml (CAD convex-hull collisions, 0.5 ms physics) instead of the box model at 1 ms
- arm: randomised at 1.3× the training ranges, payload up to 0.4 kg
- real-loop effects: 1-cycle policy latency, 2 % lost command frames, ±1 ms cycle jitter
- numpy-only policy (the exported npz) + SafetyLayer, exactly as deploy.py would run on the board
- fault tests: NaN or random full-scale policy output from a third of the way on, one 0.1 rad encoder glitch

Pass criteria (written before running):
  P1 no contact and no safety trip in normal runs
  P2 RL + safety beats B (lower RMS) in at least 70 % of normal runs, and not worse on average
  P3 garbage output → the safety layer trips, the arm stays within 0.05 rad (no contact) and ends on B
  P4 an encoder glitch does not cause a contact (a trip is allowed)
  P5 numpy inference < 0.5 ms on this Mac (the RDK X5 A55 is roughly 5–10× slower: budget 5 ms / 2)
python scripts/sim2sim.py --policy v3_robust [--n 40]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl import refs as R  # noqa: E402
from rebot_rl.control import random_params  # noqa: E402
from rebot_rl.deploy import DeployLoop  # noqa: E402
from rebot_rl.model import FULL_XML  # noqa: E402
from rebot_rl.policy import NumpyPolicy  # noqa: E402
from rebot_rl.sim import ArmSim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="v3_robust")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    sim = ArmSim(xml=FULL_XML, seed=0)
    pol = NumpyPolicy(ROOT / "results" / "policies" / f"{a.policy}.npz")
    bank = R.load_bank(ROOT / "data/refs/test_bank.npz", sim)[-a.n:]
    shots = [r for r in (R.shot_ref(sim, sh) for sh in R.load_shots()) if R.path_ok(sim, r.q)]
    refs = bank + shots
    rng = np.random.default_rng(7)
    plist = [random_params(sim, rng, strength=1.3, payload_max=0.4) for _ in refs]
    kw = dict(latency_cycles=1, miss_prob=0.02, jitter_sub=2)
    rl = DeployLoop(sim, pol, **kw)
    b = DeployLoop(sim, pol, use_policy=False, **kw)
    rows = []
    for i, (ref, p) in enumerate(zip(refs, plist)):
        r1 = rl.run(ref, p.copy(), seed=i, log=True)
        r0 = b.run(ref, p.copy(), seed=i, log=True)
        rows.append({"kind": ref.kind, "rl": r1["pos_rms_mm"], "b": r0["pos_rms_mm"], "rl_max": r1["pos_max_mm"],
                     "b_max": r0["pos_max_mm"], "contact": r1["contact"] or r0["contact"], "trip": r1["tripped"]})
        print(f"{i:3d} {ref.kind:7s} B {r0['pos_rms_mm']:6.2f}  RL {r1['pos_rms_mm']:6.2f} mm  trip={r1['tripped']}"
              f" contact={r1['contact']}")
    rl_e, b_e = np.array([r["rl"] for r in rows]), np.array([r["b"] for r in rows])
    # fault tests on 10 references
    faults = []
    for i, ref in enumerate(refs[:10]):
        p = plist[i].copy()
        kind = "nan" if i % 2 == 0 else "random"
        g = rl.run(ref, p.copy(), seed=100 + i, garbage_from=ref.T // 3, garbage=kind, log=True)
        e = rl.run(ref, p.copy(), seed=200 + i, glitch_at=ref.T // 2, log=True)
        faults.append({"garbage_kind": kind, "garbage_tripped": g["tripped"], "garbage_contact": g["contact"],
                       "garbage_max_joint_err": g["max_joint_err"], "garbage_rms_mm": g["pos_rms_mm"],
                       "glitch_tripped": e["tripped"], "glitch_contact": e["contact"]})
        print("fault", i, faults[-1])
    infer = np.array(rl.infer_s) * 1e3
    res = {
        "n_runs": len(rows),
        "B_rms_mm_mean": float(b_e.mean()), "RL_rms_mm_mean": float(rl_e.mean()),
        "RL_better_frac": float(np.mean(rl_e < b_e)),
        "contacts": int(sum(r["contact"] for r in rows)), "trips": int(sum(r["trip"] is not None for r in rows)),
        "infer_ms_median": float(np.median(infer)), "infer_ms_p99": float(np.percentile(infer, 99)),
        "faults": faults, "rows": rows,
    }
    res["P1"] = res["contacts"] == 0 and res["trips"] == 0
    res["P2"] = res["RL_better_frac"] >= 0.7 and res["RL_rms_mm_mean"] <= res["B_rms_mm_mean"]
    res["P3"] = all(f["garbage_tripped"] and not f["garbage_contact"] and f["garbage_max_joint_err"] < 0.05
                    for f in faults)
    res["P4"] = all(not f["glitch_contact"] for f in faults)
    res["P5"] = res["infer_ms_p99"] < 0.5
    print({k: res[k] for k in ("B_rms_mm_mean", "RL_rms_mm_mean", "RL_better_frac", "contacts", "trips",
                               "infer_ms_median", "infer_ms_p99", "P1", "P2", "P3", "P4", "P5")})
    json.dump(res, open(ROOT / "results" / f"v35_sim2sim_{a.policy}.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
