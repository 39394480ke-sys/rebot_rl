"""V1 evaluation: export the reach policy to numpy, score it, render a video.

python scripts/eval_reach.py --run v1_reach [--episodes 300] [--video]
Writes results/policies/<run>.npz, results/<run>.json, results/videos/<run>.mp4
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl.envs import ReachEnv  # noqa: E402
from rebot_rl.policy import NumpyPolicy, export, torch_action  # noqa: E402


class Scripted:
    """Classical reach: damped least-squares Jacobian velocity control toward the target (same action space)."""

    def __init__(self, env):
        self.env = env

    def __call__(self, o):
        import mujoco
        e, s = self.env, self.env.sim
        p, _ = s.fk(e.qm)
        jp = np.zeros((3, 6))
        mujoco.mj_jacSite(s.nom, s.nd, jp, None, s.tool)
        v = jp.T @ np.linalg.solve(jp @ jp.T + 1e-3 * np.eye(3), 3.0 * (e.target - p))
        x = np.clip(v / e.v_max, -1, 1)
        return np.sign(x) * np.sqrt(np.abs(x))          # undo the env's squared action mapping


def episode(env, pol, seed, log=False):
    o, _ = env.reset(seed=seed)
    t_reach, qs, tool = None, [], []
    for k in range(env.steps):
        o, r, term, trunc, info = env.step(pol(o))
        if log:
            qs.append(env.sim.d.qpos.copy())
            tool.append(env.sim.tool_pose()[0])
        if t_reach is None and info["dist"] < 0.005:
            t_reach = (k + 1) * 0.01
        if term or trunc:
            break
    return {"success": info["success"], "final_mm": info["dist"] * 1000, "t_reach": t_reach,
            "contact": bool(term), "d0_mm": env.d0 * 1000}, qs, tool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1_reach")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--video-only", action="store_true")
    a = ap.parse_args()
    npz = export(ROOT / "runs" / a.run, ROOT / "results" / "policies" / f"{a.run}.npz",
                 meta={"task": "reach", "obs_dim": 43, "act": "a, joint velocity = v_max·a·|a|", "rate_hz": 100})
    pol = NumpyPolicy(npz)
    if a.video_only:
        a.episodes = 0
    # numpy export == SB3
    env = ReachEnv(seed=7)
    o, _ = env.reset(seed=7)
    diff = float(np.max(np.abs(pol(o) - torch_action(ROOT / "runs" / a.run, o))))
    print("numpy vs torch max |Δa|", diff)
    out = {"export_check_max_abs_diff": diff, "scripted": {}}
    cases = (("rl", "nominal", False), ("rl", "randomised", True),
             ("scripted", "nominal", False), ("scripted", "randomised", True))
    for who, name, dr in cases if a.episodes else ():
        env = ReachEnv(dr=dr, seed=123)
        p_ = pol if who == "rl" else Scripted(env)
        res = [episode(env, p_, 50000 + i)[0] for i in range(a.episodes)]
        tr = [r["t_reach"] for r in res if r["t_reach"] is not None]
        tgt = out if who == "rl" else out["scripted"]
        tgt[name] = {
            "episodes": a.episodes,
            "success_rate": float(np.mean([r["success"] for r in res])),
            "reached_5mm_rate": float(np.mean([r["t_reach"] is not None for r in res])),
            "contact_rate": float(np.mean([r["contact"] for r in res])),
            "final_mm_median": float(np.median([r["final_mm"] for r in res])),
            "final_mm_p95": float(np.percentile([r["final_mm"] for r in res], 95)),
            "t_reach_median_s": float(np.median(tr)) if tr else None,
            "start_dist_mm_median": float(np.median([r["d0_mm"] for r in res])),
        }
        print(who, name, tgt[name])
    if a.episodes:
        json.dump(out, open(ROOT / "results" / f"{a.run}.json", "w"), indent=1)

    if a.video:
        from rebot_rl.render import Panel, caption, label, write
        env = ReachEnv(seed=3)
        panel = Panel(w=960, h=640, lookat=(0.0, 0.0, 0.3), distance=1.75, azimuth=135, elevation=-24)
        frames = []
        for i in range(8):
            r, qs, tool = episode(env, pol, 777 + i, log=True)
            for k in range(0, len(qs), 2):
                img = panel.frame(qs[k], markers=[(env.target, (0.95, 0.15, 0.1, 0.9), 0.012)],
                                  trail=tool[max(0, k - 150):k + 1:3], trail_rgba=(0.1, 0.5, 0.95, 0.6))
                dist = np.linalg.norm(env.target - tool[k]) * 1000
                status = "" if k < len(qs) - 2 else ("  已到达，停稳" if r["success"] else ("  碰撞，结束" if r["contact"] else "  未到达"))
                img = label(img, [f"第 {i + 1} 个目标   距离 {dist:6.1f} mm{status}", f"时间 {k * 0.01:4.2f} s"],
                            "V1：PPO 控制末端到达随机目标点（红球）")
                frames.append(caption(img, "仿真：真机 MIT 控制律 + 实测摩擦 / 重力误差 + 延迟与量化；策略 100 Hz，纯 numpy 推理"))
            frames += [frames[-1]] * 15
        print(write(ROOT / "results" / "videos" / f"{a.run}.mp4", frames, fps=50))


if __name__ == "__main__":
    main()
