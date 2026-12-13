"""V3.5 video: the exported numpy policy + safety layer in the full-detail model (not trained on), real-loop
effects on. Left: normal run. Right: from a third of the way the policy output is replaced by random
full-scale values; the safety layer trips and ramps the residual out, leaving baseline B."""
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
from rebot_rl.render import Panel, caption, label, write  # noqa: E402
from render_track import strip  # noqa: E402

policy = sys.argv[1] if len(sys.argv) > 1 else "v3_robust"
from rebot_rl.sim import ArmSim  # noqa: E402
sim = ArmSim(xml=FULL_XML, seed=0)
pol = NumpyPolicy(ROOT / "results" / "policies" / f"{policy}.npz")
ref = R.shot_ref(sim, R.load_shots()[15])
p = random_params(sim, np.random.default_rng(3), strength=1.3, payload_max=0.4)
kw = dict(latency_cycles=1, miss_prob=0.02, jitter_sub=2)
normal = DeployLoop(sim, pol, **kw).run(ref, p.copy(), seed=1, log=True)
g_at = ref.T // 3
bad = DeployLoop(sim, pol, **kw).run(ref, p.copy(), seed=1, garbage_from=g_at, garbage="random", log=True)
base = DeployLoop(sim, pol, use_policy=False, **kw).run(ref, p.copy(), seed=1, log=True)
print("normal", normal["pos_rms_mm"], "garbage", bad["pos_rms_mm"], bad["tripped"], "B", base["pos_rms_mm"])
trip_k = int(np.argmax(bad["gain"] < 1.0))
c = ref.pos.mean(0)
look = 0.55 * c + 0.45 * np.array([0, 0, 0.2])
panels = [Panel(w=640, h=480, lookat=tuple(look), distance=1.0, azimuth=200, elevation=-15) for _ in range(2)]
frames = []
n = len(normal["q"])
for k in range(0, n, 3):
    kk = min(k, len(bad["q"]) - 1)
    kc = min(k + 1, ref.T - 1)
    m = [(ref.pos[kc], (0.1, 0.8, 0.3, 0.9), 0.007)]
    left = label(panels[0].frame(normal["q"][k], markers=m, trail=ref.pos[::6], trail_rgba=(0.1, 0.75, 0.3, 0.35)),
                 [f"误差 {normal['pe'][k] * 1000:5.2f} mm", "安全层：正常"], "正常部署：numpy 策略 + 安全层")
    if kk < g_at:
        st = "安全层：正常"
    elif bad["gain"][kk] >= 1.0:
        st = "策略输出已变成乱值"
    elif bad["gain"][kk] > 0:
        st = f"已触发（输出抖动），残差减到 {bad['gain'][kk] * 100:.0f}%"
    else:
        st = "已退回经典控制器 B（锁定）"
    right = label(panels[1].frame(bad["q"][kk], markers=m, trail=ref.pos[::6], trail_rgba=(0.1, 0.75, 0.3, 0.35)),
                  [f"误差 {bad['pe'][kk] * 1000:5.2f} mm", st], "故障注入：1/3 处起策略输出乱值")
    top = np.hstack([left, right])
    bot = strip(top.shape[1], 176, [bad["pe"][::2], base["pe"][::2], normal["pe"][::2]], ["故障注入", "只用 B", "正常 RL"],
                k // 2, n * 0.005,
                float(np.ceil(max(np.percentile(x["pe"], 99.5) for x in (normal, bad, base)) * 1000 * 1.15)))
    frames.append(caption(np.vstack([top, bot]),
                          "V3.5 部署前检查：没训练过的完整网格模型、参数偏差 1.3 倍、丢帧 2%、周期抖动 ±1 ms、策略延迟一个周期"))
frames += [frames[-1]] * 40
print(write(ROOT / "results" / "videos" / f"v35_safety_{policy}.mp4", frames, fps=67))
