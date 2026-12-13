"""V0 video: a real PD sweep (logged angles, replayed kinematically) next to the simulator running the
same PD command with the identified friction and gravity, plus the angle traces. 8× speed.

python scripts/render_v0.py [--joint joint3]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import yaml  # noqa: E402

from rebot_rl.render import Panel, _font, caption, label, write  # noqa: E402
from sysid import ARMATURE, J, load_sweeps, replay  # noqa: E402


def strip(w, h, t, series, colors, names, k):
    im = Image.new("RGB", (w, h), (250, 250, 252))
    dr = ImageDraw.Draw(im)
    l, r, tp, b = 70, w - 20, 12, h - 34
    lo = min(s.min() for s in series) - 0.05
    hi = max(s.max() for s in series) + 0.05
    f = _font(16)
    for y in np.linspace(lo, hi, 5):
        py = b - (b - tp) * (y - lo) / (hi - lo)
        dr.line([l, py, r, py], fill=(225, 225, 230))
        dr.text((8, py - 9), f"{y:+.2f}", font=f, fill=(90, 90, 100))
    T = t[-1]
    for s, c in zip(series, colors):
        idx = np.arange(0, k + 1, 3)
        pts = [(l + (r - l) * t[i] / T, b - (b - tp) * (s[i] - lo) / (hi - lo)) for i in idx]
        if len(pts) > 1:
            dr.line(pts, fill=c, width=2)
    x = l + (r - l) * t[k] / T
    dr.line([x, tp, x, b], fill=(60, 60, 70))
    dr.text((l, b + 8), f"关节角 (rad)   真机时间 {t[k]:5.1f} s / {T:.0f} s（8 倍速）", font=f, fill=(40, 40, 50))
    xx = w - 20
    for nm, c in reversed(list(zip(names, colors))):
        xx -= dr.textlength(nm, font=f) + 34
        dr.rectangle([xx, b + 12, xx + 20, b + 18], fill=c)
        dr.text((xx + 26, b + 6), nm, font=f, fill=(40, 40, 50))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="joint3")
    a = ap.parse_args()
    name = a.joint
    sw = load_sweeps()[name]
    s = yaml.safe_load(open(ROOT / "config" / "sysid.yaml"))
    j = J[name]
    sim_q = replay(sw, name, s["frictionloss"][j], s["damping"][j], s["grav_k"][j], s["grav_off"][j], ARMATURE[j])
    nof_q = replay(sw, name, 0.0, 0.0, s["grav_k"][j], s["grav_off"][j], ARMATURE[j])
    q_real = sw["q6"]
    q_sim = q_real.copy()
    q_sim[:, j] = sim_q
    t = sw["t"]
    panels = [Panel(w=640, h=480, lookat=(-0.12, 0, 0.22), distance=1.45, azimuth=90, elevation=-10) for _ in range(2)]
    frames = []
    step_s = 8.0 / 30.0                         # 8× speed at 30 fps
    times = np.arange(0, t[-1], step_s)
    for tt in times:
        k = int(np.searchsorted(t, tt))
        k = min(k, len(t) - 1)
        e = (sim_q[k] - sw["q"][k]) * 1000
        left = label(panels[0].frame(q_real[k]), [f"{name} = {sw['q'][k]:+.3f} rad", f"PD 目标 {sw['tgt'][k]:+.3f} rad"],
                     "真机记录（2026-11-17 PD 扫描）")
        right = label(panels[1].frame(q_sim[k]), [f"{name} = {sim_q[k]:+.3f} rad", f"和真机差 {e:+6.1f} mrad"],
                      "仿真：同样的 PD 指令 + 辨识的摩擦和重力")
        top = np.hstack([left, right])
        bot = strip(top.shape[1], 176, t, [sw["q"], sim_q, nof_q, sw["tgt"]],
                    [(30, 30, 35), (40, 150, 230), (230, 90, 70), (60, 170, 90)],
                    ["真机", "仿真（辨识后）", "仿真（不加摩擦）", "PD 目标"], k)
        frames.append(caption(np.vstack([top, bot]), f"V0 仿真对齐：{name} 单关节 PD 扫描（kp={sw['kp']:.0f}，不加前馈），其他关节锁住"))
    print(write(ROOT / "results" / "videos" / f"v0_sysid_{name}.mp4", frames, fps=30))


if __name__ == "__main__":
    main()
