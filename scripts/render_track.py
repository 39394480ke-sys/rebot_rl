"""Side-by-side tracking video: A (cine today) | B (model feed-forward) | B + RL residual, with an
error-vs-time strip under the panels (mm-level differences are invisible in the 3-D view).

python scripts/render_track.py --policy v2_track --ref eight --cond nominal --title "..." --out v2_track
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl import refs as R  # noqa: E402
from rebot_rl.envs import TrackEnv  # noqa: E402
from rebot_rl.policy import NumpyPolicy  # noqa: E402
from rebot_rl.render import Panel, _font, caption, label, write  # noqa: E402
from scripts.eval_track import params_for, run  # noqa: E402

COLORS = [(220, 70, 60), (240, 160, 30), (40, 150, 230)]


def strip(w, h, series, names, k, t_total, ymax):
    im = Image.new("RGB", (w, h), (250, 250, 252))
    dr = ImageDraw.Draw(im)
    l, r, t, b = 70, w - 20, 14, h - 34
    f = _font(16)
    for y in np.arange(0, ymax + 1e-9, ymax / 4 if ymax < 4 else max(1, round(ymax / 4))):
        py = b - (b - t) * y / ymax
        dr.line([l, py, r, py], fill=(225, 225, 230))
        dr.text((8, py - 9), f"{y:.0f} mm" if abs(y - round(y)) < 1e-6 else f"{y:.1f} mm", font=f, fill=(90, 90, 100))
    n = max(len(s) for s in series)
    for s, c in zip(series, COLORS):
        pts = [(l + (r - l) * i / max(n - 1, 1), b - (b - t) * min(v * 1000, ymax) / ymax) for i, v in enumerate(s[:k + 1])]
        if len(pts) > 1:
            dr.line(pts, fill=c, width=3)
    x = l + (r - l) * k / max(n - 1, 1)
    dr.line([x, t, x, b], fill=(60, 60, 70), width=1)
    dr.text((l, b + 8), f"末端位置误差（真实值）  t = {k * 0.01:4.2f} s / {t_total:.1f} s", font=f, fill=(40, 40, 50))
    xx = w - 20
    for nm, c in reversed(list(zip(names, COLORS))):
        tw = dr.textlength(nm, font=f)
        xx -= tw + 34
        dr.rectangle([xx, b + 12, xx + 20, b + 18], fill=c)
        dr.text((xx + 26, b + 6), nm, font=f, fill=(40, 40, 50))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--ref", default="eight")          # eight | circle | random | shot:<index> | bank:<index>
    ap.add_argument("--cond", default="nominal")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--title", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ymax", type=float, default=0)
    a = ap.parse_args()

    envA = TrackEnv(base="A", bank=None, residual=False, seed=1)
    envB = TrackEnv(base="B", bank=None, residual=False, seed=1)
    envP = TrackEnv(base="B", bank=None, residual=True, seed=1)
    sim = envA.sim
    rng = np.random.default_rng(a.seed)
    if a.ref.startswith("shot:"):
        ref = R.shot_ref(sim, R.load_shots()[int(a.ref[5:])], a.speed)
    elif a.ref.startswith("bank:"):
        ref = R.load_bank(ROOT / "data/refs/test_bank.npz", sim)[int(a.ref[5:])]
    else:
        ref = R.sample_ref(sim, rng, 7.0, a.speed, (a.ref,))
    params = params_for(sim, a.cond, np.random.default_rng(a.seed + 100))
    pol = NumpyPolicy(ROOT / "results" / "policies" / f"{a.policy}.npz")
    names = ["A cine 现在", "B 模型前馈", "B + RL 残差"]
    runs = [run(envA, ref, params.copy(), 9000, None, log=True), run(envB, ref, params.copy(), 9000, None, log=True),
            run(envP, ref, params.copy(), 9000, pol, log=True)]
    for nm, rr in zip(names, runs):
        print(nm, f"rms {rr['pos_rms_mm']:.2f} mm max {rr['pos_max_mm']:.2f} mm")
    c = ref.pos.mean(0)
    # look roughly along the normal of the path's plane, from the side away from the base
    w_, v_ = np.linalg.eigh(np.cov((ref.pos - c).T))
    nrm = v_[:, 0]
    nrm[2] = 0
    if np.linalg.norm(nrm) < 1e-3:
        nrm = np.array([c[0], c[1], 0.0])
    nrm /= np.linalg.norm(nrm)
    if np.dot(nrm, np.array([-c[0], -c[1], 0.0])) < 0:
        nrm = -nrm
    az = float(np.degrees(np.arctan2(nrm[1], nrm[0]))) + 30.0
    look = 0.55 * c + 0.45 * np.array([0, 0, 0.2])
    panels = [Panel(w=520, h=460, lookat=tuple(look), distance=1.0, azimuth=az, elevation=-15) for _ in range(3)]
    ymax = a.ymax or float(np.ceil(max(np.percentile(rr["pe"], 99.5) for rr in runs) * 1000 * 1.15))
    ref_trail = ref.pos[::6]
    frames = []
    n = max(len(rr["q"]) for rr in runs)
    for k in range(0, n, 2):
        row = []
        for p, nm, rr in zip(panels, names, runs):
            kk = min(k, len(rr["q"]) - 1)
            kc = min(2 * (kk + 1), ref.T - 1)
            img = p.frame(rr["q"][kk], markers=[(ref.pos[kc], (0.1, 0.8, 0.3, 0.9), 0.007)], trail=ref_trail,
                          trail_rgba=(0.1, 0.75, 0.3, 0.35), push=(rr["tool"][kk], rr["push"][kk]))
            pe = rr["pe"][kk] * 1000
            img = label(img, [f"误差 {pe:5.2f} mm", f"均方根 {rr['pos_rms_mm']:.2f} mm"], nm)
            row.append(img)
        top = np.hstack(row)
        bot = strip(top.shape[1], 172, [rr["pe"] for rr in runs], names, k, n * 0.01, ymax)
        frame = caption(np.vstack([top, bot]), a.title)
        if a.note:
            frame = np.vstack([frame, caption(np.zeros((0, frame.shape[1], 3), np.uint8), a.note, h=40)])
        frames.append(frame)
    frames += [frames[-1]] * 40
    print(write(ROOT / "results" / "videos" / f"{a.out}.mp4", frames, fps=50))


if __name__ == "__main__":
    main()
