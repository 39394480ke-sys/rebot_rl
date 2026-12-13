"""Join the stage videos into one demo reel (results/videos/demo_reel.mp4), 30 fps, 1600×736, with title cards."""
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rebot_rl.render import _font  # noqa: E402

W, H, FPS = 1600, 736, 30
V = ROOT / "results" / "videos"
CLIPS = [
    ("v0_sysid_joint3.mp4", "V0  仿真对齐真机", ["用 2026-11-17 的真机 PD 扫描辨识摩擦和重力误差", "仿真按同样的指令回放，和真机角度基本重合（j3 均方根误差 20 mrad）"]),
    ("v1_reach.mp4", "V1  PPO 到达随机目标点", ["策略输出关节速度，100 Hz，纯 numpy 推理", "成功率 66%（经典雅可比控制器 86%）：会卡在关节限位，到达更快"]),
    ("v2_eight.mp4", "V2  8 字轨迹跟踪：RL 残差叠在经典控制器上", ["A = cine 现在的控制   B = 加逆动力学和摩擦前馈   B + RL = 再加学出来的修正", "下方曲线是末端误差：在辨识出的那台臂上，RL 把误差降到 B 的约 1/6"]),
    ("v2_shot.mp4", "V2  cine 里的真实镜头", ["reBot_cine 工程里存的 19 条镜头之一"]),
    ("v3_push.mp4", "V3  参数随机化 + 推相机", ["质量、摩擦、增益、延迟、负载都随机，另外随机用 15 N 推相机（红箭头）", "最终策略 v3_vel：误差比 B 小约一半，高频抖动和 B 相当"]),
    ("v3_hard.mp4", "V3  超出训练范围", ["参数偏差是训练时的 1.5 倍，相机负载到 0.5 kg（训练只到 0.3 kg）"]),
    ("v35_safety_v3_vel.mp4", "V3.5  上真机前检查", ["没训练过的完整网格模型、丢帧、周期抖动、策略晚一个周期生效", "右边故意让策略输出乱值：安全层检测到抖动，平滑退回经典控制器 B"]),
]


def fit(frame):
    im = Image.fromarray(frame)
    s = min(W / im.width, H / im.height)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H), (20, 20, 24))
    canvas.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    return np.asarray(canvas)


def card(title, lines, n=75):
    im = Image.new("RGB", (W, H), (20, 20, 24))
    dr = ImageDraw.Draw(im)
    f1, f2 = _font(52), _font(28)
    dr.text((120, 250), title, font=f1, fill=(240, 240, 240))
    for i, ln in enumerate(lines):
        dr.text((122, 350 + 48 * i), ln, font=f2, fill=(190, 195, 205))
    dr.text((122, H - 80), "reBot B601-DM · rebot_rl · 全部为仿真结果，尚未上真机", font=_font(22), fill=(120, 125, 135))
    return [np.asarray(im)] * n


def main():
    w = imageio.get_writer(V / "demo_reel.mp4", fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    for f in card("reBot 强化学习运控 V0–V3.5", ["Mac 上 MuJoCo + PPO 训练，仿真照真机的 MIT 控制律、5 ms 周期、延迟和量化",
                                              "对照组 A：cine 现在的控制   B：加模型前馈   B + RL：再加学出来的残差"], 90):
        w.append_data(f)
    for name, title, lines in CLIPS:
        for f in card(title, lines):
            w.append_data(f)
        r = imageio.get_reader(V / name)
        src_fps = r.get_meta_data()["fps"]
        frames = [fr for fr in r]
        n_out = int(len(frames) / src_fps * FPS)
        for i in range(n_out):
            w.append_data(fit(frames[min(int(i * src_fps / FPS), len(frames) - 1)]))
        print(name, len(frames), "->", n_out)
    w.close()
    print(V / "demo_reel.mp4")


if __name__ == "__main__":
    main()
