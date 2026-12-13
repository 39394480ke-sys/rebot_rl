"""Print the markdown tables for results/REPORT.md from the evaluation JSON files."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
COND = {"nominal": "名义（辨识出的真机）", "randomised": "随机化（训练范围）", "hard": "更难（1.5 倍范围，负载到 0.5 kg）",
        "push": "随机化 + 15 N 推相机"}


def v0():
    d = json.load(open(R / "v0_sysid.json"))
    print("| 关节 | k | off (rad) | fc (N·m) | 回放误差：拟合后 | 不加摩擦 | 模型原样 (k=1, off=0) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for j, f in d["fits"].items():
        p, r = f["tau_pd"], d["replay"][j]
        print(f"| {j} | {p['k']:.3f} | {p['off']:+.3f} | {p['fc']:.2f} | {r['fitted']['rms_rad']*1000:.1f} mrad | "
              f"{r['no_friction']['rms_rad']*1000:.1f} mrad | {r['model_as_is']['rms_rad']*1000:.1f} mrad |")


def v1(run="v1_reach"):
    d = json.load(open(R / f"{run}.json"))
    print("| 条件 | 成功率（停在 5 mm 内） | 到过 5 mm 内 | 碰撞 | 终点误差中位数 | 95 分位 | 到达用时中位数 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for c in ("nominal", "randomised"):
        x = d[c]
        print(f"| {COND[c]} | {x['success_rate']*100:.1f}% | {x['reached_5mm_rate']*100:.1f}% | {x['contact_rate']*100:.1f}% | "
              f"{x['final_mm_median']:.2f} mm | {x['final_mm_p95']:.2f} mm | {x['t_reach_median_s']:.2f} s |")
    if "scripted" in d:
        for c in ("nominal", "randomised"):
            x = d["scripted"][c]
            print(f"| 经典雅可比控制器，{COND[c]} | {x['success_rate']*100:.1f}% | {x['reached_5mm_rate']*100:.1f}% | "
                  f"{x['contact_rate']*100:.1f}% | {x['final_mm_median']:.2f} mm | {x['final_mm_p95']:.2f} mm | "
                  f"{x['t_reach_median_s']:.2f} s |")


def track(name="track_eval"):
    d = json.load(open(R / f"{name}.json"))
    ctrls = list(next(iter(d.values())).keys())
    for subset, title in (("generated", "生成的测试轨迹（圆、8 字、随机）"), ("shots", "cine 真实镜头")):
        print(f"\n**{title}**：末端位置误差均方根 mm / 高频抖动 mm（都是越小越好）\n")
        print("| 条件 | " + " | ".join(ctrls) + " |")
        print("| --- |" + " --- |" * len(ctrls))
        for c, row in d.items():
            cells = []
            for k in ctrls:
                s = row[k][subset]
                cells.append(f"{s['pos_rms_mm_mean']:.2f} / {s['osc_mm_mean']:.2f}" + (f" (失败 {s['fail_rate']*100:.0f}%)" if s["fail_rate"] else ""))
            print(f"| {COND[c]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    {"v0": v0, "v1": v1, "track": track}[sys.argv[1]](*sys.argv[2:])
