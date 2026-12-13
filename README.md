# rebot_rl

reBot B601-DM（cine 版，相机支架）的强化学习运控实验。全部在 Mac 上完成：MuJoCo 仿真 + PPO（Stable-Baselines3），CPU 训练。上真机前的工作（V0–V3.5）都在这里，**结果和视频见 [results/REPORT.md](results/REPORT.md)**。

## 链路

```
真机数据 (PD 扫描, 2026-11-17)  ──►  V0 系统辨识 ──► config/sysid.yaml
                                         │
cine 模型 (MJCF + CAD 网格) ──► 仿真模型：真机 MIT 控制律、5 ms 周期、延迟、量化、摩擦、重力误差
                                         │
                      ┌──────────────────┼─────────────────────┐
                      ▼                  ▼                     ▼
               V1 到达随机点       V2 轨迹跟踪残差          V3 域随机化 + 推力
             (关节速度指令)      (叠在经典控制器 B 上)      (从 V2 接着训)
                                         │
                                         ▼
                V3.5 部署前检查：纯 numpy 策略 + 安全层，在没训练过的仿真设置里跑
                                         │
                                         ▼
                      V4（不在本仓库）：接进 reBot_cine 执行器，上真机
```

## 关键设计

- **动作是位置残差，不是力矩。** V2/V3 的策略每 10 ms 给出一个关节目标的修正量 Δq（各关节限幅约等于 2.4–3 N·m），加在经典控制器的目标上；底层仍是真机的 MIT PD + 前馈。动作为 0 时就是经典控制器本身，安全层出事时也退回它。reBot 没有抱闸，直接输出力矩风险太高。
- **仿真照真机来。** 增益、力矩上限、5 ms 周期、重力前馈的算法（名义模型、实测角度、gravity_scale）都照抄 reBot_cine；kd 8 在 motorbridge 里实际被截到 5，仿真里也用 5。测量有延迟（默认 2 ms）、达妙反馈的量化（位置 16 位、速度 12 位）和速度噪声。
- **仿真用真机数据校准（V0）。** 用 11-17 的 PD 扫描拟合每个关节的库仑摩擦、粘滞摩擦和"真实重力 = k·g(q + off)"。拟合结果和以前用 control_py 拟合的一致（k 0.94 / 1.02 / 1.05，fc 1.18 / 1.03 / 0.15 N·m）；按扫描的原命令在仿真里回放，和真机的角度误差 j2 30、j3 20、j4 5 mrad（不加摩擦时 60 / 55 / 16）。
- **两个经典对照组。** A：reBot_cine 现在的做法（跟踪参考 q、dq，加重力前馈）。B：A 加参考轨迹上的逆动力学前馈和辨识出的摩擦前馈（cine 文档里"以后可能做"的摩擦前馈）。RL 残差叠在 B 上，要比过 B 才算有用。
- **碰撞检查用 cine 的规则。** 训练时物理里不算接触（快），每个 5 ms 周期用 CAD 凸分解网格按 reBot_cine 规划器的部件对表查一次碰撞（约 0.07 ms），碰到就结束这一回合并重罚。
- **策略导出为纯 numpy**（观测归一化 + 128×128 tanh 网络），主控板上不用装 torch。

## 目录

| 路径 | 内容 |
| --- | --- |
| `config/robot.yaml` | 真机增益、限位、速度、控制周期 |
| `config/sysid.yaml` | V0 辨识结果（脚本生成） |
| `assets/source/` | 拷来的 cine MJCF 和网格；`assets/rebot_train.xml`、`rebot_full.xml` 由 `python -m rebot_rl.model` 生成 |
| `data/real/` | 真机扫描数据、真机硬件配置（来源见 `data/SOURCES.md`） |
| `data/refs/` | cine 的 19 条真实镜头节点、生成的训练 / 测试参考轨迹库 |
| `rebot_rl/sim.py` | 仿真：MIT 控制律、延迟、量化、噪声、域随机化参数、推力 |
| `rebot_rl/control.py` | 对照组 A、B，随机化采样，跟踪评测 |
| `rebot_rl/refs.py` | 参考轨迹：画圆、8 字（逆解）、随机平滑、cine 镜头 |
| `rebot_rl/envs.py` | Gymnasium 环境：ReachEnv（V1）、TrackEnv（V2/V3） |
| `rebot_rl/deploy.py` | 部署循环 + 安全层（V3.5，也是以后接进 cine 的那部分） |
| `rebot_rl/policy.py` | 导出 npz、纯 numpy 推理 |
| `scripts/` | sysid、make_bank、train、eval_reach、eval_track、render_track、sim2sim、export_policy |
| `results/` | 报告、评测 JSON、导出的策略、视频 |

## 怎么跑

见 `AGENTS.md` 的"常用命令"。环境：

```bash
mamba env create -f environment.yml   # 只建一次，环境名 rebot-rl
mamba activate rebot-rl
```
