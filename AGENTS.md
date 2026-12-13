# rebot_rl 约定（给 AI 和人看）

reBot B601-DM（cine 版，装相机支架）的强化学习运控实验仓库：在 Mac 上用 MuJoCo + PPO 训练，上真机前的所有工作都在这里做。上真机（V4）不在这个仓库里，以后接进 reBot_cine 的执行器。

## 规矩

1. **只做 reBot，不做 P7。**
2. **不引用项目外的代码和文件。** 需要的东西拷进来，来源记在 `data/SOURCES.md`。
3. **Python 环境只用 mamba 的 `rebot-rl`**（Python 3.11，版本全部锁在 `environment.yml`，完整清单 `requirements-lock.txt`）。不动 `cine`、`rebot` 等其他环境。加包：先改 `environment.yml`，再 `mamba env update -n rebot-rl -f environment.yml`。
4. **单位统一**：米、弧度、秒、牛·米。
5. **仿真里的控制方式必须和真机一致**：5 ms 一个控制周期，达妙 MIT 控制律 `tau = kp(q*−q) + kd(dq*−dq) + tau_ff`，增益照抄真机（kd 超过 5 会被 motorbridge 截到 5），重力前馈按名义模型在实测角度上算、乘 gravity_scale。改了真机的增益或前馈，要同步改 `config/robot.yaml`。
6. **策略只能用真机拿得到的量**做观测：实测 q、dq（有延迟、量化、噪声）、参考轨迹、自己上一次的动作。奖励可以用仿真真值。
7. **导出的策略是纯 numpy**（`results/policies/*.npz`），主控板上不装 torch。
8. **安全层不能省**：残差限幅、限速、跟踪误差看门狗，出事退回经典控制器 B（`rebot_rl/deploy.py`）。

## 常用命令

```bash
mamba activate rebot-rl
python -m rebot_rl.model                 # 从 config 重新生成 assets/rebot_train.xml、rebot_full.xml
python scripts/sysid.py                  # V0：用真机扫描数据辨识摩擦、重力误差，写 config/sysid.yaml
python scripts/make_bank.py              # 生成训练 / 测试参考轨迹库
python scripts/train.py --task reach --name v1_reach --steps 10e6
python scripts/train.py --task track --name v2_track --steps 8e6
python scripts/train.py --task track --name v3_robust --dr --push 15 --init v2_track --steps 12e6 --lr 2e-4
python scripts/train.py --task track --name v3_vel --dr --push 15 --init v3_robust --steps 10e6 --lr 2e-4 --latency rand --rate-w 0.3 --vel-w 0.3   # 最终策略
python scripts/eval_reach.py --run v1_reach --video
python scripts/export_policy.py v2_track v3_robust v3_vel
python scripts/eval_track.py --policies v2_track,v3_robust,v3_vel   # 默认策略晚一个周期生效，同时报高频抖动
python scripts/render_track.py --policy v3_vel --ref eight --cond push --out v3_push
python scripts/sim2sim.py --policy v3_vel
cd scripts && python render_v35.py v3_vel && cd ..   # 安全层故障注入视频
python scripts/make_reel.py                          # 拼总演示视频 results/videos/demo_reel.mp4
tensorboard --logdir runs/tb
```
