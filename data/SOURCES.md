# 拷进本仓库的东西从哪来

本仓库不 import、不读取其他项目的文件。需要的东西都拷了一份，来源记在这里。重新拷的时候照这张表来。

| 本仓库 | 来源 | 版本 / 日期 |
| --- | --- | --- |
| `assets/source/mjcf/rebotarm_dm_custom_cine.xml` | reBot_cine `shared/robot/mjcf/`（cine 版：link6 上有相机支架，tool0 在安装板 Ø7 孔，腕部有硅胶垫 `wrist_rest_pad`） | reBot_cine 提交 a20f280（2026-12-05） |
| `assets/source/meshes/` | reBot_cine `shared/robot/meshes/`（外观网格 + CAD 凸分解碰撞网格） | 同上 |
| `data/real/pdsweep_joint{2,3,4}_cine2_*.json` | Rebot `reBotArm_control_py/tools/gravity_calibration/data/dm/`：reBot 真机单关节 PD 扫描，末端零件装齐后测的（"cine2"），是目前最新的 reBot 真机数据 | 2026-11-17 23:53–23:58，control_py 提交 d5daa05，分支 dm-custom-gravity-comp |
| `data/real/hardware.yaml` | reBot_cine `pi/driver/real/hardware.yaml`：真机 MIT 增益、重力系数、零位 | 2026-12-05（j1、j3 kp 300→120，j2 250） |
| `data/refs/shots_rebot.json` | reBot_cine Mac 端 `data/computer/projects/` 和 `data/pi/projects/` 里 6 关节（reBot）工程的节点关节角，19 条 | 截至 2026-12-07 |

没拷的：
- 同一天还有一份 joint3 扫描 `pdsweep_joint3_cine2_1794930541.json`，只有 1308 个点（中途停了），用了后一份完整的。
- 11-09 的 "cine" 扫描和 11-01 的扫描都早于末端零件装齐，不用。
- reBot 4d 标定的限位、速度在树莓派的 `data/pi/` 里（不进仓库），做这个仓库时树莓派不在线。限位按 4d 的规则自己算（URDF 往里收 0.1 rad），速度、加速度用 cine 出厂配置里真机用过的保守值（`config/robot.yaml`）。

`data/refs/train_bank.npz`、`test_bank.npz` 是 `scripts/make_bank.py` 生成的（不是拷来的）。
