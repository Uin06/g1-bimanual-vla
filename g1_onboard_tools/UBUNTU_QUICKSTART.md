# 切回 Ubuntu 工作站后的操作速查（一页纸）

机载 PC2（`unitree@192.168.123.164`）的所有前置组件已在 Windows 侧远程配置并实机核验通过：
- **udev 规则已生效**：`/dev/inspire_right`（`if01` → `ttyUSB1`）、`/dev/inspire_left`（`if02` → `ttyUSB2`），免 `sudo`、`MODE="0666"`、`latency_timer=1 ms`。
- **读写版双手桥已编通验证**：`~/g1_onboard_tools/build/inspire_rw_bridge`（启动强制写 `SetVelocity=300`、`SetForce=250 g` 且验证 `ACK=0x01`，订阅 `rt/inspire/cmd`，发布 `rt/inspire/state` 50 Hz，200 ms 看门狗）。
- **D435i ZMQ 推流已验证**：`~/g1_onboard_tools/d435i_zmq_server.py`（基于系统自带 `libzmq.so.5` + `pyrealsense2`，`GX01` 头兼容 `G1_Inspire/vla/netcam.py`）。

---

## 第 1 步：启动 G1 机载服务（SSH 到 PC2）

```bash
ssh unitree@192.168.123.164
cd ~/g1_onboard_tools
# 只读探测验收时可先加 --readonly；正式 hands-teach / hands-live 去掉 --readonly
bash start_onboard_collect.sh
```

> 退出时按 `Ctrl+C`，脚本会自动停止双手桥和相机推流，并**自动恢复 `videohub_pc4`**。

---

## 第 2 步：Ubuntu 工作站检查环境与只读验收

进入你的 `G1_Inspire` 目录：

```bash
# 1) 离线与时序检查
bash go setup          # 若有旧 .venv 可跳过并 export G1_PYTHON=...
bash go sdk
bash go host-clock 30
bash go timing

# 2) 配置 field.env（先参考 g1_onboard_tools/ubuntu_field.env.ready，填好 IFACE 与 SERIAL）
ip -br link
nano field.env

# 3) 只读验收相机 + 双手桥 + G1 臂状态（不发任何运动指令）
.venv/bin/python vla/netcam.py probe 192.168.123.164:55555
bash go hands-probe    # 期望: CANDIDATE_ONLY, observed_length=12, hz>=25, cmd_messages=0
bash go discover
bash go probe
```

---

## 第 3 步：手形示教与静态抓持复现

确认机械安全、工件断电且独立停机可用后，在 `field.env` 填入：

```bash
HAND_CONFIRM=DFX_PAIR_Q_ONLY_NO_OTHER_WRITER
HAND_MAPPING=unverified
```

```bash
bash go hands-teach    # 空手逐轴点动 1 步确认左右手与方向（数值减小=合拢），ready -> 摆件 -> save
# 核对完毕后改 field.env: HAND_MAPPING=verified
bash go hands-hold     # open l / close l / open r / close r / L，连续 3 次静态抓持复现验收
```

---

## 第 4 步：外骨骼标定 → 影子演练 → 正式试采

```bash
bash go devices        # 确认 OpenRB-150 (14 x XL330) 对应 SERIAL
bash go sound
bash go solo-fit
bash go shadow         # 不发机器人指令，核对映射与工作区
```

完成空载、交权、独立停机验证后，在 `field.env` 设 `AXIS=all` 和：

```bash
SOLO_CONFIRM=G1_29_INSPIRE_SUPPORTED_INDEPENDENT_STOP
```

```bash
bash go hands-live 1   # 先单条试采
bash go solo-review batch_<实际批次名> --open   # 检查 14 维臂 + 12 维手曲线与 qc.json
# 确认无误后再改为批量：
bash go hands-live 3
```
