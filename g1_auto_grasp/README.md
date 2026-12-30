# G1 + RH56DFQ 桌面自主抓 USB Agent（本地 VLM）

在**笔记本**（Windows 或 Ubuntu 通用）上运行本地 **Ollama `qwen3-vl:4b-instruct`**（RTX 4060 8 GB），通过局域网调用 PC2（`192.168.123.164`）上的零装包网关 `g1_grasp_gateway.py`，完成：

**D435i 对齐 RGB-D → 本地 VLM 语义定位塑料壳（避金属头/线） → RANSAC 桌面平面求交精定位 → G1 7-DoF DLS-IK → `rt/arm_sdk` + `inspire_rw_bridge` 渐进捏合与抓后复核 → 举至胸前并平滑交权给外骨骼 `G1_Inspire`。**

## 文件结构

- [g1_kinematics.py](file:///d:/Antigravity/g1_auto_grasp/g1_kinematics.py)：与 `G1_Inspire/assets/base.xml` 一致的左右臂 7 轴 FK / 解析雅可比 / DLS-IK，以及官方 URDF `torso_link <- d435_link` 外参。
- [table_geometry.py](file:///d:/Antigravity/g1_auto_grasp/table_geometry.py)：对齐深度解码、RANSAC 桌面拟合、射线-平面求交（规避 USB 金属反光深度空洞）、工作空间围栏。
- [vlm_agent.py](file:///d:/Antigravity/g1_auto_grasp/vlm_agent.py)：`0–1000` 坐标网格视觉提示、Ollama OpenAI 兼容调用、严格 JSON 校验、抓后复核、调试图导出。
- [hand_primitives.py](file:///d:/Antigravity/g1_auto_grasp/hand_primitives.py)：RH56DFQ 准备/对捏/渐进闭合原语、`lag_plateau` 停滞检测与角度相关 `FORCE_ACT` 零偏基线。
- [gateway_client.py](file:///d:/Antigravity/g1_auto_grasp/gateway_client.py)：PC2 HTTP 客户端（端口 `18556`）。
- [hand_eye_calib.json](file:///d:/Antigravity/g1_auto_grasp/hand_eye_calib.json)：手眼残差与胸前交接姿态配置。
- [auto_grasp.py](file:///d:/Antigravity/g1_auto_grasp/auto_grasp.py)：`dry-run` / `hover` / `grasp` / `calib-offset` 主入口。

## 标准安全使用流程（严禁跳过）

### 1. PC2 启动网关

- **先只读验收（零运动）**：
  ```bash
  cd ~/g1_onboard_tools
  bash start_grasp_gateway.sh
  ```
- **确认 `dry-run` 无误后再开受控运动**：
  ```bash
  bash start_grasp_gateway.sh --enable-motion
  ```

> 按 `Ctrl+C` 停止时会自动恢复原厂 `videohub_pc4`。

### 2. 笔记本按 3 级模式逐步验证

```bash
# 第 1 级：只看图算坐标与 IK（不动真机），检查 runs/dry-run_right_overlay.jpg
python auto_grasp.py --mode dry-run --host 192.168.123.164 --side right --target "USB plug plastic housing"

# 第 2 级：停在目标上方 8 cm 悬停核对手眼外参（误差 > 5 mm 用 calib-offset 修正）
python auto_grasp.py --mode hover --host 192.168.123.164 --side right --confirm-motion
python auto_grasp.py --mode calib-offset --dx 0.005 --dy -0.003 --dz 0.0

# 第 3 级：完整自主抓取 → 抓后 VLM 复核 → 举到胸前 → 交权给外骨骼 G1_Inspire
python auto_grasp.py --mode grasp --host 192.168.123.164 --side right --confirm-motion
```

## 与外骨骼不脱穿采集衔接

`grasp` 成功后会自动执行：
1. `hand_release_writer`：停止发布 `rt/inspire/cmd`，由 `inspire_rw_bridge` 维持当前手部抓持姿态（这样 `G1_Inspire` 看不到竞争的手部发布者）；
2. `arm_release`：`rt/arm_sdk` 权重在 1 秒内平滑降为 `0` 并停发（这样你可以直接从 `G1_Inspire` 接管双臂遥操作，全程不脱外骨骼）。
