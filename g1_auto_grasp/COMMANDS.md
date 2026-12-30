# Unitree G1 常用指令速查表

在 Windows PowerShell 中直接运行（任意目录都可以用完整路径，或在 `d:\Antigravity\g1_auto_grasp\` 下用 `.\g1.ps1`）。  
**所有回位 / 抬臂指令均经过 `EnvCollisionChecker` 避障校验，全程不发送 `/hand/cmd`（不会松手），绝不调用 `arm_release()`，结束必执行 `arm_hold()`。**

---

## 1. 机械臂姿态控制（不松手）

| 场景 | 指令（推荐短命令） | 说明 |
|---|---|---|
| 查看当前状态 | `.\g1.ps1 status` | 网关健康度、双臂角度/偏差、双手角度与力反馈、已保存手型 |
| 双臂去胸前起跑位 | `.\g1.ps1 ready` | 四段绕桌自然胸前起跑位（双臂自然下垂不架肘 `sh_roll=26°`、手贴胸前、36°+ 腕余量、掌心朝胸/拇指朝上，实机 D435i 居中），不松手 |
| **仅左手**去起跑位 | `.\g1.ps1 ready-left` | 右手保持不动 |
| **仅右手**去起跑位 | `.\g1.ps1 ready-right` | 左手保持不动 |
| **智能双机回原位** | `.\g1.ps1 home` | 从手高余量绕桌收回（持物 28 cm 外扩校验，`4 cm` 裕度）；若主手在线则同步直回 `REST_ARM_14`（加 `--follower-only` 仅收从手） |
| **仅左手**回原位 | `.\g1.ps1 home-left` | 反向宽幅绕桌收回 `REST_ARM_14`，右手不动、不松手 |
| **仅右手**回原位 | `.\g1.ps1 home-right` | 反向宽幅绕桌收回 `REST_ARM_14`，左手不动、不松手 |
| 立即原地锁死 | `.\g1.ps1 hold` | 调用 `arm_hold()`，急停锁住当前双臂姿态 |
| **自动视觉预对准** | `.\g1.ps1 prealign --interactive` | 交互式菜单选择预对准方案（`geom` / `qwen` / `qwen-fast`）及随机扰动幅度；主手在线时**自动把主臂同步到完全相同位姿**（加 `--follower-only` 仅动从手）；也支持直接传 `--mode {geom,qwen,qwen-fast}`、`--gap-mm`、`--rand-pos-mm`、`--rand-ang-deg` |
| 保存预对准锚点 | `.\g1.ps1 save-prealign` | 将当前双臂姿态保存为 `d:\Antigravity\g1_rua\outputs\prealign_anchor.json` |

### 预对准方案统一选择接口
| 入口 | 指令示例 | 说明 |
|---|---|---|
| 交互式菜单 | `.\g1.ps1 prealign --interactive` | 终端交互选择 `1=geom` / `2=qwen` / `3=qwen-fast` 与随机扰动 |
| 方案 1（纯几何稳健版） | `.\g1.ps1 prealign --mode geom --rand-pos-mm 12 --rand-ang-deg 4` | `~10-15 s`，D435i 3D 同轴最优，推荐日常大批量数采 |
| 方案 2（Qwen 自主视觉版） | `.\g1.ps1 prealign --mode qwen --rand-pos-mm 12 --rand-ang-deg 4` | `~35-40 s`，不用对齐 XYZ 锚点，**默认通用插头/插座提示词**（无颜色/USB-A 写死），头+右腕闭环 + 双臂分担 |
| 方案 2 自定义新插头 | `.\g1.ps1 prealign --mode qwen --left-desc "the power port block on the left" --right-desc "the XT60 connector on the right" --slot-desc "the yellow XT60 female socket opening"` | 换 USB-C / RJ45 / XT60 / HDMI 等任意插头时无需改代码，直接覆盖描述词 |
| 方案 2b（锚点+Qwen 校验） | `.\g1.ps1 prealign --mode qwen-fast --rand-pos-mm 12 --rand-ang-deg 4` | `~15-20 s`，锚点快速到位后用 Qwen 右腕闭环校验 |
| 数采联动（geom） | `.\g1.ps1 dual-collect -PrealignMode geom -PrealignRandMm 12 -PrealignRandDeg 4` | 按 `[P]` 或喊“自动预对准”执行方案 1 + 随机扰动 |
| 数采联动（qwen） | `.\g1.ps1 dual-collect -PrealignMode qwen -PrealignRandMm 12 -PrealignRandDeg 4` | 按 `[P]` 或喊“自动预对准”执行方案 2 + 随机扰动 |

> 任意目录调用方式：`powershell -ExecutionPolicy Bypass -File d:\Antigravity\g1_auto_grasp\g1.ps1 home`  
> 或直接用 Python：`python d:\Antigravity\g1_auto_grasp\g1_cmd.py home`

---

## 2. 灵巧手微调与抓握保存

| 场景 | 指令 |
|---|---|
| 启动手指点动微调（不动双臂） | `.\g1.ps1 jog` |
| 保存当前**左手**抓握姿态 | `.\g1.ps1 save-left` |
| 保存当前**右手**抓握姿态 | `.\g1.ps1 save-right` |
| 同时保存**左右手**抓握姿态 | `.\g1.ps1 save-both` |

### `hand_jog.py` 常用内部指令（每 1 步 = `0.010`，数值减小 = 合拢）
- 轴编号：`1` 小指 / `2` 无名指 / `3` 中指 / `4` 食指 / `5` 拇指弯 / `6` 拇指旋
- **左手**用小写 **`l`**，**右手**用小写 **`r`**：
  - `l2345 -5`：左手四指同步合拢 5 步（`-0.05`）
  - `l4 -2`：左手食指单独合拢 2 步
  - `l6=0.23`：精确设定左手拇指旋转轴
  - `r345 -2`：右手三指同步微收 2 步
  - `hold`：把本地目标重新同步到实测角度（切换力限位后或出现大 `[LAG!]` 时先输它）
  - `save l` / `save r`：保存到 `hand_grasp_profile.json`
  - `open l` / `open r` / `open both`：平滑张开
  - `show`（或直接回车）：刷新力反馈与角度
  - `quit`：保持当前夹持并退出（**不松手**）

---

## 3. 语音 + 键盘双控数采与回放

| 场景 | 指令 |
|---|---|
| 启动**双 G1 主从**数采（自动同步起跑位+手型+98%重力补偿示教） | `.\g1.ps1 dual-collect` |
| 启动双 G1 主从数采（从手已在起跑位） | `.\g1.ps1 dual-collect -NoMoveReady` |
| 查看主手 G1（Wi-Fi）状态 / teach 状态 | `.\g1.ps1 leader-status` |
| 主手进/出 98% 重力补偿示教模式（上限 105%） | `.\g1.ps1 leader-teach` / `.\g1.ps1 leader-hold` |
| 主手从当前位直达起跑位 / 直回原位 | `.\g1.ps1 leader-ready` / `.\g1.ps1 leader-home` |
| 检查从手左右灵巧手是否夹紧 | `.\g1.ps1 grip-check` |
| 启动外骨骼数采（自动去起跑位） | `.\g1.ps1 collect` |
| 启动数采（**已在起跑位，跳过抬臂**） | `.\g1.ps1 collect -NoMoveReady` |
| 启动数采（跳过语音，仅键盘） | `.\g1.ps1 collect -Voice off` |
| 浏览器回放 / 裁剪轨迹 | `.\g1.ps1 review` |
| 单独测试中文语音识别（不连机器人） | `.\g1.ps1 voice-test` |
| **开采前 6 项只读体检** | `.\g1.ps1 preflight` |
| **已采集数据质量体检** | `.\g1.ps1 audit-data` |

### 数采快捷键 & 中文语音
- **键盘**：
  - `[1]` 左手张开/闭合切换（自动加载 `left_close`）
  - `[2]` 右手张开/闭合切换（自动加载 `right_close`）
  - `[0]` 双手张开
  - `[S]` 开始 / 停止录制（Mode A：停止后保持跟随与夹持）
  - `[SPACE]` 暂停 / 继续跟随（**摘下外骨骼前先按它！**）
  - `[G]` 双机回预备位置 | `[P]` 自动 3D 视觉预对准（采集前复位） | `[Z]` 重置外骨骼零位 / 重离合 | `[R]` 双机安全回原位 | `[Q]` 退出
- **双 G1 精细对准快捷键（达芬奇式）**：
  - `[T]` / `主手松弛`：切换主手 **98% 重力补偿示教（上限 105%）**（`kd=0.25/0.12`）与锁位；**已从语音词表移除 `主手锁定`**，避免与左臂语音撞音；且按 `[SPACE]` / `[S]` 开始跟随时会自动拉起示教模式
  - `[M]` / `微调模式` / `正常模式`：切换 **`0.55×` 精细微调** 与 `1.00×` 正常速度（自动无跳变重离合）
  - `[` / `]`：运行中实时按 `±0.05` 调整微调比例（范围 `0.20×~0.90×`，微调模式下自动无跳变重离合）
  - `[L]` / `左手锁定` / `固定左臂` / `释放左臂`：冻结从手左臂（母头不动），并**自动把主手左臂收到腰侧刚性锁死（零重力漂浮不挡右手！）**，方便双手精调主手右臂
  - `[V]` / `放大视野` / `还原视野`：双腕部相机显微镜实时预览窗口 2× 中心放大切换
- **中文语音（Windows 内置 SAPI，仅保留完整无歧义短语）**：
  - `开始采集` / `停止采集` / `结束采集` / `开始跟随` / `继续跟随` / `恢复跟随` / `停止跟随` / `暂停跟随` / `取消跟随` / `回到原位` / `双机复位` / `双臂复位` / `机械臂复位` / `预备位置` / `起跑位置` / `回到预备位` / `准备姿势` / `自动对准` / `自动预对准` / `主手松弛` / `微调模式` / `正常模式` / `锁住左臂` / `左手锁定` / `固定左臂` / `解锁左臂` / `释放左臂` / `放大视野` / `左手张开` / `左手闭合` / `右手张开` / `右手闭合` / `退出程序`
  - *(已移除 `主手锁定` 及单用 `开始`/`停止`/`结束`/`暂停`/`继续`/`恢复`/`复位`/`退出` 等易误触短词)*

---

## 4. PC2 运动网关（默认 `FORCE=1000 g`）

- **快速检查网关**：`.\g1.ps1 gw-status`
- **SSH 登录 PC2 启动网关**（如机器人重启后）：
  ```bash
  ssh unitree@192.168.123.164
  cd ~/g1_onboard_tools && bash start_grasp_gateway.sh --enable-motion
  ```
  *(注：`start_grasp_gateway.sh` 默认已改为 `FORCE=1000 g`，同时避免左手食指 `+427~+436 g` 静态零偏锁死并最大化抗打滑夹持力。)*
- **停止后台启动的网关**：
  ```bash
  ssh unitree@192.168.123.164 'kill -INT $(cat /tmp/g1_grasp_gw.pid)'
  ```

### 安全红线
1. 不要触碰 PC1（`192.168.123.161`），不要改动 Windows 网卡/ICS（`192.168.123.99`）。
2. 手臂在桌面上方时**严禁**调用 `arm_release()`；任何异常先按 `Ctrl+C`（或运行 `.\g1.ps1 hold`）锁住姿态。
3. Mode A 下停止录制后机械臂仍保持跟随，**摘下外骨骼前务必先按 `[SPACE]` 暂停或 `[Q]` 退出**。
