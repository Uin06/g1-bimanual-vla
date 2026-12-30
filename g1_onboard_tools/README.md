# G1 机载只读诊断与 RH56DFQ → `rt/inspire/state` 只读桥接工具集

面向你的 Unitree G1 机载机（Ubuntu 20.04 / aarch64，`/home/unitree/unitree_sdk2-main/`，两只 RH56DFQ 位于 `/dev/ttyUSB1`、`/dev/ttyUSB2`，从站 ID=1，波特率 115200）。

> **安全边界**：本目录下所有工具**严格只读**。
> - 代码中**不存在**任何因时写寄存器操作码（`0x12`、`0x05CE`、`0x05DA`、`0x05F2`）。
> - `g1_readonly_check` 不创建任何 DDS 发布者。
> - `inspire_readonly_bridge` 仅发布 `rt/inspire/state`（12 路归一化 `q` 与 `lost`），**不订阅 `rt/inspire/cmd`**。

## 文件说明

- `inspire_protocol.hpp`：跨平台 C++17 头文件，纯只读 `0xEB 0x90` / `0x90 0xEB`（操作码 `0x11`）协议、`ANGLE_ACT (0x060A)` 归一化 `[0,1]` 与 DFX 右前左后线序打包。
- `inspire_serial.hpp`：Linux POSIX `termios`/`select` 只读串口封装与 FTDI `latency_timer` 读取。
- `hands_readonly_check.py`：**无需编译、无需 `pyserial`** 的纯标准库 Python 3 工具，用于列出串口、按压识别左右手、测速与 `latency_timer`。
- `g1_readonly_check.cpp`：C++17 综合只读检查（`all` / `arm_sdk` / `joints` / `hands` 四种模式）。
- `inspire_readonly_bridge.cpp`：C++17 只读双手桥接，向 `rt/inspire/state` 发布 `MotorStates_`（`states[0..5]` 右手、`states[6..11]` 左手），可选 `--read-force` / `--force-log` 旁路记录原始 `FORCE_ACT`。
- `CMakeLists.txt`、`build.sh`：自动适配 `/home/unitree/unitree_sdk2-main`。
- `99-inspire-hands.rules.example`：固定 `/dev/inspire_left`、`/dev/inspire_right`、权限及 FTDI `latency_timer=1` 的 udev 模板。

---

## 1. 传到 G1 机载机

从工作站/Windows 将整个目录拷贝到 G1（示例路径 `~/g1_onboard_tools`）：

```bash
scp -r g1_onboard_tools unitree@<G1_IP>:~/
```

---

## 2. 免编译先做：识别左右手 + 测 `latency_timer`

在 G1 机载机直接运行（若当前用户无 `/dev/ttyUSB*` 权限可先加 `sudo` 或配 udev）：

```bash
cd ~/g1_onboard_tools
python3 hands_readonly_check.py ports
sudo python3 hands_readonly_check.py bench --ports /dev/ttyUSB1 /dev/ttyUSB2 --count 100 --with-force
sudo python3 hands_readonly_check.py identify --port-a /dev/ttyUSB1 --port-b /dev/ttyUSB2 --id 1
```

按压时重点确认 3 件事：
1. `/dev/ttyUSB1`、`/dev/ttyUSB2` 哪个对应左手、哪个对应右手；
2. 手指合拢时 `ANGLE_ACT` 是减小（接近 `0`）还是增大（`G1_Inspire` 要求弯曲轴减小为合拢）；
3. 轻按指尖/指腹时 `FORCE_ACT` 的变化量与静息偏置（之前读到的 `533~1563`）是否随外力稳定变化。

---

## 3. 配置固定串口软链与 FTDI `latency_timer=1`

临时降延迟复测带宽（重启失效）：

```bash
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB1/latency_timer
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB2/latency_timer
sudo python3 hands_readonly_check.py bench --ports /dev/ttyUSB1 /dev/ttyUSB2 --count 100
```

永久固定（推荐）：查看设备属性后按 `99-inspire-hands.rules.example` 编辑并安装到 `/etc/udev/rules.d/99-inspire-hands.rules`，然后：

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=tty --subsystem-match=usb-serial
ls -l /dev/inspire_left /dev/inspire_right
```

---

## 4. 编译 C++ 工具

```bash
cd ~/g1_onboard_tools
bash build.sh
```

若 `unitree_sdk2` 不在默认路径 `/home/unitree/unitree_sdk2-main`，可指定：

```bash
UNITREE_SDK2_DIR=/path/to/unitree_sdk2 bash build.sh
```

---

## 5. 运行 C++ 综合只读检查

```bash
# (a) 一次检查 rt/lowstate、rt/arm_sdk（判断 _CREATED_BY_BARE_DDS_APP_ 是否发包）、rt/lowcmd 与双手串口
./build/g1_readonly_check --mode all --iface eth0 --domain 0

# (b) 阻尼态下逐个轻掰双臂关节，实时高亮并勾选 15..28 槽位物理映射
./build/g1_readonly_check --mode joints --iface eth0 --domain 0

# (c) 也可改用 C++ 版按压识别双手
./build/g1_readonly_check --mode hands --port-a /dev/ttyUSB1 --port-b /dev/ttyUSB2 --id 1
```

判读 `rt/arm_sdk`：
- `msgs : 0 -> SILENT`：说明底盘占位端点未发包，后续可安全进入接管评估。
- `msgs > 0 -> ACTIVE!`：有活跃控制源，**不要**启动 `G1_Inspire` 双臂控制，先定位并确认该进程。

---

## 6. 启动只读 `rt/inspire/state` 双手桥，并在工作站验收

在确认左右手串口无误后（**不要把 `--right` 和 `--left` 填反**）：

```bash
./build/inspire_readonly_bridge \
  --iface eth0 --domain 0 \
  --right /dev/inspire_right \
  --left /dev/inspire_left \
  --hz 50 \
  --read-force \
  --force-log ~/hand_force_$(date +%Y%m%d_%H%M%S).csv
```

注意：
- 如果 `--right` 或 `--left` 未响应，程序会在启动屏障处报错退出，**不会**向 DDS 发布全零或虚假数据。
- 若串口线拔出或超时，对应侧 `lost` 计数会递增，工作站 `G1_Inspire` 会按规定检测到反馈不可信。

然后到外接 Ubuntu 工作站（`G1_Inspire` 目录）执行：

```bash
bash go hands-probe
```

期望看到：
- `result`: `"CANDIDATE_ONLY"`
- `observed_length`: `12`
- `hz`: `>= 25`（通常约 `50`）
- `max_gap_ms`: `< 100`
- `cmd_messages`: `0`

> 提醒：拿到 `CANDIDATE_ONLY` 只代表**只读状态桥格式与时序通过**。在开放 `rt/inspire/cmd` 写入之前，仍需确认 RH56DFQ 固件限力/限速、失联保护动作、以及 `G1_Inspire` 的 `hands-teach` 方向检查。
