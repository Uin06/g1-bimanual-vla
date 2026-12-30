<#
.SYNOPSIS
One-click Windows Dual-G1 Leader-Follower 1:1 teleop & 3-view data collector.

.DESCRIPTION
Reads Leader G1 (over Wi-Fi hotspot, read-only gateway :18557) and drives
Follower G1 (over Ethernet, motion-enabled gateway :18556) with zero sign ambiguity.
#>
param(
    [string]$LeaderHost = "",
    [int]$LeaderPort = 0,
    [string]$HostIp = "192.168.123.164",
    [int]$GatewayPort = 18556,
    [double]$Scale = 1.0,
    [string]$Task = "usb_insertion",
    [ValidateSet("off", "auto", "sapi")][string]$Voice = "auto",
    [switch]$ReturnHome,
    [switch]$NoMoveReady,
    [switch]$PauseOnStop,
    [switch]$LeaderReadOnly,
    [double]$GravScale = 0.98,
    [double]$MicroScale = 0.55,
    [double]$PrealignGapMm = 25.0,
    [double]$PrealignRandMm = 0.0,
    [double]$PrealignRandDeg = 0.0,
    [ValidateSet("geom", "qwen")][string]$PrealignDetector = "geom",
    [ValidateSet("", "geom", "qwen", "qwen-fast")][string]$PrealignMode = "",
    [switch]$NoPreview,
    [string]$LeftWrist = "auto",
    [string]$RightWrist = "auto",
    [double]$CameraHz = 10.0
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LeaderCfgPath = Join-Path $ScriptDir "leader_g1.json"

if ((-not $LeaderHost) -and (Test-Path $LeaderCfgPath)) {
    $Cfg = Get-Content $LeaderCfgPath -Raw | ConvertFrom-Json
    $LeaderHost = [string]$Cfg.leader_host
    if ($LeaderPort -le 0 -and $Cfg.leader_port) { $LeaderPort = [int]$Cfg.leader_port }
}
if ($LeaderPort -le 0) { $LeaderPort = 18557 }
if (-not $LeaderHost) {
    Write-Host "[dual_g1] ERROR: LeaderHost not specified and leader_g1.json missing!" -ForegroundColor Red
    exit 1
}

$env:NO_PROXY = "${HostIp},${LeaderHost}"
$env:no_proxy = $env:NO_PROXY

Write-Host "[dual_g1] Checking Leader G1 (Wi-Fi) http://${LeaderHost}:${LeaderPort}/state ..."
$LeaderCheck = python -c "
import json, sys, requests
s = requests.Session(); s.trust_env = False
try:
    h = s.get('http://${LeaderHost}:${LeaderPort}/health', timeout=2.5).json()
    st = s.get('http://${LeaderHost}:${LeaderPort}/state', timeout=2.5).json()
    ok = bool(h.get('ok') and st.get('lowstate_valid'))
    print(json.dumps({'ok': ok, 'motion': (h.get('bridge') or {}).get('motion_enabled'), 'lowstate': st.get('lowstate_valid')}))
    sys.exit(0 if ok else 2)
except Exception as e:
    print(json.dumps({'ok': False, 'error': str(e)}))
    sys.exit(2)
"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[dual_g1] ERROR: Leader G1 NOT reachable/valid at http://${LeaderHost}:${LeaderPort} ($LeaderCheck)" -ForegroundColor Red
    Write-Host "  Make sure Windows Mobile Hotspot is ON and Leader G1 gateway is running." -ForegroundColor Yellow
    exit 1
}

Write-Host "[dual_g1] Checking Follower G1 (Ethernet) http://${HostIp}:${GatewayPort}/health ..."
$FollowerCheck = python -c "
import json, sys, requests
s = requests.Session(); s.trust_env = False
try:
    h = s.get('http://${HostIp}:${GatewayPort}/health', timeout=2.5).json()
    motion = bool((h.get('bridge') or {}).get('motion_enabled'))
    ok = bool(h.get('ok') and motion)
    print(json.dumps({'ok': ok, 'camera': h.get('camera'), 'motion_enabled': motion}))
    sys.exit(0 if ok else 2)
except Exception as e:
    print(json.dumps({'ok': False, 'error': str(e)}))
    sys.exit(2)
"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[dual_g1] ERROR: Follower G1 NOT reachable/motion-enabled at http://${HostIp}:${GatewayPort} ($FollowerCheck)" -ForegroundColor Red
    Write-Host "  Plug Ethernet into Follower G1 and run:" -ForegroundColor Yellow
    Write-Host "    ssh unitree@${HostIp}"
    Write-Host "    cd ~/g1_onboard_tools && bash start_grasp_gateway.sh --enable-motion"
    exit 1
}

Write-Host "[dual_g1] BOTH G1s OK! Leader=${LeaderHost}:${LeaderPort} -> Follower=${HostIp}:${GatewayPort} (grav=$GravScale micro=${MicroScale}x)" -ForegroundColor Green
Write-Host "  Voice ($Voice): `"开始跟随`" / `"停止跟随`" / `"开始采集`" / `"停止采集`" / `"回到原位`" / `"双机复位`" / `"预备位置`" / `"自动对准`" / `"主手松弛`" / `"微调模式`" / `"正常模式`" / `"左手锁定`" / `"固定左臂`" / `"释放左臂`" / `"放大视野`"" -ForegroundColor Cyan
$PaBanner = if ($PrealignMode) { "mode=$PrealignMode" } else { "det=$PrealignDetector" }
Write-Host "  [P] Pre-align (${PaBanner}, gap=${PrealignGapMm}mm, rand=${PrealignRandMm}mm/${PrealignRandDeg}deg)   [T] Leader teach/hold   [M] Micro ${MicroScale}x   [ / ] Tune micro   [L] Lock left arm   [V] 2x zoom preview"
Write-Host "  [1] Left hand (FIRM)   [2] Right hand (FIRM)   [0] Open both   [S] Rec   [SPACE] Follow/Hold   [R] Dual home   [G] Dual ready   [Q] Quit"

$PyArgs = @(
    "-u", (Join-Path $ScriptDir "g1_leader_teleop.py"),
    "--mode", "live",
    "--leader-host", $LeaderHost,
    "--leader-port", "$LeaderPort",
    "--host", $HostIp,
    "--gateway-port", "$GatewayPort",
    "--scale", "$Scale",
    "--micro-scale", "$MicroScale",
    "--prealign-gap-mm", "$PrealignGapMm",
    "--prealign-rand-mm", "$PrealignRandMm",
    "--prealign-rand-deg", "$PrealignRandDeg",
    "--prealign-detector", "$PrealignDetector",
    "--grav-scale", "$GravScale",
    "--task", $Task,
    "--voice", $Voice,
    "--camera-hz", "$CameraHz",
    "--left-wrist", $LeftWrist,
    "--right-wrist", $RightWrist
)
if (-not $ReturnHome) { $PyArgs += "--no-return-home" }
if ($PrealignMode) { $PyArgs += @("--prealign-mode", "$PrealignMode") }
if ($NoMoveReady) { $PyArgs += "--no-move-ready" }
if ($PauseOnStop) { $PyArgs += "--pause-on-stop" }
if ($LeaderReadOnly) { $PyArgs += "--leader-readonly" }
if ($NoPreview) { $PyArgs += "--no-preview" }

Push-Location $ScriptDir
try {
    & python @PyArgs
}
finally {
    Pop-Location
}
