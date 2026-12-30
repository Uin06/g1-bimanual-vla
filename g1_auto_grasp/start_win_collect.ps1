<#
.SYNOPSIS
One-click Windows continuous 1:1 exoskeleton teleop collector for Unitree G1.

.DESCRIPTION
Bypasses Windows system proxy (e.g. 127.0.0.1:7897), checks PC2 gateway /health,
and launches exo_teleop_win.py in multi-episode continuous mode (no --one-shot).
#>
param(
    [string]$HostIp = "192.168.123.164",
    [int]$GatewayPort = 18556,
    [double]$Scale = 1.0,
    [string]$Task = "usb_insertion",
    [ValidateSet("off", "auto", "sapi")][string]$Voice = "auto",
    [switch]$ReturnHome,
    [switch]$MoveReady,
    [switch]$NoMoveReady,
    [switch]$PauseOnStop,
    [string]$LeftWrist = "auto",
    [string]$RightWrist = "auto",
    [double]$CameraHz = 10.0,
    [string]$Port = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:NO_PROXY = $HostIp
$env:no_proxy = $HostIp

Write-Host "[win_collect] Checking PC2 gateway http://${HostIp}:${GatewayPort}/health (proxy bypassed)..."
$HealthJson = python -c "
import json, sys, requests
s = requests.Session()
s.trust_env = False
try:
    r = s.get('http://${HostIp}:${GatewayPort}/health', timeout=2.5)
    print(json.dumps(r.json()))
except Exception as e:
    print(json.dumps({'ok': False, 'error': str(e)}))
    sys.exit(2)
"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[win_collect] ERROR: PC2 gateway is NOT reachable at http://${HostIp}:${GatewayPort}." -ForegroundColor Red
    Write-Host "  Please start PC2 gateway first:" -ForegroundColor Yellow
    Write-Host "    ssh unitree@${HostIp}"
    Write-Host "    cd ~/g1_onboard_tools && bash start_grasp_gateway.sh --enable-motion"
    exit 1
}

$Health = $HealthJson | ConvertFrom-Json
if (-not $Health.ok) {
    Write-Host "[win_collect] ERROR: Gateway returned unhealthy status: $HealthJson" -ForegroundColor Red
    exit 1
}
$MotionEnabled = $false
if ($Health.bridge -and $Health.bridge.motion_enabled) {
    $MotionEnabled = [bool]$Health.bridge.motion_enabled
}
if (-not $MotionEnabled) {
    Write-Host "[win_collect] WARNING: PC2 gateway is in READ-ONLY mode (motion_enabled=false)." -ForegroundColor Yellow
    Write-Host "  Restart PC2 gateway with: bash start_grasp_gateway.sh --enable-motion"
    exit 1
}

Write-Host "[win_collect] Gateway OK! Auto-lifting to wide chest-ready stance (~60cm span) on start." -ForegroundColor Green
Write-Host "  Cameras: front=PC2 D435i | left_wrist=$LeftWrist | right_wrist=$RightWrist (auto detects HM2131/GW200 by VID:PID)" -ForegroundColor Cyan
Write-Host "  Voice ($Voice): `"开始采集`" / `"停止采集`" / `"开始跟随`" / `"停止跟随`" / `"左手张开/闭合`" / `"右手张开/闭合`" / `"退出程序`"" -ForegroundColor Cyan
Write-Host "  [1] Left hand toggle (Open/Close)   [2] Right hand toggle (Open/Close)   [0] Open both"
Write-Host "  [S] Start/Stop recording (Mode A: keeps following & grip on stop!)"
Write-Host "  [SPACE] Pause/Resume follow   [G] Chest-ready   [Z] Re-zero   [R] Return home   [Q] Quit"

$PyArgs = @(
    "-u", (Join-Path $ScriptDir "exo_teleop_win.py"),
    "--mode", "live",
    "--host", $HostIp,
    "--gateway-port", "$GatewayPort",
    "--scale", "$Scale",
    "--task", $Task,
    "--voice", $Voice,
    "--camera-hz", "$CameraHz"
)
if (-not $ReturnHome) { $PyArgs += "--no-return-home" }
if ($NoMoveReady) { $PyArgs += "--no-move-ready" }
if ($PauseOnStop) { $PyArgs += "--pause-on-stop" }
if ($Port) { $PyArgs += @("--port", $Port) }
if ($LeftWrist) { $PyArgs += @("--left-wrist", $LeftWrist) }
if ($RightWrist) { $PyArgs += @("--right-wrist", $RightWrist) }

Push-Location $ScriptDir
try {
    & python @PyArgs
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "[win_collect] To review & trim recorded episodes in browser, run:" -ForegroundColor Cyan
Write-Host "  python `"$ScriptDir\review_episodes.py`" --open"
