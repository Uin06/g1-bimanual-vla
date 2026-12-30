<#
.SYNOPSIS
Sync upgraded CC-AHC 50 Hz streaming g1_arm_bridge.cpp and g1_grasp_gateway.py
to Unitree G1 PC2 (unitree@192.168.123.164) and rebuild g1_arm_bridge cleanly.

.DESCRIPTION
Uses a temporary SSH_ASKPASS script inside $env:TEMP (deleted immediately in finally).
Never touches 192.168.123.161, Windows Ethernet/ICS, or PC2 Python/ROS packages.
#>
param(
    [string]$HostIp = "192.168.123.164",
    [string]$User = "unitree",
    [string]$Password = $env:G1_PC2_PASSWORD
)

$ErrorActionPreference = "Stop"
if (-not $Password) {
    throw "Missing PC2 SSH password. Set env var G1_PC2_PASSWORD or pass -Password."
}
$ToolsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AskPass = Join-Path $env:TEMP "g1_pc2_askpass_$([guid]::NewGuid().ToString('N')).cmd"

try {
    "@echo off`r`necho $Password`r`n" | Set-Content -Path $AskPass -Encoding ASCII -NoNewline
    $env:SSH_ASKPASS = $AskPass
    $env:SSH_ASKPASS_REQUIRE = "force"
    $env:DISPLAY = "localhost:0"

    $Target = "$User@$HostIp"
    Write-Host "[sync] Copying g1_arm_bridge.cpp and g1_grasp_gateway.py -> ${Target}:~/g1_onboard_tools/"
    & scp -o StrictHostKeyChecking=no -o ConnectTimeout=6 `
        (Join-Path $ToolsDir "g1_arm_bridge.cpp") `
        (Join-Path $ToolsDir "g1_grasp_gateway.py") `
        "${Target}:~/g1_onboard_tools/"
    if ($LASTEXITCODE -ne 0) { throw "scp failed with exit code $LASTEXITCODE" }

    Write-Host "[build] Compiling g1_arm_bridge on PC2..."
    $BuildCmd = @'
set -euo pipefail
cd ~/g1_onboard_tools
mkdir -p build
g++ -O2 -std=c++17 -Wall -Wextra g1_arm_bridge.cpp -o build/g1_arm_bridge \
    -I/home/unitree/unitree_sdk2-main/include \
    -I/home/unitree/unitree_sdk2-main/thirdparty/include \
    -I/home/unitree/unitree_sdk2-main/thirdparty/include/ddscxx \
    -L/home/unitree/unitree_sdk2-main/lib/aarch64 \
    -L/home/unitree/unitree_sdk2-main/thirdparty/lib/aarch64 \
    -lunitree_sdk2 -lddsc -lddscxx -lpthread -Wl,-rpath,/home/unitree/unitree_sdk2-main/lib/aarch64:/home/unitree/unitree_sdk2-main/thirdparty/lib/aarch64
python3 -m py_compile g1_grasp_gateway.py
ls -lh build/g1_arm_bridge g1_grasp_gateway.py
'@
    & ssh -o StrictHostKeyChecking=no -o ConnectTimeout=6 $Target ($BuildCmd -replace "`r`n", "`n")
    if ($LASTEXITCODE -ne 0) { throw "remote build failed with exit code $LASTEXITCODE" }
    Write-Host "[done] PC2 CC-AHC 50 Hz streaming bridge built cleanly!"
}
finally {
    Remove-Item -Path $AskPass -Force -ErrorAction SilentlyContinue
    Remove-Item Env:SSH_ASKPASS -ErrorAction SilentlyContinue
    Remove-Item Env:SSH_ASKPASS_REQUIRE -ErrorAction SilentlyContinue
}
