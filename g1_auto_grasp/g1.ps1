<#
.SYNOPSIS
Short PowerShell wrapper for Unitree G1 common commands (g1_cmd.py).

.EXAMPLE
.\g1.ps1 status
.\g1.ps1 home-left
.\g1.ps1 collect -NoMoveReady
#>
$ErrorActionPreference = "Stop"
$env:NO_PROXY = "192.168.123.164,192.168.137.164"
$env:no_proxy = "192.168.123.164,192.168.137.164"

$CmdScript = Join-Path $PSScriptRoot "g1_cmd.py"
& python -u $CmdScript @args
exit $LASTEXITCODE
