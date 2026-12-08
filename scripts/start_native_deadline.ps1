param(
    [string]$Study = 'runs\native-five-seed-20h-20261208'
)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'start_native_study.ps1') -Study $Study
