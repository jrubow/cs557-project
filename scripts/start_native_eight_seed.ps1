param(
    [string]$Study = 'runs\native-eight-seed-20261208'
)
$ErrorActionPreference = 'Stop'
# This launcher is manual. Preparing the study never calls it.
& (Join-Path $PSScriptRoot 'start_native_study.ps1') -Study $Study
