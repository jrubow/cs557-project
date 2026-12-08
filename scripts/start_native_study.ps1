param(
    [string]$Study = 'runs\native-ppo-study-20261207'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$studyPath = if ([System.IO.Path]::IsPathRooted($Study)) { $Study } else { Join-Path $projectRoot $Study }
$studyPath = (Resolve-Path -LiteralPath $studyPath).Path
if (Test-Path -LiteralPath (Join-Path $studyPath 'SUPERSEDED.json')) {
    throw 'This queue was superseded. Use scripts\start_native_deadline.ps1 for the current five-seed plan.'
}
$protocol = Get-Content -LiteralPath (Join-Path $studyPath 'protocol.json') -Raw | ConvertFrom-Json
$pythonPath = $protocol.python
$queueScript = Join-Path $studyPath 'source\scripts\run_native_study.py'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdoutPath = Join-Path $studyPath "launcher-$stamp.out.log"
$stderrPath = Join-Path $studyPath "launcher-$stamp.err.log"
$process = Start-Process -FilePath $pythonPath -ArgumentList @(
    ('"' + $queueScript + '"'), '--run', '--study', ('"' + $studyPath + '"')
) -WorkingDirectory (Join-Path $studyPath 'source') -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
Write-Output "Started queue process $($process.Id)."
Write-Output "Status: $(Join-Path $studyPath 'status.json')"
Write-Output "Startup errors: $stderrPath"
