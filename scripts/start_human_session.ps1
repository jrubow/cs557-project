param([string]$Participant = 'P01')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = 'C:\Users\Admin\Documents\Codex\cs557-env\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Activate the documented CS557 environment and run: python -m combat_rl.human_session --participant P01' }
Push-Location $projectRoot
try {
    & $pythonPath -m combat_rl.human_session --participant $Participant
    if ($LASTEXITCODE -ne 0) { throw "Session exited with code $LASTEXITCODE; partial logs/results were preserved." }
} finally { Pop-Location }
