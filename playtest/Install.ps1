param(
    [string]$GameDirectory = (Join-Path $env:APPDATA '.minecraft'),
    [string]$Participant = 'P02',
    [switch]$NonInteractive
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Participant -notmatch '^P[0-9]{2,3}$') { throw 'Use an anonymous participant code such as P02.' }
if (-not $NonInteractive) {
    Write-Host 'Close Minecraft before installing. This adds a new world; existing worlds are untouched.'
    Write-Host "Minecraft game directory: $GameDirectory"
    $answer = Read-Host 'Press Enter to use this directory, or enter a custom Minecraft game directory'
    if ($answer.Trim()) { $GameDirectory = $answer.Trim().Trim('"') }
}
$GameDirectory = [IO.Path]::GetFullPath($GameDirectory)
$receiptPath = Join-Path $PSScriptRoot 'installation.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'This package has already been installed. Reuse the installed world; do not reset a scored attempt.' }
$source = Join-Path $PSScriptRoot 'world'
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'world-sha256.json') -Raw | ConvertFrom-Json
foreach ($entry in $manifest.PSObject.Properties) {
    $file = Join-Path $source $entry.Name
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $entry.Value) { throw "Package verification failed: $($entry.Name)" }
}
$saves = Join-Path $GameDirectory 'saves'
$destination = Join-Path $saves "CS557-ENDLESS-$Participant"
if (Test-Path -LiteralPath $destination) { throw "World already exists. Nothing overwritten: $destination" }
New-Item -ItemType Directory -Path $saves -Force | Out-Null
Copy-Item -LiteralPath $source -Destination $destination -Recurse
$receipt = [ordered]@{
    participant = $Participant
    installed_utc = [DateTime]::UtcNow.ToString('o')
    game_directory = $GameDirectory
    world = $destination
    minecraft_version = '1.21'
    protocol = 'one scored attempt, no endless practice'
}
$receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding UTF8
Write-Host "Installed: $destination" -ForegroundColor Green
Write-Host 'Use Minecraft JAVA EDITION, release 1.21 exactly.'
Write-Host 'In Singleplayer, open: CS557 COLLABORATOR - Endless'
Write-Host 'Read START-HERE.txt before starting. The arena waits for you; opening it does not start combat.'
