param([string]$VideoPath, [string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$receipt = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'installation.json') -Raw | ConvertFrom-Json
$world = $receipt.world
if (-not (Test-Path -LiteralPath $world)) { throw 'Installed arena world was not found.' }
# A running Minecraft world holds session.lock. Never collect a half-written save.
$lock = Join-Path $world 'session.lock'
if (Test-Path -LiteralPath $lock) {
    try { $handle = [IO.File]::Open($lock, 'Open', 'ReadWrite', 'None'); $handle.Dispose() }
    catch { throw 'Save and Quit the arena before collecting results.' }
}
$logPath = Join-Path $receipt.game_directory 'logs/latest.log'
$lines = @(Get-Content -LiteralPath $logPath | Where-Object { $_ -match '\[CHAT\] CS557_' })
$starts = @($lines | Where-Object { $_ -match 'CS557_START:' })
$results = @($lines | Where-Object { $_ -match 'CS557_RESULT kills=(\d+) batches=(\d+) ticks=(\d+) reason=(death|time)' })
if ($starts.Count -ne 1 -or $results.Count -ne 1) {
    throw 'Expected one start and one completed attempt in latest.log. Do not replay: keep the world and video, and contact the organizer. Collect before restarting Minecraft.'
}
$match = [regex]::Match($results[0], 'CS557_RESULT kills=(\d+) batches=(\d+) ticks=(\d+) reason=(death|time)')
$kills = [int]$match.Groups[1].Value
$batches = [int]$match.Groups[2].Value
$ticks = [int]$match.Groups[3].Value
if ($ticks -lt 1 -or $ticks -gt 6000 -or $kills -lt 3*$batches -or $kills -gt 3*$batches+3) {
    throw 'Unexpected score or timer. Preserve the world and video for the organizer.'
}
$expected = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'world-sha256.json') -Raw | ConvertFrom-Json
foreach ($entry in $expected.PSObject.Properties) {
    if ($entry.Name -eq 'level.dat') { continue }
    if ((Get-FileHash -LiteralPath (Join-Path $world $entry.Name) -Algorithm SHA256).Hash -ne $entry.Value) {
        throw "Arena/protocol changed: $($entry.Name). Preserve the files for the organizer."
    }
}
if (-not $VideoPath) {
    Add-Type -AssemblyName System.Windows.Forms
    $picker = New-Object System.Windows.Forms.OpenFileDialog
    $picker.Title = 'Choose the FULL scored-attempt recording (not the recording check)'
    $picker.Filter = 'Video files (*.mp4;*.mkv)|*.mp4;*.mkv'
    $picker.InitialDirectory = Join-Path ([Environment]::GetFolderPath('MyVideos')) 'Captures'
    if ($picker.ShowDialog() -ne 'OK') { throw 'No video selected. Nothing exported.' }
    $VideoPath = $picker.FileName
    $picker.Dispose()
}
$video = Get-Item -LiteralPath $VideoPath
if ($video.PSIsContainer -or $video.Extension -notin @('.mp4', '.mkv') -or $video.Length -eq 0) { throw 'Select a nonempty MP4 or MKV recording.' }
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $PSScriptRoot 'results' }
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')
$destination = Join-Path $OutputDirectory "CS557-$($receipt.participant)-$stamp"
if (Test-Path -LiteralPath $destination) { throw 'Export directory already exists.' }
New-Item -ItemType Directory -Path $destination -Force | Out-Null
$videoName = 'human-endless-original' + $video.Extension.ToLowerInvariant()
Copy-Item -LiteralPath $video.FullName -Destination (Join-Path $destination $videoName)
Copy-Item -LiteralPath (Join-Path $world 'cs557-protocol.json') -Destination (Join-Path $destination 'protocol.json')
$lines | Set-Content -LiteralPath (Join-Path $destination 'attempt-events.txt') -Encoding UTF8
foreach ($name in @('level.dat','data/command_storage_cs557.dat','data/scoreboard.dat')) {
    $path = Join-Path $world $name
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination (Join-Path $destination ([IO.Path]::GetFileName($path)))
    }
}
$options = Join-Path $receipt.game_directory 'options.txt'
if (Test-Path -LiteralPath $options) {
    Get-Content -LiteralPath $options | Where-Object { $_ -match '^(gamma|fov|sensitivity|fullscreen|renderDistance|simulationDistance|maxFps|enableVsync|graphicsMode|guiScale):' } |
        Set-Content -LiteralPath (Join-Path $destination 'display-settings.txt') -Encoding UTF8
}
$result = [ordered]@{
    participant = $receipt.participant
    task = 'native_human_endless_batch'
    attempt = 1
    kills = $kills
    batches_completed = $batches
    elapsed_game_ticks = $ticks
    elapsed_game_seconds = $ticks/20.0
    terminal_reason = $match.Groups[4].Value
    scenario_seed = 52002
    source_log_line = $results[0]
    video = $videoName
    video_sha256 = (Get-FileHash -LiteralPath $video.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    video_review_pending = $true
    exported_utc = [DateTime]::UtcNow.ToString('o')
    comparison = 'One collaborator attempt; keep separate from P01 and the selected best-of-three agent showcase.'
}
$result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $destination 'result.json') -Encoding UTF8
$hashes = [ordered]@{}
Get-ChildItem -LiteralPath $destination -File | ForEach-Object { $hashes[$_.Name] = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
$hashes | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $destination 'sha256.json') -Encoding UTF8
$zip = "$destination.zip"
Compress-Archive -LiteralPath $destination -DestinationPath $zip
Write-Host "Saved $kills kills, $batches batches, $($ticks/20.0) game seconds." -ForegroundColor Green
Write-Host "Send this ZIP to the organizer: $zip"
Write-Host 'Keep the original recording. The organizer still needs to review the video.'
