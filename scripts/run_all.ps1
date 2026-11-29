<#
.SYNOPSIS
    Runs the three cinematic simulations one after another: fireball close-up, mushroom, sand.

.DESCRIPTION
    Before each simulation it checks the free space on the output disk against what that
    simulation writes and skips it (with a red message) when it would not fit, so a night is
    not lost on a run that stops half way. Each run is logged to <out>\<scene>.log and a
    summary is printed at the end. nukesim itself also stops cleanly before the disk is full.

    Runs are resumable: nukesim saves a checkpoint every 24 frames, and run_all passes
    --resume, so after a crash, a reboot or Ctrl+C the next .\run_all.bat continues each
    simulation from its last checkpoint. Simulations that finished are skipped (marker file
    <out>\<scene>.done); -Fresh starts everything from frame 1 again.

.EXAMPLE
    .\run_all.bat
    .\run_all.bat -Out G:\nukesim_out              (all three into G:\nukesim_out\<scene>)
    .\run_all.bat -Only mushroom,sand
    .\run_all.bat -Fresh                            (ignore checkpoints and finished runs)
#>
param(
    [string]$Out = "",                 # parent folder of the outputs (default: out\ in the project)
    [string[]]$Only = @(),             # subset: fireball, mushroom, sand
    [switch]$Force,                    # run even when the free space looks too small
    [switch]$Fresh,                    # start from frame 1 even where a checkpoint or a finished run exists
    [string]$Exe = "build\windows-ninja\nukesim.exe"
)

$ErrorActionPreference = 'Stop'
# Through the .bat the list arrives as one string: split it.
$Only = @($Only | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

# Order matters: the close-up first (it is the one that has to be redone), the sand last.
$shots = @(
    [pscustomobject]@{ Key = 'fireball'; Scene = 'scenes\fireball_closeup.toml'; Folder = 'fireball_closeup'; Gb = 175 },
    [pscustomobject]@{ Key = 'mushroom'; Scene = 'scenes\mushroom_20kt.toml';   Folder = 'mushroom_20kt';    Gb = 110 },
    [pscustomobject]@{ Key = 'sand';     Scene = 'scenes\sand_20kt.toml';       Folder = 'sand_20kt';        Gb = 35 }
)
if ($Only.Count -gt 0) {
    foreach ($o in $Only) {
        if (-not ($shots | Where-Object { $_.Key -eq $o })) { throw "unknown -Only entry '$o' (use fireball, mushroom, sand)" }
    }
    $shots = @($shots | Where-Object { $Only -contains $_.Key })
}

if (-not (Test-Path $Exe)) {
    Write-Host "$Exe not found: build first with .\build_windows.bat" -ForegroundColor Red
    exit 1
}
$Exe = (Resolve-Path $Exe).Path
$parent = if ($Out) { $Out } else { Join-Path $repo 'out' }
New-Item -ItemType Directory -Force -Path $parent | Out-Null
$parent = (Resolve-Path $parent).Path

function Get-FreeGb([string]$path) {
    $root = [System.IO.Path]::GetPathRoot($path)
    return [math]::Floor((New-Object System.IO.DriveInfo($root)).AvailableFreeSpace / 1GB)
}

$total = [math]::Round(($shots | Measure-Object -Property Gb -Sum).Sum)
Write-Host ("Running {0} simulation(s) into {1}: about {2} GB in all, {3} GB free now" -f $shots.Count, $parent, $total, (Get-FreeGb $parent))
Write-Host "Close Blender, games and the browser while it runs: they take GPU memory."

$results = @()
$stopped = $false
foreach ($s in $shots) {
    $dir = Join-Path $parent $s.Folder
    $marker = Join-Path $parent ($s.Folder + '.done')
    if ($stopped) {
        $results += [pscustomobject]@{ Simulation = $s.Key; Result = 'not started'; Time = '-'; Folder = $dir }
        continue
    }
    if ((Test-Path $marker) -and -not $Fresh) {
        Write-Host ("{0}: already finished ({1}), skipped; -Fresh runs it again" -f $s.Key, (Get-Content $marker -TotalCount 1)) -ForegroundColor Green
        $results += [pscustomobject]@{ Simulation = $s.Key; Result = 'already done'; Time = '-'; Folder = $dir }
        continue
    }
    # Frames of an earlier run in the same folder are overwritten (or, when resuming, already
    # written), so their space counts as free.
    $old = 0
    if (Test-Path $dir) {
        $old = [math]::Floor(((Get-ChildItem $dir -Filter *.vdb -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum) / 1GB)
    }
    $free = (Get-FreeGb $parent) + $old
    if ($free -lt $s.Gb -and -not $Force) {
        Write-Host ("SKIPPED {0}: needs about {1} GB, only {2} GB available (free some space or use -Out on another disk)" -f $s.Key, $s.Gb, $free) -ForegroundColor Red
        $results += [pscustomobject]@{ Simulation = $s.Key; Result = 'skipped (disk)'; Time = '-'; Folder = $dir }
        continue
    }
    $log = Join-Path $parent ($s.Folder + '.log')
    $resume = (-not $Fresh) -and (Test-Path (Join-Path $dir 'checkpoint.bin'))
    Write-Host ""
    Write-Host ("=== {0}: {1} -> {2} (log: {3}){4}" -f $s.Key, $s.Scene, $dir, $log, $(if ($resume) { ', continuing from the checkpoint' } else { '' })) -ForegroundColor Cyan
    Remove-Item $marker -ErrorAction SilentlyContinue
    $start = Get-Date
    $nsArgs = @($s.Scene, '--out', $dir)
    if (-not $Fresh) { $nsArgs += '--resume' }
    # Error lines arrive on stderr: keep them as plain text in the log instead of stopping the script.
    # A resumed run appends to the log of the interrupted one.
    $ErrorActionPreference = 'Continue'
    & $Exe @nsArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append:$resume
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $span = (Get-Date) - $start
    $time = '{0}h {1:00}m' -f [math]::Floor($span.TotalHours), $span.Minutes
    if ($code -eq 0) {
        Set-Content -Path $marker -Value ("finished {0:yyyy-MM-dd HH:mm}" -f (Get-Date))
        $result = 'done'
    } elseif ($code -eq 130) {
        # Ctrl+C: nukesim saved a checkpoint; do not start the next simulation.
        $result = 'stopped (run .\run_all.bat again to continue)'
        $stopped = $true
    } else {
        $result = "FAILED (exit $code, see the log; run .\run_all.bat again to continue from the last checkpoint)"
    }
    $results += [pscustomobject]@{ Simulation = $s.Key; Result = $result; Time = $time; Folder = $dir }
}

Write-Host ""
$results | Format-Table -AutoSize
if ($results | Where-Object { $_.Result -ne 'done' }) { exit 1 }
