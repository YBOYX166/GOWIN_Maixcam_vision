# Default to read-only checks. Explicit -Build is required for a new PDS run.
[CmdletBinding(DefaultParameterSetName = 'Check')]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^mix42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s1$')]
    [string]$Run,
    [Parameter(ParameterSetName = 'Check')][switch]$CheckOnly,
    [Parameter(ParameterSetName = 'Build', Mandatory)][switch]$Build
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$project = (Resolve-Path -LiteralPath "$root/.sim_out/v19/$Run").Path
$stage = "$PSScriptRoot/board19_mix42_stage.py"
$gate = "$PSScriptRoot/board19_mix42_gate.py"

function Test-Mix42Evidence {
    python -s -B -X utf8 -u $stage --verify $Run
    if ($LASTEXITCODE -ne 0) { throw 'MIX42 source or toolchain drift' }
    if (-not (Test-Path -LiteralPath $gate -PathType Leaf)) { throw 'MIX42 preflight gate is required' }
    python -s -B -X utf8 -u $gate $Run --preflight
    if ($LASTEXITCODE -ne 0) { throw 'MIX42 preflight failed or changed' }
}

function Assert-Mix42Slot {
    foreach ($name in 'build.log','status.log','compiler.err','prj_tasks','contest_board_v9.pds','build.once') {
        if (Test-Path -LiteralPath "$project/$name") { throw 'A fresh MIX42 project is required' }
    }
    if (Get-Process -Name pds_shell -ErrorAction SilentlyContinue) { throw 'Another compiler is active' }
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($project))
    if ($drive.AvailableFreeSpace -lt 10GB) { throw 'Insufficient disk space' }
    $system = Get-CimInstance -ClassName Win32_OperatingSystem
    if ($system.FreeVirtualMemory -lt 6400000 -or $system.FreePhysicalMemory -lt 2097152) {
        throw 'Insufficient memory headroom'
    }
}

if ($Build) { Assert-Mix42Slot }
Test-Mix42Evidence
if (-not $Build) {
    Write-Output 'PASS MIX42 offline evidence. No PDS invocation.'
    return
}

$bin = if ($env:PG200_PDS) { $env:PG200_PDS } else { 'D:/PDS_2025.2/PDS_2025.2-ads/bin' }
$exe = (Resolve-Path -LiteralPath "$bin/pds_shell.exe").Path
Assert-Mix42Slot
$guard = [IO.File]::Open("$project/build.once", [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
$guard.Dispose()
$status = "$project/status.log"
$previous = $env:GBE_V9_SEED
$stream = [IO.File]::Open($status, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
$writer = [IO.StreamWriter]::new($stream, [Text.Encoding]::ASCII)
try {
    $env:GBE_V9_SEED = '1'
    $writer.AutoFlush = $true
    $writer.WriteLine("$(Get-Date -Format o) START $Run")
    $tcl = "$project/panel_implementation/run.tcl".Replace('\','/')
    $compiler = Start-Process -FilePath $exe -WorkingDirectory $project -ArgumentList '-file', ('"'+$tcl+'"') -WindowStyle Hidden -PassThru -RedirectStandardOutput "$project/build.log" -RedirectStandardError "$project/compiler.err"
    $compiler.WaitForExit()
    if ($compiler.ExitCode -ne 0 -or
        (Get-Item -LiteralPath "$project/compiler.err").Length -ne 0 -or
        @(Select-String -Pattern '^GBE_V9_COMPLETE\s*$' -LiteralPath "$project/build.log").Count -ne 1) {
        throw 'PDS did not produce one clean MIX42 implementation'
    }
    Test-Mix42Evidence
    $writer.WriteLine("$(Get-Date -Format o) DONE $Run")
} catch {
    $writer.WriteLine("$(Get-Date -Format o) FAILED $Run")
    throw
} finally {
    $writer.Dispose()
    $env:GBE_V9_SEED = $previous
}
