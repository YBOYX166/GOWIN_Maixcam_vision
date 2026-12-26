# Offline qualification by default. Only -Build invokes a new PDS compilation.
[CmdletBinding(DefaultParameterSetName = 'Check')]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^osr3_guard42_\d{8}_\d{6}_\d{6}_s[123]$')]
    [string]$Run,
    [Parameter(ParameterSetName = 'Check')][switch]$CheckOnly,
    [Parameter(ParameterSetName = 'Build', Mandatory)][switch]$Build
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$project = (Resolve-Path -LiteralPath "$root/.sim_out/v19/$Run").Path
$gate = "$PSScriptRoot/board19_osr3_gate.py"
$bin = if ($env:PG200_PDS) { $env:PG200_PDS } else { 'D:/PDS_2025.2/PDS_2025.2-ads/bin' }
$exe = (Resolve-Path -LiteralPath "$bin/pds_shell.exe").Path

function Test-OSR3Evidence {
    python -s -B -X utf8 $gate $Run --preflight
    if ($LASTEXITCODE -ne 0) { throw 'OSR3 evidence failed or changed' }
}

function Assert-OSR3Slot {
    foreach ($name in 'build.log','status.log','compiler.err','prj_tasks','contest_board_v9.pds','build.once') {
        if (Test-Path -LiteralPath "$project/$name") { throw 'A fresh OSR3 project is required' }
    }
    if (Get-Process -Name pds_shell -ErrorAction SilentlyContinue) { throw 'Another compiler is active' }
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($project))
    if ($drive.AvailableFreeSpace -lt 10GB) { throw 'Insufficient disk space' }
    $system = Get-CimInstance -ClassName Win32_OperatingSystem
    if ($system.FreeVirtualMemory -lt 6400000 -or $system.FreePhysicalMemory -lt 2097152) {
        throw 'Insufficient memory headroom'
    }
}
if ($Build) { Assert-OSR3Slot }
Test-OSR3Evidence
if (-not $Build) {
    Write-Output 'PASS OSR3 offline evidence. No PDS invocation.'
    return
}
Assert-OSR3Slot
$guard = [IO.File]::Open("$project/build.once", [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
$guard.Dispose()
$status = "$project/status.log"
$previous = $env:GBE_V9_SEED
try {
    $env:GBE_V9_SEED = $Run.Substring($Run.Length - 1)
    "$(Get-Date -Format o) START $Run" | Set-Content -LiteralPath $status -Encoding ascii
    $tcl = "$project/panel_implementation/run.tcl".Replace('\','/')
    $compiler = Start-Process -FilePath $exe -WorkingDirectory $project -ArgumentList '-file', ('"'+$tcl+'"') -WindowStyle Hidden -PassThru -RedirectStandardOutput "$project/build.log" -RedirectStandardError "$project/compiler.err"
    $compiler.WaitForExit()
    if ($compiler.ExitCode -ne 0 -or -not (Select-String -Quiet -Pattern '^GBE_V9_COMPLETE\s*$' -LiteralPath "$project/build.log")) {
        throw 'PDS did not produce a complete OSR3 implementation'
    }
    Test-OSR3Evidence
    "$(Get-Date -Format o) DONE $Run" | Add-Content -LiteralPath $status -Encoding ascii
} catch {
    "$(Get-Date -Format o) FAILED $Run" | Add-Content -LiteralPath $status -Encoding ascii
    throw
} finally {
    $env:GBE_V9_SEED = $previous
}
