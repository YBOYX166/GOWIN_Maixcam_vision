# Explicit SRAM-only local bench. No flash, server, adapter or Windows changes.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^(?:(?:guard42|osr[12]|osr[23]_guard42|dim42)_\d{8}_\d{6}_\d{6}_s[123]|mix42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s1)$')][string]$Run,
    [ValidatePattern('^osr3_host_\d{8}_\d{6}_\d{6}\.json$')][string]$Bridge,
    [Parameter(Mandatory)][int]$Interface,
    [Parameter(Mandatory)][string]$LocalAddress,
    [switch]$IsolatedCable,
    [switch]$Scan,
    [switch]$Program
)
$ErrorActionPreference='Stop'
# The unguarded OSR2 image is a timing/control experiment only. Its old
# intermediate OV5640 clock sequence was superseded before board testing.
if ($Program -and $Run -match '^osr2_\d') {
    throw 'OSR2 control is offline-only. Use a qualified osr2_guard42 candidate.'
}
$root=(Resolve-Path "$PSScriptRoot/../..").Path
function Confirm-DirectPort {
    $port=Get-NetAdapter -InterfaceIndex $Interface
    if ($port.Status -ne 'Up' -or $port.LinkSpeed -ne '1 Gbps' -or !$port.FullDuplex -or
        (Get-NetIPAddress -InterfaceIndex $Interface -AddressFamily IPv4).IPAddress -notcontains $LocalAddress -or
        (Get-NetRoute -InterfaceIndex $Interface -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue)) {
        throw 'Expected one dedicated, directly connected full-duplex 1GbE port'
    }
    return $port.MacAddress
}
$env:PG200_LOCAL_MAC=Confirm-DirectPort
$env:PG200_LOCAL_IP=$LocalAddress
if($Run.StartsWith('mix42_')){
    if(!$Bridge -or !$Run.EndsWith('_s1')){throw 'MIX42 requires an OSR3 handoff and a qualified seed 1'}
    $row=python -s -B -X utf8 "$PSScriptRoot/qualification_mix42.py" $Run $Bridge
}elseif($Run.StartsWith('osr3_guard42_')){
    if(!$Bridge){throw 'OSR3 requires its explicit native/RTL witness'}
    $row=python -s -B -X utf8 "$PSScriptRoot/qualification_osr3.py" $Run $Bridge
}elseif($Run.StartsWith('dim42_')){
    if($Bridge -or !$Run.EndsWith('_s1')){throw 'DIM42 must use its own OSR2 s1 evidence'}
    $row=python -s -B -X utf8 "$PSScriptRoot/qualification_dim42.py" $Run
}else{
    if($Bridge){throw 'OSR3 evidence cannot be supplied to another station'}
    $row=python -s -B -X utf8 "$PSScriptRoot/qualification.py" $Run
}
if($LASTEXITCODE){throw 'Build or receiver qualification failed'}
$data=$row|ConvertFrom-Json
if($Bridge -and ($data.host.bridge -cne $Bridge -or $data.host.reader.transport -cne 'OSR3' -or
   $data.host.reader.native.variant -cne 'ready3' -or
   $data.host.witness -notmatch '^[a-f0-9]{64}$')){throw 'Invalid OSR3 host/RTL witness'}
if($Run.StartsWith('mix42_') -and ($data.dim_camera.firmware -cne 'OSR3_DIM42' -or
    ($data.dim_camera.extra_step -join ',') -cne '15680,372' -or
    $data.dim_camera.parser -cnotmatch '^[a-f0-9]{64}$' -or $data.dim_camera.policy -cnotmatch '^[a-f0-9]{64}$' -or
    $data.inputs -cnotmatch '^[a-f0-9]{64}$')){throw 'MIX42 receiver or sensor identity is missing'}
$protocol=if($Run.StartsWith('mix42_')){'OSR3'}elseif($Run.StartsWith('dim42_')){'OSR2'}elseif($Run.StartsWith('osr')){$Run.Substring(0,4).ToUpperInvariant()}else{'OSC9'}
if($Run.StartsWith('dim42_') -and ($data.dim_camera.firmware -cne 'OSR2_DIM42' -or
    ($data.dim_camera.extra_step -join ',') -cne '15680,372' -or
    $data.dim_camera.parser -cnotmatch '^[a-f0-9]{64}$')){throw 'Unbound DIM42 operating point'}
if(!$data.receipt -or $data.epoch -ne 99 -or $data.sensor_class -ne 42 -or
   $data.measurement_verified -ne $false -or !$data.pass_internal -or !$data.private -or
   $data.mode -ne 'sram_only' -or $data.port -ne 52010 -or $data.run -ne $Run -or
   $data.transport -cne $protocol){throw 'Unqualified image'}
$bit=(Resolve-Path -LiteralPath $data.file).Path.Replace('\','/')
if ($bit -match '[^\x20-\x7e]|[{}]' -or !$bit.EndsWith('/contest_board_v9.sbit') -or
    (Get-FileHash -LiteralPath $bit).Hash -ne $data.sha){throw 'Unexpected image path or hash'}
if(!$Program -and !$Scan){"Verified $Run $($data.transport) $($data.sha)";exit 0}
if($Program -and (!$IsolatedCable -or $Scan)){throw 'Use -IsolatedCable -Program without -Scan for SRAM'}
$bin=if($env:PG200_PDS){$env:PG200_PDS}else{'D:/PDS_2025.2/PDS_2025.2-ads/bin'}
if(!(Test-Path -LiteralPath "$bin/cdt_cfg_shell.exe" -PathType Leaf)){throw 'Missing PDS configurator'}
$bench="$root/board_test_kit/results_v11/trial19_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
New-Item -ItemType Directory $bench | Out-Null
Write-Output $bench
Push-Location -LiteralPath $bench
try {
    $row|Set-Content -LiteralPath verified.json -Encoding utf8
    foreach($name in 'scan','load') {
        $cmd=@('cfg_scan_chain')
        if($name -eq 'load') {
            if(!$Program){break}
            if((Confirm-DirectPort) -ne $env:PG200_LOCAL_MAC -or
                (Get-NetUDPEndpoint -LocalPort 52010 -ErrorAction SilentlyContinue) -or
                (Get-FileHash -LiteralPath $bit).Hash -ne $data.sha){throw 'NIC/bit changed or receiver active'}
            $cmd+=@("cfg_assign_file -file {$bit}",'cfg_program')
        }
        $cmd+='exit'
        $cmd | Set-Content -LiteralPath "$bench/$name.tcl" -Encoding ascii
        $tcl=("$bench/$name.tcl").Replace('\','/')
        & "$bin/cdt_cfg_shell.exe" -ip 127.0.0.1 -port 65510 -file $tcl *> "$name.log"
        $rc=$LASTEXITCODE
        $out=Get-Content -LiteralPath "$name.log" -Raw
        if($rc -ne 0 -or $out -match '(?m)^E:' -or $out -notmatch 'cfg_scan_chain successfully' -or
           [regex]::Matches($out,'(?m)^Cable index ').Count -ne 1 -or
           [regex]::Matches($out,'(?m)^PG2L200H\s*$').Count -ne 1 -or
           [regex]::Matches($out,'This device configure situation').Count -ne 1){throw 'Wrong cable or device'}
        if($name -eq 'load' -and ($out -notmatch 'cfg_program successfully' -or $out -notmatch 'The done bit is 1')){
            throw 'SRAM not confirmed'
        }
        Write-Output "PG2L200H $name OK"
    }
    if($Program){"$(Get-Date -Format o) $Run DONE=1" | Tee-Object -FilePath result.txt}
} finally {
    Pop-Location
}
