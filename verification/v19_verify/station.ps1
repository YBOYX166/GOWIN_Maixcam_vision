# Reuse an explicitly selected proof, for this PC only. No adapter or flash writes.
[CmdletBinding()]
param([switch]$CheckOnly, [switch]$Program, [switch]$IsolatedCable, [switch]$Recheck,
      [switch]$Bench, [ValidateSet(60,600)][int]$Seconds=60,
      [ValidateSet('depth','depth-xyz','depth-full','xyz','full')][string]$View,
      [switch]$Enhanced, [switch]$Basic, [string]$WorkerCores)
$ErrorActionPreference="Stop"
Set-StrictMode -Version Latest
if($PSBoundParameters.ContainsKey('WorkerCores') -and
    ($Program -or $CheckOnly -or $IsolatedCable -or $Recheck -or $WorkerCores -notmatch '^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$')){
    throw 'Use -WorkerCores with an explicit CPU list only for live or -Bench.'
}
if($Basic -and $Enhanced){throw 'Select only one display profile.'}
if(($Basic -or $Enhanced) -and ($Program -or $CheckOnly -or $IsolatedCable -or $Recheck)){
    throw 'Use -Basic or -Enhanced only for a live station or -Bench.'
}
if($Program -ne $IsolatedCable -or ($Program -and $CheckOnly)){throw "Specify -Program -IsolatedCable together for SRAM"}
if($Recheck -and ($CheckOnly -or $Program -or $Bench -or $IsolatedCable)){
    throw 'Use -Recheck alone. This mode cannot program SRAM.'
}
if(($Bench -and ($CheckOnly -or $Program)) -or
    (!$Bench -and ($PSBoundParameters.ContainsKey('Seconds') -or $PSBoundParameters.ContainsKey('View')))){
    throw 'Use -Bench [-Seconds 60|600] alone. This mode cannot program SRAM.'
}
$root=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
if(!$CheckOnly -and !$Recheck -and !$Program -and
    !(Test-Path -LiteralPath "$root/.sim_out/v19/active_station.json" -PathType Leaf)){
    throw 'No selected V19 station. Verify the board and select a matching proof19 receipt first.'
}
$cards=@(Get-NetAdapter -Physical | Where-Object {
    $_.Status -eq 'Up' -and $_.FullDuplex -and $_.LinkSpeed -eq '1 Gbps' -and $_.MediaType -eq '802.3' -and
    !(Get-NetRoute -InterfaceIndex $_.ifIndex -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue)
})
if($cards.Count -ne 1){throw 'Expected one isolated 1GbE physical port'}
$card=$cards[0]
$ip=@(Get-NetIPAddress -InterfaceIndex $card.ifIndex -AddressFamily IPv4 | Where-Object AddressState -eq 'Preferred')
if($ip.Count -ne 1){throw "Expected one local IPv4 on the dedicated cable"}
$env:PG200_LOCAL_IP=$ip[0].IPAddress
$env:PG200_LOCAL_MAC=$card.MacAddress
$env:PG200_ADAPTER=$card.Name
if($Recheck){
    if(Get-NetUDPEndpoint -LocalPort 52010 -ErrorAction SilentlyContinue){throw 'Close the active receiver first'}
    & python -s -B -X utf8 -u "$PSScriptRoot/selection.py" --recheck
    exit $LASTEXITCODE
}
$displayArgs=@()
if($Enhanced){$displayArgs+='--enhanced'}
if($Basic){$displayArgs+='--basic'}
if($PSBoundParameters.ContainsKey('WorkerCores')){$displayArgs+=@('--worker-cores',$WorkerCores)}
if($Bench){
    if(Get-NetUDPEndpoint -LocalPort 52010 -ErrorAction SilentlyContinue){throw 'Close the active receiver first'}
    # Only the independent display check needs Node, Playwright and Edge.
    $modules=Join-Path $HOME '.cache\codex-runtimes\codex-primary-runtime\dependencies\node\node_modules'
    if(!$env:NODE_PATH -and (Test-Path -LiteralPath "$modules\playwright\package.json" -PathType Leaf)){
        $env:NODE_PATH=$modules
    }
    if($PSBoundParameters.ContainsKey('View')){$displayArgs+=@('--view',$View)}
    & python -s -B -X utf8 -u "$PSScriptRoot/selection.py" --bench $Seconds @displayArgs
    exit $LASTEXITCODE
}
if(!$Program -and !$CheckOnly){
    & python -s -B -X utf8 -u "$PSScriptRoot/selection.py" --live @displayArgs
    exit $LASTEXITCODE
}
$run=& python -s -B -X utf8 -u "$PSScriptRoot/selection.py" --inspect
if($LASTEXITCODE -or @($run).Count -ne 1 -or $run -notmatch '^(?:(?:guard42|osr[12]|osr[23]_guard42|dim42)_\d{8}_\d{6}_\d{6}_s[123]|mix42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s1)$'){
    throw 'Unverified station selection. No fallback.'
}
$load=@('-NoProfile','-NonInteractive','-File',"$PSScriptRoot/load_candidate.ps1",
        '-Interface',$card.ifIndex,'-LocalAddress',$env:PG200_LOCAL_IP,'-Run',$run)
if($run.StartsWith('osr3_guard42_') -or $run.StartsWith('mix42_')){
    $witness=python -s -B -X utf8 "$PSScriptRoot/selection.py" --witness $run
    if($LASTEXITCODE -or @($witness).Count -ne 1 -or $witness -cnotmatch '^osr3_host_\d{8}_\d{6}_\d{6}\.json$'){
        throw 'Missing OSR3 native/RTL witness'
    }
    $load+=@('-Bridge',$witness)
}
if($CheckOnly){
    & pwsh.exe @load
    exit $LASTEXITCODE
}
if(Get-NetUDPEndpoint -LocalPort 52010 -ErrorAction SilentlyContinue){throw 'Close the active receiver first'}
Write-Host "Qualifying and loading selected local SRAM. Do not disconnect the PG200."
$output=@(& pwsh.exe @load -IsolatedCable -Program)
if($LASTEXITCODE -or $output.Count -ne 4 -or !$output[-1].EndsWith(" $run DONE=1")){
    throw 'SRAM load did not complete'
}
$folder=(Resolve-Path -LiteralPath $output[0]).Path
$wired=Split-Path -Path $folder -Leaf
if($wired -notmatch '^trial19_\d{8}_\d{6}_\d{3}$' -or $folder -ne (Join-Path $root "board_test_kit\results_v11\$wired")){
    throw 'Missing local result'
}
Write-Host "SRAM loaded. Verifying the live network and C1/D1 on COM9."
$log=@(& python -s -B -X utf8 -u "$PSScriptRoot/prove_live.py" $wired --seconds 20 --reader iocp)
$log|ForEach-Object {Write-Host $_}
if($LASTEXITCODE -or $log.Count -lt 1 -or $log[0] -notmatch '^(proof19_\d{8}_\d{6}_\d{6}) '){
    throw "No matching C1/D1 proof. Selection unchanged."
}
$proof=($log[0] -split ' ')[0]
& python -s -B -X utf8 -u "$PSScriptRoot/selection.py" --select $proof
if($LASTEXITCODE){throw 'Proof failed to qualify for live use'}
Write-Host "Verified. Run OmniStereo.cmd live."
