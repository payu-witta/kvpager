param(
    [Parameter(Mandatory)][string]$Commit,
    [Parameter(Mandatory)][string]$Unlock,
    [Parameter(Mandatory)][string]$Cache,
    [Parameter(Mandatory)][string]$Out,
    [Parameter(Mandatory)][ValidateSet("allocator", "gpu")][string]$Stage,
    [string]$KvRoot = "kv",
    [string]$Distro = "Ubuntu-24.04"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$env:KV_ROOT = $KvRoot
$env:WSLENV = "KV_ROOT"

$head = git -C $repo rev-parse HEAD
if ($head -ne $Commit) { throw "HEAD is $head, expected $Commit" }
if (git -C $repo status --porcelain) { throw "the work tree is not clean" }
New-Item -ItemType Directory -Force $Out | Out-Null

function ConvertTo-WslPath($path) {
    $full = (Resolve-Path -LiteralPath $path).Path
    "/mnt/" + $full.Substring(0, 1).ToLower() + ($full.Substring(2) -replace "\\", "/")
}

$unlockPath = ConvertTo-WslPath $Unlock
$cachePath = ConvertTo-WslPath $Cache
$outPath = ConvertTo-WslPath $Out

if ($Stage -eq "allocator") {
    $script = ConvertTo-WslPath (Join-Path $PSScriptRoot "experiment.sh")
    wsl -d $Distro -e bash -l $script confirm $Commit $cachePath $outPath $unlockPath
    if ($LASTEXITCODE -ne 0) { throw "the allocator run failed with exit code $LASTEXITCODE" }
    return
}

if ((Split-Path $Unlock -Leaf) -ne "CONFIRM_UNLOCKED.md" -or -not (Select-String -LiteralPath $Unlock -SimpleMatch $Commit -Quiet)) { throw "the confirm split is locked: $Unlock must be a CONFIRM_UNLOCKED.md that names $Commit" }
$apps = nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
if ($apps) { throw "another process is using the GPU: $apps" }
$lock = Join-Path (Split-Path (Resolve-Path -LiteralPath $Unlock).Path -Parent) "gpu0.lock"
$entry = "holder: confirm.ps1`nstart: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`ntimeout: 180 min`npurpose: confirm T-B and T-C at $Commit"
New-Item -ItemType File -Path $lock -Value $entry | Out-Null
try {
    $script = ConvertTo-WslPath (Join-Path $PSScriptRoot "gpu.sh")
    wsl -d $Distro -e bash -l $script $cachePath "$outPath/traces/confirm" "$outPath/results/confirm/gpu" 101
    if ($LASTEXITCODE -ne 0) { throw "the GPU run failed with exit code $LASTEXITCODE" }
} finally {
    Remove-Item -LiteralPath $lock
}
