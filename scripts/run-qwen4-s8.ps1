# Push and run Qwen4-35B-A3B v3 on Galaxy S8 (SM-G950F, Android 9 / API 28, 4 GB RAM)
param(
    [string]$Quant = "S8-Turbo",
    [string]$LocalModelRoot = "E:\qwen4-s8\models",
    [string]$Prompt = "Explain in two clear sentences how a mixture-of-experts language model works.",
    [int]$Tokens = 64,
    [int]$Ctx = 512,
    [int]$Threads = 8,
    [int]$IoThreads = 2,
    [ValidateSet("mmap", "warm", "anon", "pinned")]
    [string]$DenseWeights = "anon",
    [int]$CacheMb = 600,
    [double]$ExpertSubstitute = 0.15,
    [int]$RowStreamMb = 16,
    [int]$NExpertUsed = 6,
    [switch]$Turbo,
    [switch]$Exact,
    [switch]$DisableMali,
    [switch]$SkipPush,
    [switch]$PlanOnly
)
$ErrorActionPreference = "Stop"

if ($Turbo) {
    $NExpertUsed = 4
    if ($ExpertSubstitute -eq 0.15) { $ExpertSubstitute = 0.15 }
}
if ($Exact) {
    $ExpertSubstitute = 0
    if ($IoThreads -eq 2) { $IoThreads = 4 }
}

$localDir = Join-Path $LocalModelRoot $Quant
$remoteDir = "/data/local/tmp/models/$Quant"
$part1Name = "Qwen4-35B-A3B-$Quant-00001-of-00002.gguf"
$part2Name = "Qwen4-35B-A3B-$Quant-00002-of-00002.gguf"
$part1Local = Join-Path $localDir $part1Name
$part2Local = Join-Path $localDir $part2Name
if (-not (Test-Path $part2Local) -and $Quant -eq "S8-Turbo") {
    $part2Local = Join-Path (Join-Path $LocalModelRoot "UD-IQ1_S") "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
}
$part1Remote = "$remoteDir/$part1Name"

adb wait-for-device

if (-not $SkipPush) {
    foreach ($p in @($part1Local, $part2Local)) {
        if (-not (Test-Path $p)) { throw "Missing model file: $p" }
    }
    adb shell "mkdir -p $remoteDir"
    $pushPairs = @(
        @{ Local = $part1Local; Remote = "$remoteDir/$part1Name"; Name = $part1Name },
        @{ Local = $part2Local; Remote = "$remoteDir/$part2Name"; Name = $part2Name }
    )
    foreach ($item in $pushPairs) {
        $lsize = (Get-Item $item.Local).Length
        $rsize = (adb shell "stat -c %s $($item.Remote) 2>/dev/null || echo 0").Trim()
        if ($rsize -eq "$lsize") {
            Write-Host "Already on S8 (exact size $lsize bytes): $($item.Name)"
        } else {
            Write-Host "Pushing $($item.Name) ($([math]::Round($lsize/1GB,2)) GB) to S8..."
            adb push $item.Local $item.Remote
            if ($LASTEXITCODE -ne 0) { throw "adb push failed for $($item.Name)" }
        }
    }
}

Write-Host "=== Trimming background RAM on S8 ==="
& (Join-Path $PSScriptRoot "s8-trim-ram.ps1")

$extraArgs = ""
if ($CacheMb -gt 0) { $extraArgs += " --force-cache" }
if ($ExpertSubstitute -gt 0) { $extraArgs += " --expert-substitute $ExpertSubstitute" }
if ($NExpertUsed -gt 0) { $extraArgs += " --n-expert-used $NExpertUsed" }
if ($PlanOnly) { $extraArgs += " --plan" }
$maliEnv = if ($DisableMali) { "BMOE_MALI=0" } else { "BMOE_MALI=1" }

$escapedPrompt = $Prompt.Replace("'", "'`"`'`"`'")
$cmd = @"
cd /data/local/tmp/bmoe
export LD_LIBRARY_PATH=/data/local/tmp/bmoe:/vendor/lib64
export HOME=/data/local/tmp/bmoe
export $maliEnv
mkdir -p /data/local/tmp/bmoe/routing
./bmoe-cli \
  -m "$part1Remote" \
  -p '$escapedPrompt' \
  -n $Tokens \
  -c $Ctx \
  --ctx-checkpoints 0 \
  -t $Threads \
  --moe-stream \
  --overlap \
  --cache-mb $CacheMb \
  --io-threads $IoThreads \
  --dense-weights $DenseWeights \
  --row-stream \
  --row-stream-mb $RowStreamMb \
  --routing-dir /data/local/tmp/bmoe/routing \
  --temp 0.6 \
  $extraArgs 2>&1 | grep -v "WARNING: linker"
"@

Write-Host "=== Launching Qwen4-35B-A3B v3 ($Quant, k=$NExpertUsed, cache=${CacheMb}MiB, sub=$ExpertSubstitute, t=$Threads, $maliEnv) on Galaxy S8 ==="
adb shell $cmd
