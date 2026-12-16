# Push and/or run Qwen4-35B-A3B v3 CLI on Galaxy S8 (SM-G950F, Android 9 / API 28, 4 GB RAM)
param(
    [string]$Quant = "S8-Turbo",
    [string]$LocalModelRoot = $(if ($env:BMOE_MODELS_DIR) { $env:BMOE_MODELS_DIR } else { Join-Path (Split-Path -Parent $PSScriptRoot) "models" }),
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
    [switch]$TrimRam,
    [switch]$PushOnly,
    [switch]$SkipPush,
    [switch]$PlanOnly
)
$ErrorActionPreference = "Stop"

if ($Turbo -and $Exact) {
    throw "Conflicting switches: -Turbo (k=4) and -Exact (k=8, sub=0) cannot be combined."
}
if ($Turbo) {
    $NExpertUsed = 4
}
if ($Exact) {
    $NExpertUsed = 8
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
$part2Remote = "$remoteDir/$part2Name"

adb wait-for-device

if (-not $SkipPush) {
    foreach ($p in @($part1Local, $part2Local)) {
        if (-not (Test-Path $p)) {
            throw "Missing local model file: $p`nSet -LocalModelRoot or `$env:BMOE_MODELS_DIR (or run .\scripts\download-model.ps1 and python .\scripts\make-s8-turbo-gguf.py)."
        }
    }
    adb shell "mkdir -p $remoteDir"
    $pushPairs = @(
        @{ Local = $part1Local; Remote = $part1Remote; Name = $part1Name },
        @{ Local = $part2Local; Remote = $part2Remote; Name = $part2Name }
    )
    foreach ($item in $pushPairs) {
        $lsize = (Get-Item $item.Local).Length
        $rawSize = adb shell "stat -c %s $($item.Remote) 2>/dev/null || echo 0"
        $rsize = if ($rawSize) { ("$rawSize").Trim() } else { "0" }
        if ($rsize -eq "$lsize") {
            Write-Host "Already on S8 (exact size $lsize bytes): $($item.Name)"
        } else {
            Write-Host "Pushing $($item.Name) ($([math]::Round($lsize/1GB,2)) GB) to S8..."
            adb push $item.Local $item.Remote
            if ($LASTEXITCODE -ne 0) { throw "adb push failed for $($item.Name)" }
        }
    }
    if ($PushOnly) {
        Write-Host "Model upload verified in $remoteDir."
        exit 0
    }
}

# Verify both remote shards exist before running
$verifyCmd = "test -f '$part1Remote' && test -f '$part2Remote' && echo OK || echo MISSING"
$verifyOut = (adb shell $verifyCmd)
if (("$verifyOut").Trim() -ne "OK") {
    throw "Model shards missing on device under $remoteDir. Run without -SkipPush (or run with -PushOnly first)."
}

if ($TrimRam -and -not $PlanOnly) {
    Write-Host "=== Trimming background RAM on S8 (-TrimRam requested) ==="
    & (Join-Path $PSScriptRoot "s8-trim-ram.ps1") -Force
}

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
"@ -replace "`r`n", "`n"

Write-Host "=== Launching Qwen4-35B-A3B v3 ($Quant, k=$NExpertUsed, cache=${CacheMb}MiB, sub=$ExpertSubstitute, t=$Threads, $maliEnv) on Galaxy S8 ==="
adb shell $cmd
