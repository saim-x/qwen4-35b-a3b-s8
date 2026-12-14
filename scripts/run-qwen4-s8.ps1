# Push and run Qwen4-35B-A3B on Galaxy S8 (SM-G950F, Android 9 / API 28, 4 GB RAM)
param(
    [string]$Quant = "UD-IQ1_S",
    [string]$LocalModelRoot = "E:\qwen4-s8\models",
    [string]$Prompt = "Explain in two clear sentences how a mixture-of-experts language model works.",
    [int]$Tokens = 64,
    [int]$Ctx = 512,
    [int]$Threads = 4,
    [int]$IoThreads = 4,
    [ValidateSet("mmap", "warm", "anon", "pinned")]
    [string]$DenseWeights = "anon",
    [int]$CacheMb = 0,
    [int]$RowStreamMb = 16,
    [int]$NExpertUsed = 0,
    [switch]$SkipPush,
    [switch]$PlanOnly
)
$ErrorActionPreference = "Stop"

$localDir = Join-Path $LocalModelRoot $Quant
$remoteDir = "/data/local/tmp/models/$Quant"
$part1Name = "Qwen4-35B-A3B-$Quant-00001-of-00002.gguf"
$part2Name = "Qwen4-35B-A3B-$Quant-00002-of-00002.gguf"
$part1Local = Join-Path $localDir $part1Name
$part2Local = Join-Path $localDir $part2Name
$part1Remote = "$remoteDir/$part1Name"

adb wait-for-device

if (-not $SkipPush) {
    foreach ($p in @($part1Local, $part2Local)) {
        if (-not (Test-Path $p)) { throw "Missing model file: $p" }
    }
    adb shell "mkdir -p $remoteDir"
    foreach ($name in @($part1Name, $part2Name)) {
        $lpath = Join-Path $localDir $name
        $rpath = "$remoteDir/$name"
        $lsize = (Get-Item $lpath).Length
        $rsize = (adb shell "stat -c %s $rpath 2>/dev/null || echo 0").Trim()
        if ($rsize -eq "$lsize") {
            Write-Host "Already on S8 (exact size $lsize bytes): $name"
        } else {
            Write-Host "Pushing $name ($([math]::Round($lsize/1GB,2)) GB) to S8..."
            adb push $lpath $rpath
            if ($LASTEXITCODE -ne 0) { throw "adb push failed for $name" }
        }
    }
}

Write-Host "=== Trimming background RAM on S8 ==="
& (Join-Path $PSScriptRoot "s8-trim-ram.ps1")

$extraArgs = ""
if ($NExpertUsed -gt 0) { $extraArgs += " --n-expert-used $NExpertUsed" }
if ($PlanOnly) { $extraArgs += " --plan" }

$escapedPrompt = $Prompt.Replace("'", "'`"`'`"`'")
$cmd = @"
cd /data/local/tmp/bmoe
export LD_LIBRARY_PATH=/data/local/tmp/bmoe
export HOME=/data/local/tmp/bmoe
mkdir -p /data/local/tmp/bmoe/routing
./bmoe-cli \
  -m "$part1Remote" \
  -p '$escapedPrompt' \
  -n $Tokens \
  -c $Ctx \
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

Write-Host "=== Launching Qwen4-35B-A3B ($Quant) on Galaxy S8 ==="
adb shell $cmd
