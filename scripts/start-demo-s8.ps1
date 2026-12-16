# Start the live Qwen4-35B-A3B v3 demo chat server on Galaxy S8 (SM-G950F)
# Defaults to loopback (127.0.0.1:8787) and never stops unrelated user apps unless -TrimRam is passed.
param(
    [string]$Quant = "S8-Turbo",
    [int]$Port = 8787,
    [int]$Ctx = 512,
    [int]$Threads = 4,
    [int]$IoThreads = 2,
    [int]$CacheMb = 350,
    [double]$ExpertSubstitute = 0.15,
    [int]$NExpertUsed = 6,
    [ValidateSet("mmap", "warm", "anon")]
    [string]$DenseWeights = "anon",
    [switch]$Turbo,
    [switch]$Exact,
    [switch]$DisableMali,
    [switch]$TrimRam,
    [switch]$AllowLan,
    [string]$ApiKey = "",
    [switch]$OpenOnPhone = $true,
    [switch]$Stop
)
$ErrorActionPreference = "Stop"

if ($Turbo -and $Exact) {
    throw "Conflicting switches: -Turbo (k=4) and -Exact (k=8, sub=0) cannot be combined."
}
if ($Turbo) { $NExpertUsed = 4 }
if ($Exact) {
    $NExpertUsed = 8
    $ExpertSubstitute = 0
    if ($IoThreads -eq 2) { $IoThreads = 4 }
}
if ($Port -lt 1024 -or $Port -gt 65535) {
    throw "Port must be between 1024 and 65535 (got $Port)."
}
if ($AllowLan -and [string]::IsNullOrWhiteSpace($ApiKey)) {
    throw "-AllowLan binds 0.0.0.0 on your local network and requires -ApiKey <secret>. Omit -AllowLan for loopback-only (127.0.0.1) access."
}

adb wait-for-device

$pidFile = "/data/local/tmp/bmoe/server.pid"
function Stop-ManagedServer {
    $stopCmd = @"
if [ -f "$pidFile" ]; then
  PID=`$(cat "$pidFile" 2>/dev/null)
  if [ -n "`$PID" ] && kill -0 "`$PID" 2>/dev/null; then
    kill "`$PID" 2>/dev/null || true
    sleep 1
    kill -9 "`$PID" 2>/dev/null || true
  fi
  rm -f "$pidFile"
fi
"@ -replace "`r`n", "`n"
    adb shell $stopCmd | Out-Null
}

if ($Stop) {
    Stop-ManagedServer
    Write-Host "Stopped managed bmoe-server on Galaxy S8."
    exit 0
}

# Verify engine binary and BOTH model shards exist on device BEFORE touching any running server
$modelPart1 = "/data/local/tmp/models/$Quant/Qwen4-35B-A3B-$Quant-00001-of-00002.gguf"
$modelPart2 = "/data/local/tmp/models/$Quant/Qwen4-35B-A3B-$Quant-00002-of-00002.gguf"
$checkCmd = @"
for f in /data/local/tmp/bmoe/bmoe-server "$modelPart1" "$modelPart2"; do
  if [ ! -f "`$f" ]; then
    echo "MISSING:`$f"
  fi
done
"@ -replace "`r`n", "`n"
$missing = @(adb shell $checkCmd | Where-Object { $_ -like "MISSING:*" })
if ($missing.Count -gt 0) {
    Write-Host "Required files are missing on the Galaxy S8:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    throw "Run .\scripts\deploy-s8.ps1 and .\scripts\run-qwen4-s8.ps1 -PushOnly first."
}

Stop-ManagedServer

if ($TrimRam) {
    Write-Host "=== Trimming background RAM on Galaxy S8 (-TrimRam requested) ==="
    & (Join-Path $PSScriptRoot "s8-trim-ram.ps1") -Force
}

$bindHost = if ($AllowLan) { "0.0.0.0" } else { "127.0.0.1" }
$authFlag = if ($AllowLan) { "  --api-key `"$ApiKey`"" } else { "  --no-api-key" }
$maliEnv = if ($DisableMali) { "BMOE_MALI=0" } else { "BMOE_MALI=1" }

$optLines = ""
if ($CacheMb -gt 0) { $optLines += " \`n  --force-cache" }
if ($ExpertSubstitute -gt 0) { $optLines += " \`n  --expert-substitute $ExpertSubstitute" }
if ($NExpertUsed -gt 0) { $optLines += " \`n  --n-expert-used $NExpertUsed" }

# Push pure-LF launcher script that records its own PID
$runSh = @"
#!/system/bin/sh
export LD_LIBRARY_PATH=/data/local/tmp/bmoe:/vendor/lib64
export HOME=/data/local/tmp/bmoe
export $maliEnv
echo `$`$ > "$pidFile"
exec /data/local/tmp/bmoe/bmoe-server \
  --host $bindHost \
  --port $Port \
$authFlag \
  --chat-only \
  --no-auto \
  --ui-dir /data/local/tmp/bmoe/ui \
  --data-dir /data/local/tmp/bmoe/data \
  --models-dir /data/local/tmp/models \
  -m "$modelPart1" \
  -c $Ctx \
  --ctx-checkpoints 0 \
  -t $Threads \
  --moe-stream \
  --overlap \
  --cache-mb $CacheMb \
  --io-threads $IoThreads \
  --dense-weights $DenseWeights \
  --row-stream \
  --row-stream-mb 16$optLines
"@
$tmpSh = Join-Path $env:TEMP "bmoe_run_server.sh"
[System.IO.File]::WriteAllText($tmpSh, ($runSh -replace "`r`n", "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))

Write-Host "=== Starting bmoe-server on Galaxy S8 ($bindHost`:$Port, k=$NExpertUsed, sub=$ExpertSubstitute, cache=${CacheMb}MiB, $maliEnv) ==="
adb shell "mkdir -p /data/local/tmp/bmoe/data /data/local/tmp/bmoe/routing && rm -f /data/local/tmp/bmoe/server.log"
adb push $tmpSh /data/local/tmp/bmoe/run_server.sh | Out-Null
adb shell "chmod 755 /data/local/tmp/bmoe/run_server.sh && (nohup /data/local/tmp/bmoe/run_server.sh >/data/local/tmp/bmoe/server.log 2>&1 </dev/null &)"
adb forward "tcp:$Port" "tcp:$Port" | Out-Null

# Wait until Qwen4-35B-A3B is loaded and state == ready
$ready = $false
$headers = if ($AllowLan) { @{ Authorization = "Bearer $ApiKey" } } else { @{} }
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    try {
        $info = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/info" -Headers $headers -TimeoutSec 3
        if ($i % 3 -eq 0 -or $info.state -eq "ready" -or $info.state -eq "error") {
            Write-Host "  [${i}s] state=$($info.state)"
        }
        if ($info.state -eq "ready") {
            $ready = $true
            break
        }
        if ($info.state -eq "error") {
            throw "Server entered error state: $($info.error)"
        }
    } catch {
        if ($_.Exception.Message -like "Server entered error*") { throw }
    }
}

if (-not $ready) {
    Write-Host "=== SERVER LOG TAIL ==="
    adb shell "tail -n 40 /data/local/tmp/bmoe/server.log"
    throw "Timed out waiting for bmoe-server to become ready"
}

if ($OpenOnPhone) {
    $rawPkg = adb shell "pm list packages com.qwen4.s8demo 2>/dev/null"
    $hasApp = if ($rawPkg) { ("$rawPkg").Trim() } else { "" }
    if ($Port -eq 8787 -and $hasApp -match "com.qwen4.s8demo") {
        adb shell "am start -n com.qwen4.s8demo/.MainActivity" | Out-Null
    } else {
        adb shell "am start -a android.intent.action.VIEW -d http://127.0.0.1:$Port" | Out-Null
    }
}

Write-Host ""
Write-Host "=== QWEN4-35B-A3B LIVE DEMO READY ON GALAXY S8 ==="
Write-Host "  On Galaxy S8 (loopback) : http://127.0.0.1:$Port"
Write-Host "  Via PC USB forward      : http://127.0.0.1:$Port"
if ($AllowLan) {
    $rawWifi = adb shell "ip -4 addr show wlan0 2>/dev/null | grep -oE 'inet [0-9.]+' | cut -d' ' -f2"
    $wifiIp = if ($rawWifi) { ("$rawWifi").Trim() } else { "" }
    if ($wifiIp) {
        Write-Host "  Over Wi-Fi (API key req): http://${wifiIp}:$Port"
    }
}
Write-Host "  Stop server             : .\scripts\start-demo-s8.ps1 -Stop"
