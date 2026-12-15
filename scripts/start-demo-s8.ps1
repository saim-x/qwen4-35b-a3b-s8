# Start the live Qwen4-35B-A3B v3 demo chat server directly on Galaxy S8 (SM-G950F)
# Serves the Obsidian Glass mobile demo UI at http://127.0.0.1:8787 (on-device) and http://<S8-IP>:8787 (Wi-Fi)
param(
    [string]$Quant = "S8-Turbo",
    [int]$Port = 8787,
    [int]$Ctx = 512,
    [int]$Threads = 8,
    [int]$IoThreads = 2,
    [int]$CacheMb = 350,
    [double]$ExpertSubstitute = 0.15,
    [int]$NExpertUsed = 6,
    [ValidateSet("mmap", "warm", "anon")]
    [string]$DenseWeights = "anon",
    [switch]$Turbo,
    [switch]$Exact,
    [switch]$DisableMali,
    [switch]$OpenOnPhone = $true,
    [switch]$Stop
)
$ErrorActionPreference = "Stop"

if ($Turbo) { $NExpertUsed = 4 }
if ($Exact) {
    $ExpertSubstitute = 0
    if ($IoThreads -eq 2) { $IoThreads = 4 }
}

adb wait-for-device

if ($Stop) {
    adb shell "pkill -9 bmoe-server 2>/dev/null || true"
    Write-Host "Stopped bmoe-server on Galaxy S8."
    exit 0
}

adb shell "pkill -9 bmoe-server 2>/dev/null || true; sleep 1"

Write-Host "=== Trimming background RAM on Galaxy S8 ==="
& (Join-Path $PSScriptRoot "s8-trim-ram.ps1")

$modelPath = "/data/local/tmp/models/$Quant/Qwen4-35B-A3B-$Quant-00001-of-00002.gguf"
$maliEnv = if ($DisableMali) { "BMOE_MALI=0" } else { "BMOE_MALI=1" }

$optLines = ""
if ($CacheMb -gt 0) { $optLines += " \`n  --force-cache" }
if ($ExpertSubstitute -gt 0) { $optLines += " \`n  --expert-substitute $ExpertSubstitute" }
if ($NExpertUsed -gt 0) { $optLines += " \`n  --n-expert-used $NExpertUsed" }

# Stop any existing server, push a pure-LF launcher script, and start detached so it survives USB unplug
$runSh = @"
#!/system/bin/sh
export LD_LIBRARY_PATH=/data/local/tmp/bmoe:/vendor/lib64
export HOME=/data/local/tmp/bmoe
export $maliEnv
exec /data/local/tmp/bmoe/bmoe-server \
  --host 0.0.0.0 \
  --port $Port \
  --no-api-key \
  --chat-only \
  --no-auto \
  --ui-dir /data/local/tmp/bmoe/ui \
  --data-dir /data/local/tmp/bmoe/data \
  --models-dir /data/local/tmp/models \
  -m "$modelPath" \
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

Write-Host "=== Starting bmoe-server on Galaxy S8 (port $Port) ==="
adb shell "pkill -f bmoe-server 2>/dev/null || true; mkdir -p /data/local/tmp/bmoe/data /data/local/tmp/bmoe/routing; rm -f /data/local/tmp/bmoe/server.log"
adb push $tmpSh /data/local/tmp/bmoe/run_server.sh | Out-Null
adb shell "chmod 755 /data/local/tmp/bmoe/run_server.sh && (nohup /data/local/tmp/bmoe/run_server.sh >/data/local/tmp/bmoe/server.log 2>&1 </dev/null &)"
adb forward "tcp:$Port" "tcp:$Port" | Out-Null

# Wait until Qwen4-35B-A3B is loaded and state == ready
$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    try {
        $info = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/info" -TimeoutSec 3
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

$rawWifi = adb shell "ip -4 addr show wlan0 2>/dev/null | grep -oE 'inet [0-9.]+' | cut -d' ' -f2"
$wifiIp = if ($rawWifi) { ("$rawWifi").Trim() } else { "" }

if ($OpenOnPhone) {
    $hasApp = (adb shell "pm list packages com.qwen4.s8demo 2>/dev/null").Trim()
    if ($hasApp -match "com.qwen4.s8demo") {
        adb shell "am start -n com.qwen4.s8demo/.MainActivity" | Out-Null
    } else {
        adb shell "am start -a android.intent.action.VIEW -d http://127.0.0.1:$Port" | Out-Null
    }
}

Write-Host ""
Write-Host "=== QWEN4-35B-A3B LIVE DEMO READY ON GALAXY S8 ==="
Write-Host "  On Galaxy S8 browser : http://127.0.0.1:$Port"
if ($wifiIp) {
    Write-Host "  Over Wi-Fi (any dev) : http://${wifiIp}:$Port"
}
Write-Host "  Via PC USB forward   : http://127.0.0.1:$Port"
Write-Host "  Stop server          : .\scripts\start-demo-s8.ps1 -Stop"
