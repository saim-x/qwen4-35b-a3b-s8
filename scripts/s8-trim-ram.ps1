# Opt-in helper to reclaim idle background app RAM on a dedicated/spare stock Galaxy S8 (SM-G950F).
# WARNING: `am force-stop` places apps in Android's stopped state until manually reopened,
# which can pause notifications or background sync on a daily-driver phone.
param(
    [switch]$Force
)
$ErrorActionPreference = "Stop"

$packages = @(
    "com.google.android.gm",
    "com.google.android.youtube",
    "com.facebook.orca",
    "com.facebook.katana",
    "com.facebook.appmanager",
    "com.google.android.googlequicksearchbox",
    "com.google.android.apps.tachyon",
    "com.samsung.android.bixby.agent",
    "com.samsung.android.calendar",
    "com.samsung.android.game.gametools",
    "com.samsung.android.messaging",
    "br.com.timbrasil.meutim",
    "com.android.settings",
    "com.android.chrome",
    "com.sec.android.app.sbrowser",
    "com.samsung.android.mobileservice",
    "com.samsung.android.contacts"
)

if (-not $Force) {
    Write-Host "This opt-in script runs 'am kill-all' and force-stops $($packages.Count) background apps:" -ForegroundColor Yellow
    $packages | ForEach-Object { Write-Host "  - $_" }
    Write-Host ""
    Write-Host "Re-run with -Force (or pass -TrimRam to a launcher on a spare device) to proceed." -ForegroundColor Yellow
    exit 0
}

$pkgList = ($packages -join " ")
$script = @"
echo "=== BEFORE TRIM ==="
grep -E "MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree" /proc/meminfo
am kill-all
for pkg in $pkgList; do
  am force-stop "`$pkg" 2>/dev/null || true
done
sleep 1
echo "=== AFTER TRIM ==="
grep -E "MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree" /proc/meminfo
"@ -replace "`r`n", "`n"

adb shell $script
