# Reclaim idle background app RAM on stock non-root Galaxy S8 (SM-G950F)
$ErrorActionPreference = "Stop"

$script = @'
echo "=== BEFORE TRIM ==="
grep -E "MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree" /proc/meminfo
am kill-all
for pkg in \
  com.google.android.gm \
  com.google.android.youtube \
  com.facebook.orca \
  com.facebook.katana \
  com.facebook.appmanager \
  com.google.android.googlequicksearchbox \
  com.google.android.apps.tachyon \
  com.samsung.android.bixby.agent \
  com.samsung.android.calendar \
  com.samsung.android.game.gametools \
  com.samsung.android.messaging \
  br.com.timbrasil.meutim \
  com.android.settings \
  com.android.chrome \
  com.sec.android.app.sbrowser \
  com.samsung.android.mobileservice \
  com.samsung.android.contacts; do
  am force-stop "$pkg" 2>/dev/null || true
done
sleep 1
echo "=== AFTER TRIM ==="
grep -E "MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree" /proc/meminfo
'@

adb shell $script
