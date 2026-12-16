package com.qwen4.s8demo;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Color;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.StatFs;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import org.json.JSONObject;

public class MainActivity extends Activity {
    private static final String SERVER_URL = "http://127.0.0.1:8787/";
    private WebView webView;
    private TelemetryBridge telemetry;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(Color.parseColor("#0C0D0F"));
        getWindow().setNavigationBarColor(Color.parseColor("#0C0D0F"));

        webView = new WebView(this);
        webView.setBackgroundColor(Color.parseColor("#0C0D0F"));
        setContentView(webView);

        WebSettings ws = webView.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setCacheMode(WebSettings.LOAD_NO_CACHE);
        ws.setMediaPlaybackRequiresUserGesture(false);

        telemetry = new TelemetryBridge(this);
        webView.addJavascriptInterface(telemetry, "AndroidTelemetry");

        webView.setWebChromeClient(new WebChromeClient());
        webView.setWebViewClient(new WebViewClient() {
            private boolean isTrustedLoopback(Uri uri) {
                if (uri == null) return false;
                String scheme = uri.getScheme();
                String host = uri.getHost();
                int port = uri.getPort();
                return "http".equals(scheme) && "127.0.0.1".equals(host) && port == 8787;
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return request == null || !isTrustedLoopback(request.getUrl());
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest req, WebResourceError err) {
                if (req != null && req.isForMainFrame()) {
                    showOfflineScreen();
                }
            }
        });

        webView.loadUrl(SERVER_URL);
    }

    private void showOfflineScreen() {
        String html = "<!doctype html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
            + "<style>body{margin:0;background:#0c0d0f;color:#f4f4f5;font-family:sans-serif;display:flex;"
            + "align-items:center;justify-content:center;min-height:100vh;padding:24px;box-sizing:border-box}"
            + ".card{background:#18181a;border:1px solid rgba(255,255,255,.08);border-radius:16px;padding:22px;max-width:360px;width:100%}"
            + "h2{margin:0 0 8px;font-size:18px}p{margin:0 0 16px;font-size:13.5px;line-height:1.5;color:#8a8b94}"
            + "code{background:#111214;padding:2px 6px;border-radius:6px;color:#d4d4d8;font-size:12px}"
            + "button{width:100%;height:40px;border-radius:999px;border:0;background:#4cb26d;color:#08140c;"
            + "font-weight:600;font-size:14px}</style></head><body><div class='card'>"
            + "<h2>Qwen4-35B engine offline</h2>"
            + "<p>Start the local engine on your Galaxy S8 over ADB with <code>.\\scripts\\start-demo-s8.ps1</code>, then tap Connect.</p>"
            + "<button onclick=\"location.href='" + SERVER_URL + "'\">Connect to engine</button>"
            + "</div></body></html>";
        webView.loadDataWithBaseURL(null, html, "text/html", "utf-8", null);
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    public static class TelemetryBridge {
        private final Context ctx;
        private long[] prevTotal = new long[9];
        private long[] prevIdle = new long[9];
        private boolean hasPrevStat = false;

        TelemetryBridge(Context ctx) {
            this.ctx = ctx.getApplicationContext();
        }

        private static String readFirstLine(String path) {
            try (BufferedReader br = new BufferedReader(new FileReader(path))) {
                String line = br.readLine();
                return line != null ? line.trim() : null;
            } catch (Exception e) {
                return null;
            }
        }

        private static long readLong(String path, long def) {
            String s = readFirstLine(path);
            if (s == null) return def;
            try { return Long.parseLong(s); } catch (Exception e) { return def; }
        }

        private double[] readCpuUtil() {
            // Returns [allPct, littlePct(0-3), bigPct(4-7)] or -1 if /proc/stat restricted
            double[] out = new double[]{-1.0, -1.0, -1.0};
            long[] curTotal = new long[9];
            long[] curIdle = new long[9];
            boolean[] seen = new boolean[9];
            try (BufferedReader br = new BufferedReader(new FileReader("/proc/stat"))) {
                String line;
                while ((line = br.readLine()) != null) {
                    if (!line.startsWith("cpu")) break;
                    String[] p = line.trim().split("\\s+");
                    if (p.length < 5) continue;
                    int idx = -1;
                    if (p[0].equals("cpu")) idx = 0;
                    else {
                        try {
                            int c = Integer.parseInt(p[0].substring(3));
                            if (c >= 0 && c < 8) idx = c + 1;
                        } catch (Exception ignored) {}
                    }
                    if (idx < 0) continue;
                    long total = 0;
                    for (int i = 1; i < p.length; i++) total += Long.parseLong(p[i]);
                    long idle = Long.parseLong(p[4]) + (p.length > 5 ? Long.parseLong(p[5]) : 0);
                    curTotal[idx] = total;
                    curIdle[idx] = idle;
                    seen[idx] = true;
                }
            } catch (Exception e) {
                return out;
            }
            if (seen[0] && hasPrevStat) {
                long dt = curTotal[0] - prevTotal[0];
                long di = curIdle[0] - prevIdle[0];
                if (dt > 0) out[0] = Math.max(0.0, Math.min(100.0, (dt - di) * 100.0 / dt));

                long lt = 0, li = 0, bt = 0, bi = 0;
                for (int c = 1; c <= 4; c++) {
                    if (seen[c]) { lt += (curTotal[c] - prevTotal[c]); li += (curIdle[c] - prevIdle[c]); }
                }
                for (int c = 5; c <= 8; c++) {
                    if (seen[c]) { bt += (curTotal[c] - prevTotal[c]); bi += (curIdle[c] - prevIdle[c]); }
                }
                if (lt > 0) out[1] = Math.max(0.0, Math.min(100.0, (lt - li) * 100.0 / lt));
                if (bt > 0) out[2] = Math.max(0.0, Math.min(100.0, (bt - bi) * 100.0 / bt));
            }
            if (seen[0]) {
                System.arraycopy(curTotal, 0, prevTotal, 0, 9);
                System.arraycopy(curIdle, 0, prevIdle, 0, 9);
                hasPrevStat = true;
            }
            return out;
        }

        private double readThermalCpuC() {
            double best = -1.0;
            File root = new File("/sys/class/thermal");
            File[] zones = root.listFiles();
            if (zones == null) return best;
            for (File z : zones) {
                if (!z.getName().startsWith("thermal_zone")) continue;
                String type = readFirstLine(new File(z, "type").getPath());
                long raw = readLong(new File(z, "temp").getPath(), -1);
                if (raw <= 0) continue;
                double c = raw > 1000 ? raw / 1000.0 : (raw > 150 ? raw / 10.0 : raw);
                if (c < 15.0 || c > 115.0) continue;
                if (type != null && (type.toLowerCase().contains("cpu") || type.toLowerCase().contains("big") || type.toLowerCase().contains("soc"))) {
                    if (c > best) best = c;
                } else if (best < 0 && c > best) {
                    best = c;
                }
            }
            return best;
        }

        @JavascriptInterface
        public String getSnapshot() {
            JSONObject j = new JSONObject();
            try {
                j.put("native_app", true);
                j.put("device_model", Build.MODEL);
                j.put("android_ver", Build.VERSION.RELEASE);
                j.put("abi", Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "arm64-v8a");

                // RAM via ActivityManager
                ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
                if (am != null) {
                    ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
                    am.getMemoryInfo(mi);
                    double totMib = mi.totalMem / (1024.0 * 1024.0);
                    double availMib = mi.availMem / (1024.0 * 1024.0);
                    j.put("ram_total_mib", Math.round(totMib));
                    j.put("ram_avail_mib", Math.round(availMib));
                    j.put("ram_used_mib", Math.round(Math.max(0.0, totMib - availMib)));
                    j.put("low_mem", mi.lowMemory);
                }

                // Swap from /proc/meminfo
                long swapTotKb = -1, swapFreeKb = -1;
                try (BufferedReader br = new BufferedReader(new FileReader("/proc/meminfo"))) {
                    String line;
                    while ((line = br.readLine()) != null) {
                        if (line.startsWith("SwapTotal:")) {
                            swapTotKb = Long.parseLong(line.replaceAll("[^0-9]", ""));
                        } else if (line.startsWith("SwapFree:")) {
                            swapFreeKb = Long.parseLong(line.replaceAll("[^0-9]", ""));
                        }
                        if (swapTotKb >= 0 && swapFreeKb >= 0) break;
                    }
                } catch (Exception ignored) {}
                if (swapTotKb >= 0 && swapFreeKb >= 0) {
                    j.put("swap_total_mib", Math.round(swapTotKb / 1024.0));
                    j.put("swap_used_mib", Math.round(Math.max(0L, swapTotKb - swapFreeKb) / 1024.0));
                }

                // CPU clocks (kHz -> MHz)
                long littleKhz = readLong("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", -1);
                long bigKhz = readLong("/sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq", -1);
                long littleMax = readLong("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", 1690000);
                long bigMax = readLong("/sys/devices/system/cpu/cpu4/cpufreq/cpuinfo_max_freq", 2314000);
                if (littleKhz > 0) j.put("little_mhz", Math.round(littleKhz / 1000.0));
                if (bigKhz > 0) j.put("big_mhz", Math.round(bigKhz / 1000.0));
                j.put("little_max_mhz", Math.round(littleMax / 1000.0));
                j.put("big_max_mhz", Math.round(bigMax / 1000.0));

                // CPU utilization
                double[] util = readCpuUtil();
                if (util[0] >= 0) j.put("cpu_pct", Math.round(util[0] * 10.0) / 10.0);
                if (util[1] >= 0) j.put("little_pct", Math.round(util[1] * 10.0) / 10.0);
                if (util[2] >= 0) j.put("big_pct", Math.round(util[2] * 10.0) / 10.0);

                // Thermal + Battery
                double cpuTemp = readThermalCpuC();
                Intent batt = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
                double battTemp = -1.0;
                if (batt != null) {
                    int rawT = batt.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1);
                    if (rawT > 0) battTemp = rawT / 10.0;
                    int lvl = batt.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
                    int scale = batt.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
                    int status = batt.getIntExtra(BatteryManager.EXTRA_STATUS, -1);
                    if (lvl >= 0 && scale > 0) j.put("battery_pct", Math.round(lvl * 100.0 / scale));
                    j.put("charging", status == BatteryManager.BATTERY_STATUS_CHARGING || status == BatteryManager.BATTERY_STATUS_FULL);
                }
                if (cpuTemp > 0) j.put("cpu_temp_c", Math.round(cpuTemp * 10.0) / 10.0);
                if (battTemp > 0) j.put("battery_temp_c", Math.round(battTemp * 10.0) / 10.0);

                // Storage
                StatFs sf = new StatFs("/data");
                j.put("storage_free_gb", Math.round((sf.getAvailableBytes() / 1e9) * 10.0) / 10.0);
                j.put("storage_total_gb", Math.round((sf.getTotalBytes() / 1e9) * 10.0) / 10.0);
            } catch (Exception ignored) {}
            return j.toString();
        }
    }
}
