<img src="assets/icon.svg" width="64" height="64" alt="">

# Qwen4-35B-A3B on a 2017 Samsung Galaxy S8 (4 GB RAM, Stock Non-Root Android 9)

Running Alibaba's **35-billion-parameter** Mixture-of-Experts model (**`Qwen4-35B-A3B`** + **20B-parameter n-gram engram table**) **100% locally on a stock, non-root 2017 Samsung Galaxy S8 (`SM-G950F`, Exynos 8895, 4 GB RAM, Android 9 / API 28)** — with a custom ARMv8.0-A **`S8-Turbo`** model modification hitting **`1.34 tok/s` decode / `3.7 tok/s` prefill** and a native **Android Demo APK (`Qwen4 S8`)** streaming real-time hardware telemetry.

## Releases & Measured Speed Progression (`SM-G950F`, Stock Android 9)

| Version / Model | Decode | Prefill | Dense RAM | Swap | I/O Stall | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v2.0` `S8-Turbo` + LTO (`6 exp`, `anon`)** | **`1.339 tok/s`** | **`3.7 tok/s`** | **`1,274 MiB`** (`-222 MiB`) | **`0 MiB`** | **`47 ms`** | 489 dense matrices re-quantized to NEON `Q4_0`/`Q8_0`; default for native APK |
| `v2.0` `S8-Turbo` (`8 exp` lossless, `anon`) | `1.231 tok/s` | `3.2 tok/s` | `1,274 MiB` | `0–232 MiB` | `75–80 ms` | Full 8-expert lossless with `-222 MiB` RAM savings |
| `v1.0` `UD-IQ1_S` (`8 exp`, `anon`, `--ctx-checkpoints 0`) | `1.231 tok/s` | `3.5 tok/s` | `1,496 MiB` | `0 MiB` | `86 ms` | Tagged `v1.0-s8-baseline` |
| `v1.0` `UD-IQ1_S` (`8 exp`, `mmap`, cold) | `1.052 tok/s` | `2.1 tok/s` | `1,496 MiB` | `0 MiB` | `77 ms` | First bring-up run |

Full hardware recon, UFS 2.1 `O_DIRECT` benchmarks (`813 MiB/s` idle), `--compute-trace` bottleneck analysis, and speculative decoding (`--ngram`, `--mtp`, DFlash) ablations are in [docs/RECON.md](docs/RECON.md).

## Native Android Demo App (`Qwen4 S8`)

A lightweight (`16.5 KB` signed) native Android APK (`com.qwen4.s8demo`) built cleanly with OpenJDK 17 + Android SDK Build-Tools 34 (zero Gradle overhead) that pairs with `bmoe-server` on the phone:
- **Zero browser chrome:** Full-bleed dark `#0c0d0f` Obsidian Glass shell, keep-screen-on during demos, home-screen launcher icon, and offline self-hosted **Instrument Sans** + **DM Sans** fonts.
- **Live 1 Hz Native Android Hardware Telemetry (`AndroidTelemetry` bridge + `/api/events` SSE):**
  - Live **token speed (`tok/s`)** + Retina sparkline trace
  - Live **CPU utilization (%)** + **Exynos M2 Big (`MHz`) & Cortex-A53 Little (`MHz`) live clocks**
  - Live **temperature (`°C`)**, **battery %**, **4 GB phone RAM**, and **zRAM swap**
  - Live **UFS 2.1 flash stream (`168 MiB/tok`, cumulative `GiB`)** + **Compute vs Flash Overlap bar (`97% compute · 3% I/O wait`)**
  - Collapsible **Reasoning Trace** (`Think: Off / On`), token budget switcher (`64 / 128 / 256 / 512 tok`), 1-tap demo prompts, and instant Stop button.

## Quick Usage

```powershell
# Start S8-Turbo (6-expert, 1.34 tok/s) on your Galaxy S8 and open the native Qwen4 S8 app
.\scripts\start-demo-s8.ps1

# Optional: run full 8-expert lossless mode instead
.\scripts\start-demo-s8.ps1 -Quant S8-Turbo -NExpertUsed 8

# Stop the background engine when done
.\scripts\start-demo-s8.ps1 -Stop
```

Once started, `bmoe-server` runs detached on the S8 — you can **unplug the USB cable** and even turn on **Airplane Mode** while demonstrating real-time 35B generation in the **`Qwen4 S8`** app!

## Rebuilding Everything From Scratch

```powershell
# 1. Cross-compile LTO-tuned bmoe-cli + bmoe-server for S8 (API 28, armv8-a, -mtune=cortex-a72)
.\scripts\build-s8-engine.ps1

# 2. Build custom ARMv8.0-A S8-Turbo GGUF (re-quantizes 489 dense matrices, keeps 7.85 GB experts bit-exact)
python .\scripts\make-s8-turbo-gguf.py

# 3. Build & install native Android APK (Qwen4-S8-Demo.apk)
.\scripts\build-apk.ps1 -Install

# 4. Deploy stripped engine binaries + offline Obsidian Glass UI bundle
.\scripts\deploy-s8.ps1

# 5. Launch live demo server + native app
.\scripts\start-demo-s8.ps1
```
