<img src="assets/icon.svg" width="64" height="64" alt="">

# Qwen4-35B-A3B on a 2017 Samsung Galaxy S8 (4 GB RAM, Stock Non-Root Android 9)

Running Alibaba's **35-billion-parameter** Mixture-of-Experts model (**`Qwen4-35B-A3B`** + **20B-parameter n-gram engram table**) **100% locally on a stock, non-root 2017 Samsung Galaxy S8 (`SM-G950F`, Exynos 8895, Mali-G71 MP20, 4 GB RAM, Android 9 / API 28)** — now hitting up to **`3.87 tok/s` decode / `4.3 tok/s` prefill** (`3.68×` over `v1.0` baseline, `28×` lower UFS flash reads, `1,288×` threadpool fix on `tiny-moe`, and `99.6%` of Exynos M2 DRAM ceiling) with a self-contained **Mali-G71 OpenCL `arm_dot_acc` accelerator** and a native **Android Demo APK (`Qwen4 S8 v3.0`)**.

## Releases & Measured Speed Progression (`SM-G950F`, Stock Android 9)

| Version / Mode | Decode | Prefill | Flash Read | Swap | `--ppl-step` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v3.0` Turbo CLI (`k=4, c=800, sub=0.15, 8T, Mali-G71`)** | **`3.874 tok/s`** (**`3.68×`**) | **`4.3 tok/s`** | **`5.88 MiB/tok`** (**`28×`** ↓) | **`0 MiB`** | `3.42` | Fastest coherent mode (`$0.05` logic pass, `80.5%` cache hit) |
| **`v3.0` Quality CLI (`k=6, c=800, sub=0.15, 8T, Mali-G71`)** | **`3.441 tok/s`** (**`3.27×`**) | `3.4 tok/s` | `8.71 MiB/tok` | **`0 MiB`** | **`2.62`** | Recommended quality/speed sweet spot (`76.1%` next-tok hit) |
| **`v3.0` Safe-RAM CLI (`k=6 / k=4, c=600, sub=0.15, 8T`)** | **`3.172 / 3.553 tok/s`** | `3.4 / 4.2 tok/s` | `14.6 / 9.1 MiB/tok` | **`0 MiB`** | `2.62 / 3.42` | Default in `run-qwen4-s8.ps1`; zero `cache brake` on 4 GB RAM |
| **`v3.0` Live Android APK (`t=4 big M2, c=350, k=6, Mali-G71`)** | **`~3.0+ tok/s` cool** (`1.4` @ `40.7°C`) | `3.0 tok/s` | `16 MiB/tok` (`88%` hit) | **`0 MiB`** | `2.62` | Disjoint `cpu4..7` compute + `cpu0..3` UI/I/O; zero `lmkd` kills |
| `v2.0` `S8-Turbo` + LTO (`k=6, c=0, 4T, anon`) | `1.339 tok/s` | `3.7 tok/s` | `168.2 MiB/tok` | `0 MiB` | — | Tagged `v2.0-s8-turbo-apk`; `-222 MiB` dense RAM |
| `v1.0` `UD-IQ1_S` (`k=8, c=0, 4T, mmap`) | `1.052 tok/s` | `2.1 tok/s` | `224.0 MiB/tok` | `0 MiB` | `2.24` | Tagged `v1.0-s8-baseline` |

### What Unlocked v3.0
Two reproducible engine patches ([patches/01-bmoe-s8-v3.patch](patches/01-bmoe-s8-v3.patch), [patches/02-llama-s8-v3.patch](patches/02-llama-s8-v3.patch)) stack six hardware-level breakthroughs:
1. **Exynos 8895 Persistent Threadpool & Two-Tier big.LITTLE Barrier (`1,288×` on `tiny-moe`):** Big-core-first `cpuinfo_max_freq` affinity, `sched_yield()` spin backoff, little-core `io_worker` pinning, and a two-tier barrier (`GGML_CPU_BL_MIN_KB=3072`) so A53 cores only join heavy ops.
2. **ARMv8.0-A `4×8` NEON Dense Repacking (`10.46 GiB/s` = `99.6%` of Exynos M2 DRAM Cap):** Repacks `475` dense `Q4_0`/`Q8_0` tensors (`1,268 MiB`) at load time with `nth * 8` dynamic work-stealing.
3. **Custom ARMv8.0-A `!DOTPROD` MoE Kernels + 2-Row Batching:** Fast `vmull_s8`/`vmlal_high_s8`/`vpaddlq_s16` NEON vector accumulators for `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `Q2_K`, `Q3_K` plus 2-row batched `IQ1_S`/`IQ2_XXS` `MUL_MAT_ID` kernels.
4. **Fused Single-Pass NEON `GATED_DELTA_NET`:** Cuts 30 recurrent DeltaNet layers from `480 MiB` (5 passes + `memcpy`) down to `120 MiB` (1 pass) with 1-head work-stealing.
5. **Self-Contained Mali-G71 MP20 OpenCL `arm_dot_acc` Accelerator (`17.41 GiB/s`, `1.70×` Faster Than 4× Big CPU):** Loaded via runtime `dlopen("/vendor/lib64/libOpenCL.so")` with zero external GPU build dependencies; offloads `272.8 MiB` `output.weight` bit-exactly (`-10 ms/tok` & `-93 ms` CPU-s/tok).
6. **28× Flash I/O Reduction (`168 → 5.88 MiB/tok`):** Row-streaming `token_embd.weight` unlocks a `350–800 MiB` hot-expert cache paired with `--expert-substitute 0.15` (`74–88%` hit rate, `0 MiB` swap).

Full hardware recon, speed-of-light LPDDR4X physics (`110.7 ms/tok` dense-only floor), `--ppl-step` accuracy benchmarks, rejected dead ends (`Q2_K` dense, CPU `--mtp`, `clImportMemoryARM`), and real-hardware Android `lmkd`/thermal findings are in [docs/RECON.md](docs/RECON.md).

## Native Android Demo App (`Qwen4 S8 v3.0`)

A lightweight (`16.5 KB` signed) native Android APK (`com.qwen4.s8demo`, `v3.0-s8`) built cleanly with OpenJDK 17 + Android SDK Build-Tools 34 (zero Gradle overhead) pairing with `bmoe-server` on the phone:
- **Zero browser chrome:** Full-bleed dark `#0c0d0f` Obsidian Glass shell, keep-screen-on during demos, home-screen launcher icon, and offline self-hosted **Instrument Sans** + **DM Sans** fonts.
- **Live 1 Hz Native Android Hardware Telemetry (`AndroidTelemetry` bridge + `/api/events` SSE):**
  - Live **token speed (`tok/s`)** + Retina sparkline trace
  - Live **CPU utilization (%)** + **Exynos M2 Big (`MHz`) & Cortex-A53 Little (`MHz`) live clocks**
  - Live **temperature (`°C`)**, **battery %**, **4 GB phone RAM**, and **zRAM swap**
  - Live **UFS 2.1 flash stream (`MiB/tok`, cumulative `GiB`)** + **Compute vs Flash Overlap bar**
  - Collapsible **Reasoning Trace** (`Think: Off / On`), token budget switcher (`64 / 128 / 256 / 512 tok`), 1-tap demo prompts, and instant Stop button.

## Quick Usage

```powershell
# Start v3 live demo server (t=4 dedicated M2 cores, 350 MiB cache, k=6, Mali-G71) and open the native Qwen4 S8 app
.\scripts\start-demo-s8.ps1

# Optional: Turbo mode (k=4, fastest) or Exact lossless routing (sub=0, 4 I/O lanes)
.\scripts\start-demo-s8.ps1 -Turbo
.\scripts\start-demo-s8.ps1 -Exact -NExpertUsed 8

# Headless CLI benchmark (t=8 big.LITTLE, 600 MiB cache, Mali-G71) — add -Turbo for k=4
.\scripts\run-qwen4-s8.ps1 -SkipPush -Prompt "Explain MoE models in two sentences."
.\scripts\run-qwen4-s8.ps1 -SkipPush -Turbo -CacheMb 800 -Prompt "Explain MoE models in two sentences."

# Stop the background demo server when done
.\scripts\start-demo-s8.ps1 -Stop
```

Once started, `bmoe-server` runs detached on the S8 — you can **unplug the USB cable** and even turn on **Airplane Mode** while demonstrating real-time 35B generation in the **`Qwen4 S8`** app! *(Tip: start live demos with battery temperature `<= 34°C` for peak `~3+ tok/s` before Exynos 8895 thermal throttling kicks in above `37–40°C`.)*

## Rebuilding Everything From Scratch

```powershell
# 1. Auto-apply v3 patches & cross-compile LTO bmoe-cli + bmoe-server for S8 (API 28, armv8-a, zero GPU build deps)
.\scripts\build-s8-engine.ps1

# 2. Build custom ARMv8.0-A S8-Turbo GGUF (re-quantizes 489 dense matrices, keeps 7.85 GB experts bit-exact)
python .\scripts\make-s8-turbo-gguf.py

# 3. Build & install native Android APK (Qwen4-S8-Demo.apk v3.0-s8)
.\scripts\build-apk.ps1 -Install

# 4. Deploy stripped v3 engine binaries + offline Obsidian Glass UI bundle
.\scripts\deploy-s8.ps1

# 5. Launch live v3 demo server + native app
.\scripts\start-demo-s8.ps1
```
