<p align="center">
  <img src="assets/og-card.png" alt="Qwen4-35B-A3B running locally on a 2017 Samsung Galaxy S8" width="100%">
</p>

# Qwen4-35B-A3B on a 2017 Galaxy S8

This repo runs Alibaba's **Qwen4-35B-A3B** (35B Mixture-of-Experts plus its 20B per-layer n-gram engram table — 56.4B total parameters, 21 GB on disk) offline on a stock, non-root **2017 Samsung Galaxy S8** (`SM-G950F`, Exynos 8895, Mali-G71 MP20, 4 GB RAM, Android 9).

No cloud calls, no root, and no swap thrashing. On a cool phone it reaches **3.87 tok/s** in Turbo mode (`3.44 tok/s` in Quality mode) with **0 MiB swap**, and ships with a lightweight native Android app that works in Airplane Mode.

- **Full write-up:** [Read the engineering blog post](blog/post.md) (or open [blog/index.html](blog/index.html) locally)
- **Hardware recon & full sweep logs:** [docs/RECON.md](docs/RECON.md)
- **Quantized weights:** [`saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF`](https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF) (paired with shard 2 from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))

---

## Real-Time Recordings (1.0x Speed, Uncut)

Both clips were recorded directly on the Galaxy S8 at 1.0x real time with zero speedups or edits.

| Native Android App (Airplane Mode) | CLI Benchmark (`adb shell`) |
| :---: | :---: |
| <a href="assets/demo-s8-app.mp4"><img src="assets/demo-s8-app-xray.png" width="260" alt="Galaxy S8 live telemetry drawer"></a> <a href="assets/demo-s8-app.mp4"><img src="assets/demo-s8-app-final.png" width="260" alt="Galaxy S8 solving the $1.10 bat and ball puzzle offline"></a> | <a href="assets/demo-s8-cli.mp4">Watch 39s CLI capture (`assets/demo-s8-cli.mp4`)</a> |
| **[Watch the 58s uncut app recording (`assets/demo-s8-app.mp4`)](assets/demo-s8-app.mp4)** — Airplane Mode, `2.11 tok/s` average (`2.20 tok/s` live), hardware telemetry drawer, and the `$1.10` bat-and-ball algebra check (`$0.05`). | **[Watch the 39s real-time CLI clip (`assets/demo-s8-cli.mp4`)](assets/demo-s8-cli.mp4)** — `83.9%` expert cache hit, `6.76 MiB/tok` flash read, `0 MiB` swap, `1.14 GiB` RAM still free. |

---

## How 56.4B Parameters Fit in 4 GB of RAM

A 2017 Galaxy S8 has **3.59 GiB** of usable RAM, and Android 9 takes roughly a third of that before you even open a shell. You cannot load 21 GB of weights into RAM, so we split the model by how often each part is touched:

<p align="center">
  <img src="assets/architecture.png" alt="Memory and compute split for Qwen4-35B-A3B on Galaxy S8" width="100%">
</p>

1. **Keep the dense skeleton small (`1.27 GiB`):** `scripts/make-s8-turbo-gguf.py` re-quantizes 489 resident dense matrices from mixed `F32`/`BF16`/`Q8_0`/`Q5_K` down to `Q4_0` and `Q8_0`. That saves `222 MiB` of RAM and drops slow software `BF16` emulation while leaving all `7.85 GiB` of routed experts untouched.
2. **Stream the 20B engram and token embeddings (`~15 MiB` resident):** The `10.99 GiB` per-layer engram stays `mmap`'d with `MADV_RANDOM` (roughly 10–18 page faults per token), and `--row-stream` fetches individual rows of `token_embd.weight` (`273 MiB`) directly from UFS 2.1 flash.
3. **Cache hot experts instead of reading everything (`5.88 MiB/tok`):** With `token_embd` off the resident set, `350–800 MiB` of RAM opens up for a decayed-frequency expert cache. Pairing that cache with `--expert-substitute 0.15` raises hit rates to `74–88%` and cuts UFS flash reads `28×` (from `168 MiB/tok` down to `5.88 MiB/tok`).
4. **Use both the Exynos M2 cores and the Mali-G71 GPU:** The Exynos 8895 is an ARMv8.0-A chip with no `dotprod`, `fp16`, or `i8mm` instructions. Our patches add a persistent big.LITTLE threadpool, `4×8` NEON dense repacking (`10.46 GiB/s` — `99.6%` of the Exynos M2 memory ceiling), custom 2-row `!DOTPROD` MoE kernels, a single-pass fused `GATED_DELTA_NET` kernel, and a self-contained Mali-G71 OpenCL backend loaded via `dlopen("/vendor/lib64/libOpenCL.so")` that runs the `273 MiB` `output.weight` projection at `17.41 GiB/s` (`1.70×` faster than 4 big CPU cores, bit-exact).

---

## Measured Benchmarks (`SM-G950F`, Stock Android 9)

All numbers below were measured directly on retail Galaxy S8 hardware (`G950FXXUCDZEE`, UFS 2.1 internal storage, zero root).

| Version / Mode | Decode | Prefill | Flash Read | Swap | `--ppl-step` | Bat & Ball (`$0.05`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v3.0` Turbo CLI (`k=4, c=800, sub=0.15, 8T, Mali-G71`)** | **`3.874 tok/s`** | **`4.3 tok/s`** | **`5.88 MiB/tok`** | `0 MiB` | `3.42` | Pass |
| **`v3.0` Quality CLI (`k=6, c=800, sub=0.15, 8T, Mali-G71`)** | **`3.441 tok/s`** | `3.4 tok/s` | `8.71 MiB/tok` | `0 MiB` | **`2.62`** | Pass |
| `v3.0` Safe-RAM CLI (`k=6 / k=4, c=600, sub=0.15, 8T`) | `3.172 / 3.553 tok/s` | `3.4 / 4.2 tok/s` | `14.6 / 9.1 MiB/tok` | `0 MiB` | `2.62 / 3.42` | Pass |
| `v3.0` Live Android App (`t=4 big M2, c=350, k=6, Mali-G71`) | `~3.0 tok/s` cool (`1.5–1.8` warm) | `3.0 tok/s` | `6.8–16 MiB/tok` | `0 MiB` | `2.62` | Pass |
| `v3.0` Lossless Exact (`k=8, c=800, sub=0, 8T, Mali-G71`) | `1.476 tok/s` | `2.9 tok/s` | `77.74 MiB/tok` | `0 MiB` | **`2.24`** | Pass |
| `v2.0` `S8-Turbo` + LTO (`k=6, c=0, 4T, anon`) | `1.339 tok/s` | `3.7 tok/s` | `168.2 MiB/tok` | `0 MiB` | — | Pass |
| `v1.0` `UD-IQ1_S` Baseline (`k=8, c=0, 4T, mmap`) | `1.052 tok/s` | `2.1 tok/s` | `224.0 MiB/tok` | `0 MiB` | `2.24` | Pass |

**What we tried and threw away:**
- **`Q2_K` dense weights:** Freed `330 MiB` of RAM, but pushed `--ppl-step` from `2.62` to `4.75` and broke the `$0.05` logic check.
- **Full-graph Mali-G71 OpenCL + DFlash (`v4.x` experiment):** We built a full OpenCL backend for Mali-G71 (`arm_dot_acc` tiled GEMMs and batched IQ MoE kernels) and ran a `DFlash Q4_0` drafter (`61–73%` acceptance with `--chatml`). On 4 GB of RAM, though, unswappable Mali ION buffers squeezed headroom, and losing CPU `--expert-substitute` dropped cache hit rates from `80%` to `12%` (`142 MiB/tok` flash reads). Hybrid CPU + Mali output-head won cleanly on both speed and stability.
- **CPU-only `--mtp` speculative decoding:** The 2B MTP head blew past 4 GB RAM, and widening routed experts `3.5×` per verify step made CPU decode slower (`1.69–1.83 tok/s`).
- **`clImportMemoryARM` zero-copy host import:** Measured only `1.14 GiB/s` on Exynos 8895 (`15×` slower than `CL_MEM_ALLOC_HOST_PTR`).

Note on thermals: Samsung throttles the Exynos M2 cores from `2.31 GHz` down to `1.17–1.47 GHz` once battery temperature passes `~37°C`. Start benchmarks or live demos with a cool phone (`<= 34°C`) for full speed.

---

## Native Android App (`Qwen4 S8`)

The repo includes a `16.5 KB` signed native Android APK ([android-app/](android-app/)) compiled directly with OpenJDK 17 and Android Build-Tools 34 (no Gradle). It talks to `bmoe-server` over loopback (`127.0.0.1:8787`) and bundles its own offline fonts so it works with Airplane Mode on.

What the app shows live at 1 Hz:
- Decode speed (`tok/s`) and rolling sparkline
- Exynos M2 big core and Cortex-A53 little core clocks (`MHz`), CPU load, and battery temperature
- 4 GB physical RAM usage, free RAM, and zRAM swap
- UFS 2.1 flash reads (`MiB/tok`, cumulative `GiB`) and a compute-vs-flash overlap bar
- Optional reasoning trace toggle, token budget picker (`64 / 128 / 256 / 512`), and one-tap test prompts

To keep Android's WebView responsive and prevent `lmkd` from killing the app on 4 GB RAM, `start-demo-s8.ps1` pins `bmoe-server` to the 4 big M2 cores (`-t 4`) with 2 I/O threads on the little A53 cores and a `350 MiB` expert cache.

---

## Quick Start

Connect your Galaxy S8 with USB debugging enabled and run from PowerShell:

```powershell
# Launch the live server + native Qwen4 S8 app (safe 350 MiB cache, 4 big cores, Mali-G71)
.\scripts\start-demo-s8.ps1

# Turbo mode (k=4, fastest) or Exact lossless routing (k=8, sub=0)
.\scripts\start-demo-s8.ps1 -Turbo
.\scripts\start-demo-s8.ps1 -Exact -NExpertUsed 8

# Stop the background server
.\scripts\start-demo-s8.ps1 -Stop
```

Once `bmoe-server` prints `ready`, you can unplug the USB cable and switch on Airplane Mode.

For headless CLI benchmarks:

```powershell
# Quality mode (k=6, 600 MiB cache, Mali-G71)
.\scripts\run-qwen4-s8.ps1 -SkipPush -Prompt "Explain MoE models in two sentences."

# Peak Turbo mode (k=4, 800 MiB cache, Mali-G71)
.\scripts\run-qwen4-s8.ps1 -SkipPush -Turbo -CacheMb 800 -Prompt "Explain MoE models in two sentences."
```

---

## Building Everything From Scratch

Everything is reproducible from upstream `BigMoeOnEdge` plus the two patches in [patches/](patches/):

```powershell
# 1. Apply S8 patches and cross-compile bmoe-cli + bmoe-server (NDK r27c, API 28, armv8-a)
.\scripts\build-s8-engine.ps1

# 2. Convert shard 1 of unsloth/Qwen4-35B-A3B-GGUF (UD-IQ1_S) to S8-Turbo
#    (or download pre-converted shard 1 from saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF)
python .\scripts\make-s8-turbo-gguf.py

# 3. Build and install the native Android APK
.\scripts\build-apk.ps1 -Install

# 4. Deploy stripped binaries and offline UI files to /data/local/tmp/bmoe
.\scripts\deploy-s8.ps1

# 5. Start the live server and open the app
.\scripts\start-demo-s8.ps1
```

## Upstream & License

Patches target [Helldez/BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) (`v0.56.0`) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). Base weights come from [Unsloth's `UD-IQ1_S` quant](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (Apache-2.0).
