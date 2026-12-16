<p align="center">
  <img src="assets/og-card.png" alt="Qwen4-35B-A3B running locally on a 2017 Samsung Galaxy S8" width="100%">
</p>

# Qwen4-35B-A3B on a 2017 Galaxy S8

This repository runs Alibaba's **Qwen4-35B-A3B** (35B Mixture-of-Experts plus its 20B per-layer n-gram engram table — **56,376,690,560 stored parameters**, **21.04 GB / 19.59 GiB** on disk) offline on a stock, non-root **2017 Samsung Galaxy S8** (`SM-G950F`, Exynos 8895, Mali-G71 MP20, 3.59 GiB usable RAM, official Android 9).

No cloud calls and no root. Recorded live demos complete at **2.11 tok/s** in the native Android app and **2.325 tok/s** in the CLI, while cool headless CLI runs peak at **3.874 tok/s** in 4-expert Turbo mode (**3.441 tok/s** in 6-expert Quality mode, **1.476 tok/s** with full 8-expert routing) with **0.000 MiB process `VmSwap`**.

- **Hosted engineering write-up:** [saim-x.github.io/qwen4-35b-a3b-s8/blog/](https://saim-x.github.io/qwen4-35b-a3b-s8/blog/) (Markdown copy in [blog/post.md](blog/post.md))
- **Hardware recon & full benchmark logs:** [docs/RECON.md](docs/RECON.md) and [benchmarks/s8-v3-raw-logs.txt](benchmarks/s8-v3-raw-logs.txt)
- **Quantized weights:** [`saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF`](https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF) (paired with shard 2 from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) @ `3260a77`)

---

## Screen Recordings (4× Quick View + 1.0× Originals)

The hero clips below play at **4× speed** (labeled in the top bar) so you can watch the full run in 12–16 seconds. Unedited **1.0× real-time** versions are linked right underneath.

| Native Android App (Airplane Mode) | Headless CLI (`adb shell`) |
| :---: | :---: |
| <a href="assets/demo-s8-app-4x.mp4"><img src="assets/demo-s8-app-xray.png" width="260" alt="Galaxy S8 live telemetry drawer"></a> <a href="assets/demo-s8-app-4x.mp4"><img src="assets/demo-s8-app-final.png" width="260" alt="Galaxy S8 solving the $1.10 bat and ball puzzle offline"></a> | <a href="assets/demo-s8-cli-4x.mp4">Watch 12s CLI demo at 4× (`assets/demo-s8-cli-4x.mp4`)</a> |
| **[Watch 16s at 4× speed (`demo-s8-app-4x.mp4`)](assets/demo-s8-app-4x.mp4)** · [58s uncut 1.0× original](assets/demo-s8-app.mp4) — Airplane Mode, 72 tokens at `2.11 tok/s` (`2.20 tok/s` live, `3.8 tok/s` prefill), live telemetry drawer, and `$0.05` bat-and-ball algebra. | **[Watch 12s at 4× speed (`demo-s8-cli-4x.mp4`)](assets/demo-s8-cli-4x.mp4)** · [39s 1.0× real-time excerpt](assets/demo-s8-cli.mp4) — post-model-load startup through decode summary: `2.325 tok/s`, `83.9%` overall cache hit, `6.76 MiB/tok` expert read, `0.000 MiB` process `VmSwap`, `1.14 GiB` RAM free. |

---

## How 56.4B Stored Parameters Fit in 3.59 GiB of RAM

A retail Galaxy S8 exposes **3.59 GiB** of physical RAM, and Android 9 uses roughly a third of that at idle. Only a small fraction of the 56.4B stored parameters is needed per token, so we split the **21.04 GB (19.59 GiB)** model by access frequency:

<p align="center">
  <img src="assets/architecture.png" alt="Memory and compute split for Qwen4-35B-A3B on Galaxy S8" width="100%">
</p>

1. **Keep the dense skeleton compact (`1.27 GiB`):** [scripts/make-s8-turbo-gguf.py](scripts/make-s8-turbo-gguf.py) re-quantizes 489 dense 2D matrices (`F32` routers, `BF16` tables, `Q8_0`/`Q5_K`/`Q4_K` projections across `blk.0..40`) to `Q4_0` and `Q8_0`. That trims shard 1 file size by `224.5 MiB` (`235,388,928` bytes) and eliminates slow ARMv8.0 software `BF16` emulation while copying all **123 routed expert tensors** (`7.85 GB / 7.31 GiB`, mixed `IQ1_S`/`IQ2_XXS`/`IQ1_M`/`IQ2_XS`/`Q4_K`) and `token_embd.weight` byte-for-byte untouched.
2. **Stream the 20B engram and token embeddings:** The `11.52 GB` (`10.73 GiB`) per-layer engram stays `mmap`'d with `MADV_RANDOM`, and `--row-stream` fetches single rows of `token_embd.weight` (`273 MiB`) directly from UFS 2.1 (`< 1.1 MiB` resident).
3. **Cache hot experts (`350–800 MiB`):** With `token_embd` off RAM and `--ctx-checkpoints 0` freeing `505 MiB` of recurrent state, a frequency-decayed LRU expert cache plus lossy `--expert-substitute 0.15` cuts expert stream I/O by **19.3×** at `k=6` (`168.2 → 8.71 MiB/tok`) and **28.6×** at `k=4` (`168.2 → 5.88 MiB/tok`).
4. **Use both Exynos M2 cores and Mali-G71:** Exynos 8895 is pure ARMv8.0-A (no `dotprod`, `fp16`, or `i8mm`). Our patches add a persistent big.LITTLE threadpool with two-tier barriers, ARMv8.0 `4×8` NEON dense repacking (`10.21 GiB/s` on `output.weight`, `97.3%` of the measured `10.5 GiB/s` Exynos M2 ceiling), 2-row `!DOTPROD` MoE kernels, a single-pass fused NEON `GATED_DELTA_NET`, and a zero-dependency Mali-G71 OpenCL backend via `dlopen("/vendor/lib64/libOpenCL.so")` that runs `output.weight` in `15.31 ms` (`17.41 GiB/s`, `1.70×` faster on that projection and `+3.2%` end-to-end on tested `k=6` runs, matching CPU greedy output on tested prompts while keeping FP32 GPU vs FP16 CPU activation scales).

---

## Measured Benchmarks (`SM-G950F`, Stock Android 9)

All figures below were measured on retail `SM-G950F` (`G950FXXUCDZEE`, UFS 2.1, non-root). **Note on swap:** `Proc VmSwap` is the inference process's own `/proc/self/status` `VmSwap` sampled at `session-ready` (`0.000 MiB`); Android's OS-wide background zRAM stays around `~350–385 MiB` on a stock 4 GB phone and is reported separately as `Sys zRAM` in the app. **Note on quality:** `--ppl-step` over a 113-token sample and the `$1.10` bat-and-ball check are fast smoke tests, not full evaluation suites; `--expert-substitute 0.15` is a lossy, cache-state-dependent routing policy.

| Release / Mode | Decode | Prefill | Expert Stream Read | Overall Cache Hit | Proc `VmSwap` | `--ppl-step` (113 tok) | Bat & Ball (`$0.05`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v3.0` Turbo CLI (`k=4, c=800, sub=0.15, 8T, Mali`)** | **`3.874 tok/s`** | `4.3 tok/s` | **`5.88 MiB/tok`** | `80.5%` | `0 MiB` | `3.42` | Pass |
| **`v3.0` Quality CLI (`k=6, c=800, sub=0.15, 8T, Mali`)** | **`3.441 tok/s`** | `3.4 tok/s` | `8.71 MiB/tok` | `74.5%` | `0 MiB` | **`2.62`** | Pass |
| `v3.0` Safe-RAM CLI (`k=6 / k=4, c=600, sub=0.15, 8T`) | `3.172 / 3.553 tok/s` | `3.4 / 4.2 tok/s` | `14.6 / 9.05 MiB/tok` | `74.4%` | `0 MiB` | `2.62 / 3.42` | Pass |
| `v3.0` Live Android App (`t=4 M2, c=350, k=4/6, Mali`) | `2.11–3.0 tok/s` | `3.8 tok/s` | `6.8–16 MiB/tok` | `72–88%` | `0 MiB` | `2.62` | Pass |
| `v3.0` Full Routing on `S8-Turbo` (`k=8, c=800, sub=0, Mali`) | `1.476 tok/s` | `2.9 tok/s` | `77.74 MiB/tok` | `56.8%` | `0 MiB` | **`2.24`** | Pass |
| `v2.0` `S8-Turbo` + LTO (`k=6, c=0, 4T, anon`) | `1.339 tok/s` | `3.7 tok/s` | `168.2 MiB/tok` | `0%` | `0 MiB` | — | Pass |
| `v1.0` `UD-IQ1_S` Baseline (`k=8, c=0, 4T, mmap`) | `1.052 tok/s` | `2.1 tok/s` | `224.0 MiB/tok` | `0%` | `0 MiB` | `2.24` | Pass |

Controlled verbatim raw CLI logs (temperature, `/proc/meminfo` before & after, `k=4`/`k=6`/`k=8`, and Mali ON vs OFF ablation) are committed in [benchmarks/s8-v3-raw-logs.txt](benchmarks/s8-v3-raw-logs.txt).

**Apples-to-apples breakdown:**
- Same 8-expert routing (`v1.0` → `v3.0` full routing on `S8-Turbo`): `1.052 → 1.476 tok/s` (**`1.40×`**).
- Same 6-expert routing (`v2.0` → `v3.0` Quality): `168.2 → 8.71 MiB/tok` expert stream I/O (**`19.3×`** drop).
- Mali-G71 isolation (`BMOE_MALI=0` → `1` on `k=6` Quality): `3.308 → 3.414 tok/s` (**`+3.2%`** end-to-end; `1.70×` on `output.weight` alone).
- Full end-to-end peak (`v1.0` `k=8` → `v3.0` Turbo `k=4`): `1.052 → 3.874 tok/s` (**`3.68×`**; `28.6×` less expert stream I/O than `v2.0` `k=6`).

**What failed on real silicon:**
- **`Q2_K` dense weights:** Saved `330 MiB` of RAM, but pushed `--ppl-step` from `2.62` to `4.75` and failed the `$0.05` logic check (`$0.10`).
- **Full-graph Mali-G71 OpenCL + `DFlash Q4_0` (`v4.x`):** Draft acceptance reached `61–73%` under `--chatml`, but unswappable Mali ION allocations squeezed free RAM to `354 MiB` (triggering driver deadlocks) and lacking CPU `--expert-substitute` dropped GPU cache hits to `12%` (`142 MiB/tok`, `0.81–1.15 tok/s`).
- **CPU `--mtp` speculative decoding:** The 2B MTP head exceeded 4 GB RAM, and widening routed experts slowed CPU decode to `1.69–1.83 tok/s`.
- **`clImportMemoryARM` zero-copy import:** Measured `1.14 GiB/s` (`15×` slower than `CL_MEM_ALLOC_HOST_PTR`).

Thermal note: above `~37°C` battery temperature, Samsung's thermal daemon lowers Exynos M2 from `2.31 GHz` to `1.17–1.47 GHz`. Start benchmarks with a cool device (`<= 34°C`).

---

## Native Android App (`Qwen4 S8`)

The repository builds a `16.5 KiB` signed Android WebView shell ([android-app/](android-app/)) compiled with OpenJDK 17 and Android Build-Tools 34 (no Gradle). The APK bundles the manifest, DEX bytecode, icon, and loopback-locked `AndroidTelemetry` bridge (`http://127.0.0.1:8787/` only); the HTML/CSS/JS UI and offline fonts in [ui/](ui/) are deployed to `/data/local/tmp/bmoe/ui` by `deploy-s8.ps1` and served locally by `bmoe-server`.

---

## First-Time Setup From Scratch (Clean Windows PC + Galaxy S8)

**Prerequisites:** Android NDK r27c (`$env:ANDROID_NDK_HOME`), CMake, Ninja, ADB, OpenJDK 17, Android SDK Platform + Build-Tools 34, Python 3 with `numpy` and `gguf`, `aria2c` (for `download-model.ps1`), and ~22 GB free on the phone's `/data/local/tmp`.

```powershell
# 1. Clone this repo and pin upstream BigMoeOnEdge v0.56.0 + Helldez/llama.cpp submodule
git clone https://github.com/saim-x/qwen4-35b-a3b-s8.git
cd qwen4-35b-a3b-s8
mkdir workspace\src -Force
git clone https://github.com/Helldez/BigMoeOnEdge.git workspace\src\BigMoeOnEdge
git -C workspace\src\BigMoeOnEdge checkout 388f438f6ed0a6158111778903743ed2c49bf8fc
git -C workspace\src\BigMoeOnEdge submodule update --init --recursive   # pins Helldez/llama.cpp @ a2924f4

# 2. Apply S8 patches and cross-compile bmoe-cli + bmoe-server (API 28, armv8-a)
.\scripts\build-s8-engine.ps1

# 3. Get the 21.04 GB model pair (Option A: download Unsloth UD-IQ1_S and convert shard 1)
.\scripts\download-model.ps1 -OutDir .\models\UD-IQ1_S
python .\scripts\make-s8-turbo-gguf.py --src .\models\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf --dst .\models\S8-Turbo\Qwen4-35B-A3B-S8-Turbo-00001-of-00002.gguf
# (Option B: download pre-converted shard 1 from saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF
#  plus shard 2 from unsloth/Qwen4-35B-A3B-GGUF @ 3260a77.)

# 4. Build & install the Android WebView shell APK, then deploy engine + UI + fonts
.\scripts\build-apk.ps1 -Install
.\scripts\deploy-s8.ps1

# 5. Upload and verify both GGUF shards on the Galaxy S8 (/data/local/tmp/models/S8-Turbo/)
.\scripts\run-qwen4-s8.ps1 -LocalModelRoot .\models -PushOnly

# 6. Start the loopback server (127.0.0.1:8787) and open the app
.\scripts\start-demo-s8.ps1
```

**Model SHA-256 Fingerprints:**
- `Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` (`3260a77`): `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee`
- `Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf` (`3260a77`): `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
- `Qwen4-35B-A3B-S8-Turbo-00001-of-00002.gguf`: `dff28fe2d718d5a29938485047cc7174abfec405ed4c3f81fe9ef9e4f890483e`

---

## Daily Launch & CLI Commands (After Initial Upload)

After a phone reboot, restart `bmoe-server` over ADB before opening the APK. By default, `start-demo-s8.ps1` binds **loopback only (`127.0.0.1:8787`)** and does **not** force-stop any background apps (pass `-TrimRam` only on a dedicated spare phone, or `-AllowLan -ApiKey <secret>` to expose on Wi-Fi).

```powershell
# Default app session (loopback 127.0.0.1:8787, 350 MiB cache, 4 big M2 cores, Mali-G71)
.\scripts\start-demo-s8.ps1

# Turbo (k=4) or full 8-expert routing on S8-Turbo (k=8, sub=0)
.\scripts\start-demo-s8.ps1 -Turbo
.\scripts\start-demo-s8.ps1 -Exact

# Stop only the managed bmoe-server process
.\scripts\start-demo-s8.ps1 -Stop

# Headless CLI runs (model already on phone)
.\scripts\run-qwen4-s8.ps1 -SkipPush -Prompt "Explain MoE models in two sentences."
.\scripts\run-qwen4-s8.ps1 -SkipPush -Turbo -CacheMb 800 -Prompt "Explain MoE models in two sentences."
```

---

## Upstream & License

Patches target [Helldez/BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) (`v0.56.0`, commit `388f438f`) and its [Helldez/llama.cpp](https://github.com/Helldez/llama.cpp) submodule (commit `a2924f4`). Base weights come from [Unsloth's `UD-IQ1_S` quantization](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S) of Alibaba's Qwen4-35B-A3B (Apache-2.0).
