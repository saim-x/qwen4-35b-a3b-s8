# Running a 56B-Parameter Qwen4 MoE on a 2017 Galaxy S8 (4 GB RAM, No Root)

*By Muhammad Saim (`saim-x`) · December 2026*

![Qwen4-35B-A3B running on a 2017 Samsung Galaxy S8](../assets/og-card.png)

A 2017 Samsung Galaxy S8 (`SM-G950F`) has **3.59 GiB** of usable RAM, a 10 nm Exynos 8895 with no ARMv8.2 `dotprod` or `fp16` instructions, a Linux 4.4.111 kernel that predates `io_uring`, and a Mali-G71 GPU whose stock OpenCL driver lacks subgroups. Android 9 takes roughly 1.2 GiB of that memory before you even open a terminal.

Alibaba's **Qwen4-35B-A3B** (`qwen4exp`) is a 35-billion-parameter Mixture-of-Experts model paired with a 20-billion-parameter per-layer n-gram engram table — **56.38 billion parameters total**, taking **21.0 GB** on disk even after 1.5-bit expert quantization (`UD-IQ1_S`).

Everyone assumes you need at least 16–24 GB of RAM to touch a model this size. Over a few days of profiling, kernel writing, and dead ends on a spare, unrooted Galaxy S8, we got it running **100% locally in Airplane Mode** at up to **3.87 tokens/sec** (`3.44 tok/s` in higher-quality 6-expert mode) with **0 MiB swap**, cutting flash traffic `28×` and shipping a `16.5 KB` native Android app with live hardware telemetry.

This post walks through the exact memory math, the six changes that took decode from `1.05 tok/s` to `3.87 tok/s`, and — just as useful — the things we tried that failed on real silicon.

---

## 1. Know the Silicon Before Touching Model Code

Before compiling anything, we profiled the S8 over ADB (`docs/RECON.md`) to find the hard physical ceilings:

| Subsystem | Measured on Retail `SM-G950F` | Why It Matters |
| :--- | :--- | :--- |
| CPU | 4× Exynos M2 (`2.31 GHz`) + 4× Cortex-A53 (`1.69 GHz`) | ARMv8.0-A only (`fp asimd aes pmull crc32`) — no `dotprod`, `fp16`, or `i8mm` |
| Memory bandwidth | `10.5 GiB/s` max on 4× M2 (`10.1 GiB/s` single-thread peak) | Sets the physical speed limit for every dense layer |
| GPU | ARM Mali-G71 MP20 (`/vendor/lib64/libOpenCL.so`) | Supports `cl_arm_integer_dot_product_accumulate_int8` (`arm_dot_acc`), no `cl_khr_subgroups` |
| UFS 2.1 storage | **`813 MiB/s`** idle (`O_DIRECT`, 4 lanes, 600 KiB scatter=3); **`596–665 MiB/s`** under 4-thread CPU load | Fast enough to stream routed experts live if you stay out of swap |
| Usable RAM | `3.59 GiB` total; **`2.3–2.5 GiB` available** after trimming idle background apps | Hard ceiling before Android `kswapd` / `lmkd` kills your process |

One finding stood out right away: UFS 2.1 random 3-tensor expert reads (`gate` + `up` + `down`, ~600 KiB total per active expert) sustain **~600–800 MiB/s** through `O_DIRECT` `pread()` even on Linux 4.4.111. On a 256-expert MoE where only 4–8 experts fire per token, flash storage is not automatically the bottleneck — **RAM eviction and ARMv8.0-A compute are**.

---

## 2. How 21 GB Fits Inside 3.59 GiB Without Swap

![Memory and compute architecture on Galaxy S8](../assets/architecture.png)

Qwen4-35B-A3B splits cleanly into four memory classes:

1. **Per-layer 3-gram engram (`per_layer_token_embd.weight`, `10.99 GiB`, `IQ4_NL`):** Only a handful of hash rows are read per token. Leaving it `mmap`'d with `MADV_RANDOM` costs roughly **10–18 major page faults per token** and keeps its resident footprint around `15–30 MiB`.
2. **256 routed experts across 40 layers (`*_exps.weight`, `7.85 GiB`, `IQ1_S`/`IQ2_XXS`):** Handed back to the OS (`madvise`) and streamed on demand with `O_DIRECT` in `BigMoeOnEdge`.
3. **Token embedding table (`token_embd.weight`, `273 MiB`, `IQ4_NL`):** Only one row is read per token during decode. Enabling `--row-stream` keeps `< 1.1 MiB` in RAM instead of pinning `273 MiB`.
4. **Dense skeleton (`1.54 GiB` upstream → `1.27 GiB` in `S8-Turbo`):** Attention, 30 Gated DeltaNet recurrent layers, routers, hyper-connections, shared experts, and the `273 MiB` `output.weight` head. This part runs on every token and has to stay in RAM.

We also disabled context checkpoints (`--ctx-checkpoints 0`). Each checkpoint saves `63.1 MiB` of DeltaNet recurrent state; turning off the default 8 checkpoints immediately recovered **`505 MiB`** of anonymous RAM.

### First Light (`v1.0` — `1.052 tok/s`)

With `--moe-stream --overlap --cache-mb 0 --row-stream --ctx-checkpoints 0 -t 4 --io-threads 4`, Qwen4-35B-A3B ran cleanly on the unrooted S8 on the first try:
- **Decode:** `1.052 tok/s` cold (`1.197 tok/s` warm `anon`, `1.064 tok/s` sustained over 128 tokens)
- **Flash read:** `224.0 MiB/token`, overlapped `92–97%` behind CPU compute (`47–80 ms` I/O stall)
- **Swap:** `0.0 MiB`

A subtle early trap: adding a `400 MiB` expert cache in `v1.0` (`--cache-mb 400`) actually **dropped speed 7× to `0.169 tok/s`**. With `1.54 GiB` of dense weights already resident, that extra `400 MiB` pushed Android into direct reclaim (`702` major faults/token) and tripped `BigMoeOnEdge`'s cache brake. Caching experts only works once you shrink the dense skeleton first.

---

## 3. Shrinking the Dense Skeleton (`v2.0` — `1.339 tok/s`)

Running `--compute-trace` on `v1.0` showed that **91% of decode time** was spent in CPU compute and RAM bandwidth, not flash I/O. Inspecting the GGUF tensor table exposed four easy targets inside the dense skeleton:

- `84 MB` of raw `F32` MoE routers (`ffn_gate_inp.weight`)
- `71 MB` of `BF16` projections (`ple_key`, `ple_value`, `indexer`) forcing slow software BF16-to-FP32 shifts on ARMv8.0-A
- `186 MB` of `Q8_0` hyper-connection down-inject matrices (`hc_*_down_inject`)
- `274 MB` of `Q5_K` / `Q4_K` attention, DeltaNet, shared-expert, and output matrices

We wrote a 195-line converter ([`scripts/make-s8-turbo-gguf.py`](../scripts/make-s8-turbo-gguf.py)) that re-quantizes those **489 dense matrices** into `Q4_0` (for heavy projections) and `Q8_0` (for routers and BF16 tables) while copying all `7.85 GiB` of routed experts and GGUF split metadata bit-for-bit untouched. That kept shard 1 directly compatible with Unsloth's `10.99 GiB` shard 2, saved **`222 MiB`** of resident RAM (`1,496 → 1,274 MiB`), and lifted decode to **`1.339 tok/s`** (`3.7 tok/s` prefill) with 6 active experts.

---

## 4. Six Hardware Fixes That Took It to `3.87 tok/s` (`v3.0`)

At `1.34 tok/s`, we were still leaving over two-thirds of the Exynos 8895 on the table. Profiling every graph node turned up six separate bottlenecks. Fixing all six is captured in two patches ([`patches/01-bmoe-s8-v3.patch`](../patches/01-bmoe-s8-v3.patch) and [`patches/02-llama-s8-v3.patch`](../patches/02-llama-s8-v3.patch)).

### Fix 1: Persistent big.LITTLE Threadpool & Two-Tier Barrier (`1,288×` on `tiny-moe`)
Stock `ggml-cpu` spun threads across all 8 cores without distinguishing the 4 fast Exynos M2 cores from the 4 slow Cortex-A53 cores. Worse, on `tiny-moe` it created/destroyed or contended on barriers at every tiny op (`1.42 tok/s`).

We added a persistent `owned_threadpool` that sorts CPUs by `cpuinfo_max_freq` (`workers[0..3]` pinned to Exynos M2 `cpu4..7`, `workers[4..7]` pinned to A53 `cpu0..3`), backs off to `sched_yield()` after `65,536` spin iterations, pins `io_worker` to A53 cores, and splits barriers into two tiers (`GGML_CPU_BL_MIN_KB=3072`). The A53 cores skip roughly `4,980` small ops per token and only wake up for heavy `MUL_MAT_ID`, `GATED_DELTA_NET`, and `>= 3 MiB` matmuls. On `tiny-moe`, throughput jumped from `1.42 tok/s` to **`1,830 tok/s`**.

### Fix 2: ARMv8.0-A `!DOTPROD` `4×8` NEON Dense Repacking (`99.6%` of DRAM Ceiling)
`llama.cpp`'s fast repacked matmul kernels assume ARMv8.2 `dotprod` (`sdot`) or `i8mm`. Without those instructions, Exynos M2 fell back to scalar/unpacked dot loops running at a fraction of memory speed.

`ggml_cpu_try_repack_dense_tensor()` repacks all **474 resident `Q4_0`/`Q8_0` dense tensors (`995 MiB`)** at session open into cache-aligned `4×8` NEON tiles using pure ARMv8.0 `vmull_s8` / `vmlal_high_s8` / `vpaddlq_s16` with dynamic `nth * 8` work-stealing. Microbenchmarking `output.weight` (`272.8 MiB`) on 4× Exynos M2 measured **`10.46 GiB/s`** (`26.08 ms`) — **99.6% of the chip's `10.5 GiB/s` memory read cap**. All 555 dense matmuls finish in `139.2 ms`.

### Fix 3: Custom ARMv8.0-A `!DOTPROD` 2-Row Batched MoE Kernels
We rewrote the `!__ARM_FEATURE_DOTPROD` NEON paths for `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `Q2_K`, and `Q3_K` to accumulate inside NEON vector registers instead of stalling on NEON-to-GPR moves, and added 2-row batched `ggml_vec_dot_iq1_s_q8_K_2row` and `ggml_vec_dot_iq2_xxs_q8_K_2row` kernels so each activation vector is read once per pair of expert rows.

### Fix 4: Single-Pass Fused NEON `GATED_DELTA_NET`
Qwen4 uses 30 Gated DeltaNet recurrent layers (`3:1` ratio with full attention). The default decode graph ran 5 separate passes plus `memcpy` over the recurrent state (`480 MiB` of state memory traffic per token). Fusing it into a single NEON pass with 1-head work-stealing cut traffic `4×` to **`120 MiB`** (`18.48 ms` cool, and only `14.72 ms` even when thermally downclocked to `1.17 GHz`).

### Fix 5: Self-Contained Mali-G71 OpenCL `arm_dot_acc` Accelerator (`17.41 GiB/s`)
Upstream `ggml-opencl` cannot run on the Galaxy S8 out of the box: Mali-G71 lacks `cl_khr_subgroups`, the Adreno allowlist rejects it, and linking against Khronos ICD headers adds ELF symbol versions absent from Samsung's `/vendor/lib64/libOpenCL.so`.

Instead, we built a tiny zero-dependency `mali_q4` backend right inside `repack.cpp` loaded via runtime `dlopen("/vendor/lib64/libOpenCL.so")`. It checks for `cl_arm_integer_dot_product_accumulate_int8` (`arm_dot_acc`), tiles `output.weight` (`272.8 MiB`) into a coalesced `[M/64][K/32][64]` SoA layout in `CL_MEM_ALLOC_HOST_PTR`, and dispatches directly to the 20 Mali-G71 shader cores:

- **`output.weight` (`272.8 MiB`) on 4× Exynos M2 (repacked NEON):** `26.08 ms` (`10.46 GiB/s`)
- **`output.weight` (`272.8 MiB`) on Mali-G71 MP20 (`arm_dot_acc`):** **`15.31 ms` (`17.41 GiB/s`)** — **`1.70×` faster** and **bit-exact**
- **End-to-end A/B (`BMOE_MALI=1` vs `0`):** Character-for-character identical text, `-10.0 ms/tok`, and `-93 ms` of CPU time saved per token (`3.414` vs `3.308 tok/s`).

### Fix 6: `28×` Lower Flash I/O (`168 → 5.88 MiB/tok`)
With `S8-Turbo` saving `222 MiB` and `--row-stream` freeing `273 MiB`, `1.1–1.3 GiB` of physical RAM stayed free at `session-ready`. That finally gave us room for a **`600–800 MiB` hot-expert cache** in RAM with **`0 MiB` swap**. Pairing that cache with `--expert-substitute 0.15` (nudging router ties within `15%` of the score range toward already-resident experts) pushed hit rates to **`74–88%`**, collapsing UFS flash reads from `168 MiB/tok` down to **`5.88–8.71 MiB/tok`**.

---

## 5. Full Measured Progression & Accuracy Checks

We checked every lossy knob against teacher-forced per-step perplexity (`--ppl-step` over 113 tokens) and the classic `$1.10` bat-and-ball reasoning trap (`$0.05` vs `$0.10`):

| Release / Mode | Start Temp | Decode | Prefill | Flash Read | Cache Hit | Swap | `--ppl-step` | Bat & Ball |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v3.0` Turbo CLI (`k=4, c=800, sub=0.15, 8T, Mali`)** | `34.2°C` | **`3.874 tok/s`** | **`4.3 tok/s`** | **`5.88 MiB/tok`** | `80.5%` | `0 MiB` | `3.42` | Pass (`$0.05`) |
| **`v3.0` Quality CLI (`k=6, c=800, sub=0.15, 8T, Mali`)** | `33.6°C` | **`3.441 tok/s`** | `3.4 tok/s` | `8.71 MiB/tok` | `74.5%` | `0 MiB` | **`2.62`** | Pass (`$0.05`) |
| `v3.0` Safe-RAM CLI (`k=4, c=600, sub=0.15, 8T`) | `36.5°C` | `3.553 tok/s` | `4.2 tok/s` | `9.05 MiB/tok` | `74.4%` | `0 MiB` | `3.42` | Pass (`$0.05`) |
| `v3.0` Live Android App (`t=4 M2, c=350, k=4/6, Mali`) | `29–34°C` | `1.59–3.0 tok/s` | `3.0 tok/s` | `6.8–16 MiB/tok` | `72–88%` | `0 MiB` | `2.62` | Pass (`$0.05`) |
| `v3.0` Lossless Exact (`k=8, c=800, sub=0, 8T, Mali`) | `36.6°C` | `1.476 tok/s` | `2.9 tok/s` | `77.74 MiB/tok` | `56.8%` | `0 MiB` | **`2.24`** | Pass (`$0.05`) |
| `v2.0` `S8-Turbo` + LTO (`k=6, c=0, 4T, anon`) | `33.0°C` | `1.339 tok/s` | `3.7 tok/s` | `168.2 MiB/tok` | `0%` | `0 MiB` | — | Pass (`$0.05`) |
| `v1.0` `UD-IQ1_S` Baseline (`k=8, c=0, 4T, mmap`) | `32.0°C` | `1.052 tok/s` | `2.1 tok/s` | `224.0 MiB/tok` | `0%` | `0 MiB` | `2.24` | Pass (`$0.05`) |

---

## 6. Physics Ceilings & Dead Ends (What Didn't Work)

Half the useful engineering knowledge came from experiments that failed on real silicon:

1. **The LPDDR4X speed-of-light wall (`110.7 ms/tok` floor):** Every single decode token has to read `1,002 MiB` of CPU dense weights (`95.4 ms` at `10.5 GiB/s`) plus `273 MiB` of `output.weight` on Mali-G71 (`15.3 ms` at `17.41 GiB/s`). That puts a hard **dense-only floor of `110.7 ms/tok` (`9.0 tok/s`)** before any MoE experts, DeltaNet state, attention, or engram reads.
2. **Full-graph Mali-G71 OpenCL + DFlash speculative decoding (`v4.x`):** To break past single-token bandwidth limits, we wrote a complete Mali-G71 OpenCL backend (`mali_gemm.cl` with coalesced `arm_dot_acc` tiled GEMMs, batched shared-expert `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS` kernels, and `fuse_moe_combine`) and paired it with a `223 MiB` `DFlash Q4_0` drafter (`61.2–72.9%` draft acceptance = `2.78–3.05 tok/verify` under `--chatml`). On a 4 GB phone, though, putting the whole graph into unswappable Mali ION memory squeezed free RAM down to `354 MiB` (triggering Mali driver futex deadlocks), and the GPU device cache had no `--expert-substitute`, dropping cache hit rates from `80%` to `12%` (`142 MiB/tok` UFS reads → `0.81–1.15 tok/s`). Hybrid CPU + Mali output-head beat full-GPU cleanly.
3. **`Q2_K` dense weights:** Dropping `attn_qkv_gate`, `ssm_out`, `hc_*`, and `shexp` to `Q2_K` freed `330 MiB`, but wrecked quality (`--ppl-step` jumped from `2.62` to `4.75`, next-token hit fell from `76.1%` to `64.6%`, and the model fell for the `$0.10` bat-and-ball trap).
4. **CPU `--mtp` speculative decoding:** The built-in 2B MTP head blew past 4 GB RAM, and widening routed experts `3.5×` on CPU verify steps slowed decode down to `1.69–1.83 tok/s`.
5. **`clImportMemoryARM` zero-copy host import:** Sounded ideal on paper, measured only **`1.14 GiB/s`** on Exynos 8895 — `15×` slower than `CL_MEM_ALLOC_HOST_PTR`.
6. **Live Android App traps that CLI benchmarks hide:**
   - **WebView RAM (`~220 MiB`):** Running `--cache-mb 600` alongside our APK left `380 MiB` free and got the app killed by Android `lmkd`. Lowering the APK default to `--cache-mb 350` kept `600–780 MiB` free with zero kills.
   - **Preemption livelock on `cpu0..3`:** Running 8 spinning compute threads inside `bmoe-server` starved Android WebView, SurfaceFlinger, and `io_worker` (`344,363` non-voluntary preemptions on `cpu0` alone, causing `3.6 s/tok` stalls). Pinning `bmoe-server` to `-t 4` (Exynos M2 `cpu4..7`) with 2 I/O threads on A53 rescued live-app speed by `5.4×`.
   - **Stock Android 9 WebView 71:** On a factory-reset S8 without Play Store updates, Chromium 71 throws a `SyntaxError` on ES2020 `??` and refuses `display: grid` on `<button>`. Replacing two `??` operators and switching one button to `<div role="button">` made the UI work cleanly on untouched 2019 firmware.
   - **Samsung's `37°C` thermal cliff:** Once battery temperature passes `37–40°C`, Exynos M2 throttles from `2.31 GHz` to `1.17–1.47 GHz`.

---

## 7. Watch It Run Offline

Here are two frames from our uncut 88-second recording on the Galaxy S8 in Airplane Mode ([`assets/demo-s8-app.mp4`](../assets/demo-s8-app.mp4)) — first showing the live Hardware X-Ray panel mid-generation (`92% compute / 8% I/O wait`, `6.8 MiB/tok`, `30.8°C`), and then the finished `$0.05` algebra answer:

<p align="center">
  <img src="../assets/demo-s8-app-xray.png" width="320" alt="Live Hardware X-Ray telemetry on Galaxy S8">
  &nbsp;&nbsp;
  <img src="../assets/demo-s8-app-final.png" width="320" alt="Completed $0.05 algebra answer in Airplane Mode">
</p>

You can also watch the 32-second 1.0x real-time `adb shell` CLI capture ([`assets/demo-s8-cli.mp4`](../assets/demo-s8-cli.mp4)), showing `83.9%` cache hit rate, `6.76 MiB/tok` flash read, `0.000 MiB` swap, and `1.14 GiB` RAM still free.

---

## 8. Reproducing It

Clone the repository and run the setup scripts from Windows with USB debugging enabled:

```powershell
git clone https://github.com/saim-x/qwen4-35b-a3b-s8.git
cd qwen4-35b-a3b-s8
.\scripts\build-s8-engine.ps1
python .\scripts\make-s8-turbo-gguf.py
.\scripts\build-apk.ps1 -Install
.\scripts\deploy-s8.ps1
.\scripts\start-demo-s8.ps1
```

Pre-converted shard 1 weights and the optional `DFlash Q4_0` drafter are available on Hugging Face under [`saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF`](https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF); pair them with shard 2 from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
