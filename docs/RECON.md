# Galaxy S8 (`SM-G950F`) Hardware Recon & Memory Budget

Captured via ADB on stock non-root Samsung Android 9 (`SDK 28`) on 2026-12-14.

## Device Silicon & OS

| Component | Measured Value | Engineering Implication |
| :--- | :--- | :--- |
| Model / Device | `SM-G950F` (`dreamltexx` / `dreamlte`) | Global Exynos variant (unlockable bootloader if root/headless mode is ever needed) |
| SoC | Samsung Exynos 8895 | 4x Cortex-A53 (`1.69 GHz`, `0x41/0xd03`) + 4x Exynos M2 Mongoose (`2.31 GHz`, `0x53/0x001`) |
| CPU ISA | ARMv8.0-A (`fp asimd evtstrm aes pmull sha1 sha2 crc32`) | **No `dotprod`, `fp16`, or `i8mm`**; binaries must ship an ARMv8.0-A CPU backend to avoid `SIGILL` |
| GPU | ARM Mali-G71 MP20 | `libvulkan.so` and `libOpenCL.so` present in `/vendor/lib64/` |
| Kernel | Linux `4.4.111` `aarch64` | Predates `io_uring`; flash streaming uses multi-threaded `pread()` / `O_DIRECT` + `mmap` |
| Android / Root | Android 9 (`API 28`), non-root stock (`verifiedboot=green`) | `/data/local/tmp` supports native ARM64 execution (`EXEC_OK`), `Max address space = unlimited`, `overcommit_memory = 1` |
| RAM | `3,768,036 kB` (`3.59 GiB`) total | `2,093 MiB` available idle; **`2,388 MiB` (`2.33 GiB`) available** after trimming idle background apps via `am kill-all` + `am force-stop`, plus `1,600 MiB` free zRAM swap |
| Internal Storage | `54 GB` UFS 2.1 (`45 GB` free on `/data`) | Sequential buffered write `435 MB/s`; real uncached `O_DIRECT` random expert read (`600 KiB` scatter=3): **`813.0 MiB/s` idle (4 lanes)** and **`596.4 - 665.0 MiB/s` under 4-thread CPU load** |

## Measured S8 Engine & Hardware Benchmarks (`BigMoeOnEdge v0.56.0`, API 28, `armv8-a`)

- **Memory bandwidth (`bmoe-membench`, 512 MiB anon, 1 thread):** `10,110.7 MiB/s` peak (`8,965.9 MiB/s` mean).
- **Uncached UFS 2.1 `O_DIRECT` (`bmoe-iobench`, `600 KiB` slice `scatter=3` matching `UD-IQ1_S` expert gate+up+down):**
  - Idle CPU: 1 lane `303.8 MiB/s`, 2 lanes `597.5 MiB/s`, **4 lanes `813.0 MiB/s` (`0.96 ms` lat)**, 8 lanes `811.0 MiB/s`.
  - Under 4-thread CPU compute load: 2 lanes `369.6 MiB/s`, **4 lanes `596.4 MiB/s`**, **8 lanes `665.0 MiB/s`**.
- **Core scheduling (`tiny-moe.gguf`, `--moe-stream --overlap --cache-mb 0 --row-stream -t 4 --io-threads 4`):**
  - Unpinned HMP scheduling (`1.600 tok/s`) outperformed `taskset f0` (`1.107 tok/s`) by **45%**, because letting Linux place the 4 I/O threads on `cpu0-3` (A53) avoids starving the 4 compute threads on `cpu4-7` (M2).
  - Resident vs `--moe-stream --cache-mb 0 --row-stream` produced **byte-identical output** with `o_direct=1` and `0.00` major faults/token.

## Qwen4-35B-A3B (`qwen4exp`) Footprint Analysis

Inspected directly from GGUF v3 headers of `unsloth/Qwen4-35B-A3B-GGUF`:
- Architecture: `qwen4exp`, 41 blocks, 256 routed experts/layer, 8 active experts/token, `expert_ffn = 512`, `shared_ffn = 512`, per-layer 3-gram engram (`8` heads/ngram).
- Split layout:
  - `00001-of-00002.gguf`: transformer + routed experts (`9.75 GB` for `UD-IQ1_S`, `11.88 GB` for `UD-IQ2_XXS`).
  - `00002-of-00002.gguf`: `per_layer_token_embd.weight` (`IQ4_NL`, `11.52 GB`, shared byte-identical tensor across `UD-IQ1_S`..`UD-Q4_K_XL`).

### Resident RAM Budget (`UD-IQ1_S`)

| Tensor Group | Size in File | Residency Strategy (`BigMoeOnEdge`) | Resident RAM |
| :--- | ---: | :--- | ---: |
| Routed experts (`*_exps.weight`, `IQ1_S`) | `7,851.7 MB` | `O_DIRECT` flash streaming (`--cache-mb 0`) | `~0 MB` |
| Per-layer engram (`00002-of-00002.gguf`, `IQ4_NL`) | `11,520.0 MB` | `mmap` + `MADV_RANDOM` (sparse row faults) | `~10-30 MB` |
| `token_embd.weight` | `~350 MB` | Row-gathered flash streaming (`--row-stream`) | `< 1 MB` |
| Dense skeleton (attention, Gated DeltaNet, routers, norms, shared experts, output head, `ple_conv1d`) | `~1,540 MB` | Resident in RAM | `~1,540 MB` |
| **Total Expected Resident Footprint** | **21.27 GB on UFS** | **Fits inside 2,388 MiB stock `MemAvailable`!** | **`~1.55 - 1.70 GB`** |

## Live `Qwen4-35B-A3B` (`UD-IQ1_S`, `21.27 GB`) Benchmark Sweep on Galaxy S8

All runs executed via ADB on stock non-root `SM-G950F` (Android 9 / API 28, Exynos 8895, 4 GB RAM, internal UFS 2.1) using our custom `armv8-a` `BigMoeOnEdge v0.56.0` build with `--moe-stream --overlap --row-stream --row-stream-mb 16`.

| Configuration | Tokens | Ctx | Decode (`tok/s`) | Prefill (`tok/s`) | RSS (`MiB`) | Swap (`MiB`) | Major Faults/tok | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`dense=anon, t=4, io=4, cache=0` (Winner)** | 48 | 512 | **`1.197`** | `2.7` | `1,161` | `530` | `17.94` | Peak lossless speed, `0.082 s/tok` I/O stall |
| **`dense=anon, t=4, io=4, cache=0` (Sustained 128-tok coding)** | 128 | 1024 | **`1.064`** | **`3.0`** | `1,698` | **`0.0`** | **`11.99`** | Streamed `28.0 GiB` @ `788.9 MiB/s`, `38.4°C` battery, clean Python output |
| `dense=anon, t=4, io=6, cache=0` | 48 | 512 | `1.187` | `2.7` | `1,178` | `511` | `17.98` | Virtually identical to `io=4` |
| `dense=warm, t=4, io=4, cache=0` | 48 | 512 | `1.081` | `2.5` | `1,331` | `131` | `16.77` | Clean low-swap alternative |
| `dense=mmap, t=4, io=4, cache=0` (Cold first run) | 48 | 512 | `1.052` | `2.1` | `1,041` | **`0.0`** | `164.73` | Cold page cache, `2,201 MiB` still available |
| `dense=mmap, t=6, io=4, cache=0` | 48 | 512 | `0.906` | `2.7` | `1,687` | `0.0` | `14.42` | 6 threads spill onto A53 little cores (straggler penalty) |
| `dense=warm, t=4, io=4, cache=400 --force-cache` | 48 | 512 | `0.169` | `2.5` | `1,525` | `162` | `702.25` | Triggers Android reclaim & `cache brake` (`400 -> 220 MiB`); **do not cache experts on 4 GB RAM** |

### Why It Works on 4 GB RAM
1. **Zero expert cache (`--cache-mb 0`):** UFS 2.1 `O_DIRECT` streams `168–224 MiB/token` at **`761–801 MiB/s`** across 4 lanes and overlaps 92–97% of flash I/O behind ARMv8.0-A compute (`47–80 ms` stall), avoiding Android `kswapd`/direct-reclaim thrashing entirely.
2. **Row-streamed token embeddings (`--row-stream --row-stream-mb 16`):** Keeps the `273 MiB` `token_embd` table out of RAM (`0.8 MiB` resident).
3. **Sparse `mmap` for the 20B engram (`per_layer_token_embd`, `10.99 GiB`):** Left `mmap`'d with `MADV_RANDOM`, incurring only `~10–17` major page faults per token.
4. **Compact hybrid state + zero checkpoints (`--ctx-checkpoints 0`):** Disabling default context checkpoints saves `505 MiB` of anonymous RAM (`8 × 63.1 MiB`), while Qwen4's 3:1 Gated DeltaNet + sparse attention requires only `5.31 MiB` KV + `63.09 MiB` recurrent state at `c=512`.

## V2 Speed, Model Modification & Speculative Decoding Experiments

Tested on the same `SM-G950F` after profiling with `--compute-trace` (which revealed ~91% compute/RAM-bandwidth bottleneck, `84 MB` raw `F32` MoE routers, `71 MB` software-emulated `BF16`, `186 MB` `Q8_0` hyper-connections, and `274 MB` `Q5_K` dense matrices):

| Experiment | Decode (`tok/s`) | Prefill (`tok/s`) | Dense RAM | Swap | I/O Stall | Verdict / Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`S8-Turbo` + LTO (`6 exp`, `anon`, V2 Winner)** | **`1.339`** (**+27%**) | **`3.6–3.7`** (**+76%**) | **`1,274 MiB`** (`-222 MiB`) | **`0–150 MiB`** | **`47–51 ms`** | Best speed + RAM + accuracy (`$0.05` & factual QA clean); fits alongside native APK |
| `S8-Turbo` (`8 exp` lossless, `anon`) | `1.231` | `3.2` | `1,274 MiB` | `0–232 MiB` | `75–80 ms` | Full 8-expert lossless with `-222 MiB` dense RAM |
| `UD-IQ1_S` (`6 exp`, `anon`, `--ctx-checkpoints 0`) | `1.294` | `3.5` | `1,496 MiB` | `0 MiB` | `54 ms` | Strong speedup; `S8-Turbo` beats it on speed & `-222 MiB` RAM |
| `UD-IQ1_S` (`8 exp`, `anon`, `--ctx-checkpoints 0`) | `1.231` | `3.5` | `1,496 MiB` | `0 MiB` | `86 ms` | Cool baseline record (`32.7°C` start) |
| `UD-IQ1_S` (`5 exp`, `anon`) | `1.215` | `2.8` | `1,496 MiB` | `0 MiB` | `38 ms` | Slightly slower than 6-exp once warm; keep 6-exp for better quality |
| `UD-IQ1_S` (`--route-ahead 1`, `8 / 6 exp`) | `1.196 / 1.203` | `2.9 / 1.0` | `1,496 MiB` | `0 MiB` | `66–106 ms` | Only 58% router agreement; hurt prefill (rejected) |
| `UD-IQ1_S` (`--ngram`, lossless) | `0.988` | `3.1` | `1,496 MiB` | `0 MiB` | `87 ms` | Only 10.8% steps drafted on general prose (rejected) |
| `UD-IQ1_S` (`--mtp`, 2B built-in head) | Swap-bound | `n/a` | `~3.0 GiB` | Full | `n/a` | 2B MTP head exceeds 4 GB RAM (rejected) |
| `UD-IQ1_S` (`--drafter dflash-Q4_K_M`, `229 MiB`) | Verify-bound | `n/a` | `~1.7 GiB` | Low | `n/a` | Batch verify widens 256-expert reads N× with 0 cache (rejected) |
| `UD-IQ1_S` (`--n-expert-used 4`) | `0.127` / slow | `n/a` | `1,496 MiB` | `0 MiB` | `n/a` | Pathological slowdown on `qwen4exp` at `k=4` (rejected) |

## V3.0 Runtime Architecture Overhaul (Hybrid Exynos 8895 + Mali-G71 OpenCL)

Starting from `v2.0` (`1.339 tok/s` decode, `3.7 tok/s` prefill), we profiled every millisecond of decode and eliminated six stacked hardware and runtime bottlenecks via two reproducible patches ([patches/01-bmoe-s8-v3.patch](../patches/01-bmoe-s8-v3.patch) and [patches/02-llama-s8-v3.patch](../patches/02-llama-s8-v3.patch)):

### Six Root-Cause Fixes Shipped in v3.0
1. **Exynos 8895 Threadpool & Two-Tier big.LITTLE Barrier (`1,288×` on `tiny-moe`: `1.42 → 1,830 tok/s`):**
   - Added a persistent `owned_threadpool` with big-core-first `cpuinfo_max_freq` pinning (`workers[0..3]` → Exynos M2 `cpu4..7`, `workers[4..7]` → Cortex-A53 `cpu0..3`), `sched_yield()` backoff after `65,536` spin iterations, `io_worker` pinning to little cores, and a two-tier big.LITTLE barrier (`GGML_CPU_BIGLITTLE`, `GGML_CPU_BL_MIN_KB=3072`) so little cores skip ~4,980 small ops and only join heavy `MUL_MAT_ID`, `GATED_DELTA_NET`, and `MUL_MAT >= 3 MiB` ops.
2. **ARMv8.0-A `!DOTPROD` Dense `4×8` NEON Repacking (`97.3%` of Exynos M2 DRAM Ceiling):**
   - `ggml_cpu_try_repack_dense_tensor()` repacks `475` dense `Q4_0`/`Q8_0` tensors (`1,268 MiB`) to ARMv8.0 `4×8` NEON at session open, with `nth * 8` dynamic work-stealing chunks.
   - Measured `output.weight` (`272.8 MiB`) on 4× Exynos M2: **`10.21 GiB/s`** (`26.08 ms`, using binary GiB = `272.8 / 1024 / 0.02608`, or **97.3%** of the Exynos M2 `10.5 GiB/s` DRAM read cap). All 555 dense `MUL_MAT`s (`1,275 MiB`) complete in `139.2 ms` (`8.94 GiB/s`).
3. **Custom ARMv8.0-A `!DOTPROD` MoE & K-Quant Kernels + 2-Row Batching:**
   - Rewrote `!__ARM_FEATURE_DOTPROD` NEON paths for `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `Q2_K`, and `Q3_K` using `vmull_s8`/`vmlal_high_s8`/`vpaddlq_s16` + `vmlaq_n_s32` vector accumulators (eliminating inner-loop NEON→GPR stalls), added 2-row batched `ggml_vec_dot_iq1_s_q8_K_2row` & `ggml_vec_dot_iq2_xxs_q8_K_2row`, and lowered `MUL_MAT_ID` `chunk_size` to `16`/`32`.
4. **Fused Single-Pass NEON `GATED_DELTA_NET`:**
   - Replaced the 5-pass + `memcpy` decode path (`480 MiB` state traffic across 30 recurrent layers) with a single-pass fused NEON kernel (`120 MiB` traffic) and 1-head work-stealing (`18.48 ms` cool → `14.72 ms` even when thermally halved to `1.17 GHz`).
5. **Self-Contained Mali-G71 MP20 OpenCL `arm_dot_acc` Accelerator (`17.41 GiB/s`, `1.70×` Faster Than 4× Big CPU):**
   - Upstream `ggml-opencl` cannot run on Galaxy S8 (`Mali-G71` lacks `cl_khr_subgroups`, allowlist rejects Mali, and Khronos ICD adds ELF symbol versions missing from `/vendor/lib64/libOpenCL.so`).
   - Built a zero-build-dependency `mali_q4` backend directly into `repack.cpp` via `dlopen("/vendor/lib64/libOpenCL.so")`, using `cl_arm_integer_dot_product_accumulate_int8` (`arm_dot_acc`), tiled `[M/64][K_blocks][64]` `Q4_0` SoA layout in `CL_MEM_ALLOC_HOST_PTR`, non-blocking `clEnqueueWriteBuffer`, and direct `clEnqueueReadBuffer`.
   - Microbenchmark on `output.weight` (`272.8 MiB`): **`15.31 ms` (`17.41 GiB/s`)** vs `26.08 ms` (`10.21 GiB/s`) on 4× repacked Exynos M2 (**1.70× faster** on that projection), and 4-token `q4_0_tiled_gemm4` hit `22.34 ms` (`5.59 ms/tok`). Note: GPU retains FP32 activation scales while CPU rounds them to FP16, so the paths are numerically distinct rather than bit-identical.
   - End-to-end A/B on S8 (`BMOE_MALI=1` vs `BMOE_MALI=0`): identical greedy output on tested prompts, **`3.414 tok/s` vs `3.308 tok/s`** (`+3.2%` end-to-end, `-10.0 ms/tok`, `-93 ms` CPU-s/tok, `0.000 MiB` process `VmSwap`).
6. **`19.3×` (`k=6`) to `28.6×` (`k=4`) Expert Stream I/O Reduction via `--row-stream` + Hot-Expert Cache + `--expert-substitute 0.15`:**
   - Row-streaming `token_embd.weight` (`273 MiB`) leaves `1,100–1,250 MiB` `MemAvailable` at `session-ready`, unlocking `600–800 MiB` (CLI) / `350 MiB` (live Android APK) of hot-expert cache with `0.000 MiB` process `VmSwap` and `74–88%` overall cache hit rates. Note: `--expert-substitute 0.15` is a lossy, cache-state-dependent routing policy.

### V3.0 Measured Benchmark & `--ppl-step` Smoke-Test Matrix (`SM-G950F`, Stock Android 9)

Verbatim controlled 4-case raw CLI logs (temperature, `/proc/meminfo` before & after, `k=4/6/8`, and Mali ON vs OFF ablation) are stored in [benchmarks/s8-v3-raw-logs.txt](../benchmarks/s8-v3-raw-logs.txt) (measured at `28.7–31.0°C`: `2.541 tok/s` / `5.58 MiB/tok` @ `k=4`, `2.351–2.516 tok/s` @ `k=6`, `1.968 tok/s` @ `k=8` full routing). Earlier boost-clocked peak runs are listed below alongside the controlled baseline rows:

| Mode / Configuration | Start Temp | Decode (`tok/s`) | Prefill (`tok/s`) | Flash Read (`MiB/tok`) | Cache Hit | `--ppl-step` (113 tok) | Next-Tok Hit | Bat & Ball (`$0.05`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v3.0` Turbo CLI (`k=4, c=800, sub=0.15, t=8, MALI=1`)** | `34.2°C` | **`3.874`** (**`3.68×`** v1) | **`4.3`** | **`5.88`** (**`28×`** ↓) | `80.5%` | `3.4165` | `69.0%` | Pass (`$0.05`) |
| `v3.0` Turbo CLI safe-RAM (`k=4, c=600, sub=0.15, t=8, MALI=1`) | `36.5°C` | **`3.553`** | **`4.2`** | `9.05` | `74.4%` | `3.4165` | `69.0%` | Pass (`$0.05`) |
| **`v3.0` Quality CLI (`k=6, c=800, sub=0.15, t=8, MALI=1`)** | `33.6–35.1°C` | **`3.414–3.441`** (**`3.27×`** v1) | `3.1–3.4` | `8.71` | `74.5%` | **`2.6197`** | **`76.1%`** | Pass (`$0.05`) |
| `v3.0` Quality CLI safe-RAM (`k=6, c=600, sub=0.15, t=8, MALI=1`) | `36.5°C` | **`3.172`** | `3.4` | `14.56` | `74.8%` | `2.6197` | `76.1%` | Pass (`$0.05`) |
| `v3.0` Quality CLI CPU-only (`k=6, c=800, sub=0.15, t=8, MALI=0`) | `35.1°C` | `3.308` | `3.2` | `8.71` | `74.5%` | `2.6197` | `76.1%` | Pass (`$0.05`) |
| `v3.0` Lossless exact (`k=8, c=800, sub=0, t=8, MALI=1`) | `36.6°C` | `1.476` | `2.9` | `77.74` | `56.8%` | **`2.2379`** | **`78.8%`** | Pass (`$0.05`) |
| `v2.0` `S8-Turbo` (`k=6, c=0, t=4`) | `33°C` | `1.339` | `3.7` | `168.2` | `0%` | `n/a` | `n/a` | Pass (`$0.05`) |
| `v1.0` `UD-IQ1_S` (`k=8, c=0, t=4, mmap`) | `32°C` | `1.052` | `2.1` | `224.0` | `0%` | `2.2379` | `78.8%` | Pass (`$0.05`) |

### Estimated Dense-Weight Bandwidth Floor & Rejected V3 Dead Ends
- **Estimated Exynos 8895 LPDDR4X Dense-Only Floor:** Under serialized stage assumptions, reading `1,002 MiB` of CPU dense weights (`93.2 ms` at `10.5 GiB/s`) + `273 MiB` `output.weight` on Mali-G71 (`15.3 ms` at `17.41 GiB/s`) gives an **estimated dense-only floor of `108.5 ms/tok` (`~9.2 tok/s`)** before MoE experts (`~114–171 MiB` `!DOTPROD`), 30 DeltaNet layers, attention, norms, or engram reads.
- **Rejected Dead Ends (Measured & Discarded):**
  - `S8-Turbo-v3-Q2K` (`Q2_K` on `attn_qkv_gate`/`ssm_out`/`hc_*`/`shexp`): saved `330 MiB` RAM, but degraded `--ppl-step` from `2.62 → 4.75` (`76.1% → 64.6%`), failed bat-and-ball (`$0.10`), and hallucinated prose.
  - `--mtp --draft 2/3` speculative decoding on CPU: fit in RAM (`0 MiB` swap, `39–43%` acceptance), but dropped speed to `1.69–1.83 tok/s` because 4-token verify is `!DOTPROD` compute-bound (`731 ms/verify`) and widens routed experts `3.5×`.
  - `BMOE_MALI_MIN_MB=12` (31 tensors on Mali-G71): slower (`3.13 vs 3.83 tok/s`) due to `~0.75 ms` sync `clFinish` overhead per dispatch.
  - `clImportMemoryARM` zero-copy host import: ran at only `1.14 GiB/s` (`15×` slower than `CL_MEM_ALLOC_HOST_PTR`).
  - `--expert-substitute 0.20` at `k=4`: hurt bat-and-ball first-pass reasoning (`$0.10` before self-correction); `0.15` preserves accuracy cleanly.

### Real-Hardware Live Android APK Findings (`com.qwen4.s8demo` + `bmoe-server`)
Testing on real Galaxy S8 hardware caught three critical production behaviors invisible in headless CLI benchmarks:
1. **4 GB RAM Budget with Android WebView (`~220 MiB`):** Running `--cache-mb 600` alongside `com.qwen4.s8demo` pushed `MemAvailable` down to `380 MiB` and triggered Android `lmkd` to kill the foreground APK. Lowering `start-demo-s8.ps1` to **`--cache-mb 350`** keeps **`~600–650 MiB` `MemAvailable`** with zero `lmkd` kills while still achieving **`72–88%` cache hit rate**.
2. **Disjoint Big/Little Core Scheduling for Live UI:** Running `t=8` inside `bmoe-server` pinned spinning compute threads onto `cpu0..3` where Android WebView, SurfaceFlinger, and `io_worker` run (`344,363` non-voluntary preemptions on `cpu0` alone → `3.6 s/tok` barrier stalls!). Switching `start-demo-s8.ps1` to **`-t 4` (dedicated Exynos M2 `cpu4..7`) + `--io-threads 2` (A53 `cpu0..1`)** eliminated preemption livelock completely (instant **`5.4×`** live-app rescue even at `40.7°C`, keeping UI silky smooth).
3. **Samsung Thermal Throttling Cliff:** Above `~37–40°C` battery temperature, Samsung's thermal daemon throttles Exynos M2 from `2.31 GHz` down to `1.17–1.47 GHz` (`~2×` decode slowdown); for live stage demos, start on a cool phone (`<= 34°C`).
