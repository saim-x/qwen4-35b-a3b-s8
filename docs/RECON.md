# Galaxy S8 (`SM-G950F`) Hardware Recon & Memory Budget

Captured via ADB on stock non-root Samsung Android 9 (`SDK 28`) on 2026-12-14.

## Device Silicon & OS

| Component | Measured Value | Engineering Implication |
| :--- | :--- | :--- |
| Model / Device | `SM-G950F` (`dreamltexx` / `dreamlte`) | Global Exynos variant (unlockable bootloader if root/headless mode is ever needed) |
| SoC | Samsung Exynos 8895 | 4x Cortex-A53 (`1.69 GHz`, `0x41/0xd03`) + 4x Exynos M2 Mongoose (`2.31 GHz`, `0x53/0x001`) |
| CPU ISA | ARMv8.0-A (`fp asimd evtstrm aes pmull sha1 sha2 crc32`) | **No `dotprod`, `fp16`, or `i8mm`** — binaries must ship an ARMv8.0-A CPU backend to avoid `SIGILL` |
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
| **`S8-Turbo` + LTO (`6 exp`, `anon`) — V2 Winner** | **`1.339`** (**+27%**) | **`3.6–3.7`** (**+76%**) | **`1,274 MiB`** (`-222 MiB`) | **`0–150 MiB`** | **`47–51 ms`** | Best speed + RAM + accuracy (`$0.05` & factual QA clean); fits alongside native APK |
| `S8-Turbo` (`8 exp` lossless, `anon`) | `1.231` | `3.2` | `1,274 MiB` | `0–232 MiB` | `75–80 ms` | Full 8-expert lossless with `-222 MiB` dense RAM |
| `UD-IQ1_S` (`6 exp`, `anon`, `--ctx-checkpoints 0`) | `1.294` | `3.5` | `1,496 MiB` | `0 MiB` | `54 ms` | Strong speedup; `S8-Turbo` beats it on speed & `-222 MiB` RAM |
| `UD-IQ1_S` (`8 exp`, `anon`, `--ctx-checkpoints 0`) | `1.231` | `3.5` | `1,496 MiB` | `0 MiB` | `86 ms` | Cool baseline record (`32.7°C` start) |
| `UD-IQ1_S` (`5 exp`, `anon`) | `1.215` | `2.8` | `1,496 MiB` | `0 MiB` | `38 ms` | Slightly slower than 6-exp once warm; keep 6-exp for better quality |
| `UD-IQ1_S` (`--route-ahead 1`, `8 / 6 exp`) | `1.196 / 1.203` | `2.9 / 1.0` | `1,496 MiB` | `0 MiB` | `66–106 ms` | Only 58% router agreement; hurt prefill — rejected |
| `UD-IQ1_S` (`--ngram`, lossless) | `0.988` | `3.1` | `1,496 MiB` | `0 MiB` | `87 ms` | Only 10.8% steps drafted on general prose — rejected |
| `UD-IQ1_S` (`--mtp`, 2B built-in head) | Swap-bound | — | `~3.0 GiB` | Full | — | 2B MTP head exceeds 4 GB RAM — rejected |
| `UD-IQ1_S` (`--drafter dflash-Q4_K_M`, `229 MiB`) | Verify-bound | — | `~1.7 GiB` | Low | — | Batch verify widens 256-expert reads N× with 0 cache — rejected |
| `UD-IQ1_S` (`--n-expert-used 4`) | `0.127` / slow | — | `1,496 MiB` | `0 MiB` | — | Pathological slowdown on `qwen4exp` at `k=4` — rejected |
