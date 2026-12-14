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
1. **Zero expert cache (`--cache-mb 0`):** UFS 2.1 `O_DIRECT` streams `224.25 MiB/token` at **`761–789 MiB/s`** across 4 lanes and overlaps 92% of flash I/O behind ARMv8.0-A compute (`0.080 s/token` stall), avoiding Android `kswapd`/direct-reclaim thrashing entirely.
2. **Row-streamed token embeddings (`--row-stream --row-stream-mb 16`):** Keeps the `273 MiB` `token_embd` table out of RAM (`0.8 MiB` resident).
3. **Sparse `mmap` for the 20B engram (`per_layer_token_embd`, `10.99 GiB`):** Left `mmap`'d with `MADV_RANDOM`, incurring only `~12–18` major page faults per token.
4. **Compact hybrid state:** Qwen4's 3:1 Gated DeltaNet + sparse attention requires only `5.31 MiB` KV + `63.09 MiB` recurrent state at `c=512` (`~148 MiB` compute buffer).
