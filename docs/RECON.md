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

## Strategy

1. Cross-compile `BigMoeOnEdge` (`bmoe-cli`, `iobench`, `membench`) with Android NDK r27c targeting `arm64-v8a` / `android-28` (with multi-ISA backend modules so the ARMv8.0-A module activates cleanly on Exynos 8895).
2. Benchmark raw uncached `O_DIRECT` UFS 2.1 throughput on the S8 with `iobench` to pick optimal `--io-threads` and block alignment.
3. Smoke-test `bmoe-cli` on the S8 with a tiny synthetic MoE model (`make-tiny-moe.py`) to verify zero `SIGILL` crashes and clean streaming on API 28.
4. Push `Qwen4-35B-A3B` `UD-IQ1_S` (`21.27 GB`) to `/data/local/tmp/models/` and bring up real on-device token generation (`--cache-mb 0 --row-stream -t 4 --io-threads 4`), then tune speed/quality (`--drop-cold-experts`, `--n-expert-used`, CPU core pinning, and optional upgrade to `UD-IQ2_XXS`).
