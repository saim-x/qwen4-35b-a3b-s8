<img src="assets/icon.svg" width="64" height="64" alt="">

# Qwen4-35B-A3B on a 2017 Samsung Galaxy S8 (4 GB RAM, Stock Non-Root Android 9)

Running Alibaba's **35-billion-parameter** Mixture-of-Experts model (**`Qwen4-35B-A3B`**, plus its **20B-parameter n-gram engram table**, `21.27 GB` on disk as `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ1_S`) **100% locally on a stock, non-root 2017 Samsung Galaxy S8 (`SM-G950F`, Exynos 8895, 4 GB RAM, Android 9 / API 28)** — achieving **`1.06 – 1.20 tok/s` full 8-expert lossless decode with zero swap**.

## Measured Results (`SM-G950F`, Stock Android 9, Full 8/256 Experts)

| Mode | Decode | Prefill | Resident RSS | Swap | Flash Read (`O_DIRECT`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`dense=anon, -t 4, --io-threads 4, --cache-mb 0` (48 tok)** | **`1.197 tok/s`** | `2.7 tok/s` | `1,161 MiB` | `530 MiB` | `224.25 MiB/tok` |
| **`dense=anon, -t 4, --io-threads 4, --cache-mb 0` (128 tok, `c=1024`)** | **`1.064 tok/s`** | **`3.0 tok/s`** | `1,698 MiB` | **`0.0 MiB`** | `28.0 GiB` @ **`788.9 MiB/s`** (`0.080 s/tok` stall) |
| `dense=warm, -t 4, --io-threads 4, --cache-mb 0` | `1.081 tok/s` | `2.5 tok/s` | `1,331 MiB` | `131 MiB` | `224.25 MiB/tok` |
| `dense=mmap, -t 4, --io-threads 4, --cache-mb 0` (Cold first run) | `1.052 tok/s` | `2.1 tok/s` | `1,041 MiB` | **`0.0 MiB`** | `224.25 MiB/tok` |

Full hardware recon, UFS 2.1 `O_DIRECT` benchmarks (`813 MiB/s` idle / `665 MiB/s` under CPU load), and ablation findings are in [docs/RECON.md](docs/RECON.md).

## How It Works

1. **Custom `android-28` / pure `armv8-a` build of `BigMoeOnEdge v0.56.0`:** Prebuilt APKs target API 29+ (`android_get_device_api_level` missing on Android 9) and many edge engines require ARMv8.2 `dotprod`. Exynos 8895 is pure ARMv8.0-A, so we cross-compile with Android NDK r27c (`-DANDROID_PLATFORM=android-28 -DGGML_CPU_ARM_ARCH=armv8-a`).
2. **Zero expert cache (`--cache-mb 0`) + overlapped `O_DIRECT` streaming (`--moe-stream --overlap`):** On 4 GB RAM, even a `400 MiB` expert cache triggers Android direct reclaim (`0.169 tok/s`). With `--cache-mb 0`, the S8's UFS 2.1 streams `224.25 MiB/token` across 4 `O_DIRECT` lanes at **`761–789 MiB/s`** and hides 92% of flash latency behind ARMv8.0-A compute (`0.080 s/token` stall).
3. **Row-streamed embeddings (`--row-stream --row-stream-mb 16`):** Keeps the `273 MiB` `token_embd` table out of RAM (`0.8 MiB` resident).
4. **Sparse `mmap` for the `10.99 GiB` 20B engram table (`per_layer_token_embd`):** Left mapped with `MADV_RANDOM` (~`12–18` major page faults/token).
5. **Stock non-root RAM trim:** `scripts/s8-trim-ram.ps1` stops idle background apps (`am kill-all` + `am force-stop`), freeing `~2.33 GiB` RAM cleanly with no bootloader unlock or root needed.

## Live On-Device Demo Chat UI (Phone Browser + Real-Time Hardware Telemetry)

Run a standalone Obsidian Glass mobile chat interface directly on your Galaxy S8 (`bmoe-server` + offline `ui/` with self-hosted **Instrument Sans** & **DM Sans** fonts) showing live `tok/s` sparkline, `224 MiB/tok` UFS 2.1 flash streaming, 4 GB RAM gauge (`~1.77 / 3.6 GB`), and Compute-vs-Flash overlap while Qwen4-35B-A3B streams tokens in real time:

```powershell
# Start Qwen4-35B-A3B server on the S8 (port 8787) and auto-open in Chrome on the phone
.\scripts\start-demo-s8.ps1

# Stop the background server when done
.\scripts\start-demo-s8.ps1 -Stop
```

- **On the Galaxy S8:** Open `http://127.0.0.1:8787` (tap **Chrome menu → Add to Home screen** for a fullscreen PWA demo — works even after unplugging USB or turning on Airplane Mode!)
- **From any laptop/phone on the same Wi-Fi:** Open `http://<S8-IP>:8787`

## CLI Usage (Phone Connected via USB)

Everything is already compiled, deployed to `/data/local/tmp/bmoe`, and the `21.27 GB` model is on `/data/local/tmp/models/UD-IQ1_S/`.

```powershell
# Run a single CLI prompt immediately on the Galaxy S8
.\scripts\run-qwen4-s8.ps1 -SkipPush -Tokens 128 -Ctx 1024 -Prompt "Your prompt here"
```

### Rebuilding / Redeploying From Scratch

```powershell
# 1. Cross-compile bmoe-cli, bmoe-iobench, bmoe-membench for S8 (API 28, armv8-a)
.\scripts\build-s8-engine.ps1

# 2. Strip & deploy binaries to /data/local/tmp/bmoe
.\scripts\deploy-s8.ps1

# 3. Download Qwen4-35B-A3B UD-IQ1_S (21.27 GB, resumable aria2c)
.\scripts\download-model.ps1 -Quant UD-IQ1_S

# 4. Push model to S8 UFS 2.1, trim RAM, and run inference
.\scripts\run-qwen4-s8.ps1 -Tokens 128 -Ctx 1024
```
