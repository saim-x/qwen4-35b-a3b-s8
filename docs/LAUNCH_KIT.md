# Launch Kit — Qwen4-35B-A3B on Galaxy S8

Everything here is prepared locally while both repositories remain **private**. Nothing has been published or posted yet. Work through the checklist in order when you are ready to go public.

---

## 1. Morning Go-Live Checklist (Order Matters)

1. **Flip Hugging Face model repo to Public**
   - Repo: `https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF`
   - Settings → **Make this model public** (or run `python -c "from huggingface_hub import HfApi; HfApi().update_repo_settings('saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF', private=False)"`).
   - Doing this first ensures every download link in `README.md` and the blog works immediately.

2. **Flip GitHub repo to Public & Upload Social Preview**
   - Repo: `https://github.com/saim-x/qwen4-35b-a3b-s8`
   - Description, homepage URL (`https://saim-x.github.io/qwen4-35b-a3b-s8/blog/`), all 12 discovery topics, and **GitHub Pages (`master` / root)** are already configured.
   - Settings → General → **Change repository visibility → Make public**.
   - Upload `assets/og-card.png` (`1200×630`) under **Settings → General → Social preview** so GitHub repo links render the dark graphite card on X, Discord, Slack, and LinkedIn.

3. **Verify Live Blog & Submit to Google Search Console**
   - **GitHub Pages (already enabled):** live at `https://saim-x.github.io/qwen4-35b-a3b-s8/blog/` (with root `/` redirect, `robots.txt`, and `sitemap.xml`).
   - **Optional Vercel mirror:** run `vercel --prod` from the repository root (`vercel.json` is already configured).
   - **Google Indexing (30 seconds):**
     - Open [Google Search Console](https://search.google.com/search-console), add URL prefix `https://saim-x.github.io/qwen4-35b-a3b-s8/`, submit `sitemap.xml`, and click **URL Inspection → Request Indexing** on `/blog/`.
   - **Optional cross-posts for search footprint:**
     - Paste `blog/post.md` into Dev.to, Hashnode, or Substack with the canonical URL set to `https://saim-x.github.io/qwen4-35b-a3b-s8/blog/`.

4. **Publish Social Posts (Stagger over 1–2 hours)**
   - Post the **X/Twitter thread** first (native video upload gets the highest reach).
   - Post **Show HN** (`news.ycombinator.com/submit`) linking straight to the hosted blog URL, then paste the maker comment immediately.
   - Post on **`r/LocalLLaMA`** uploading `assets/demo-s8-app.mp4` (or `E:\qwen4-s8\demo_s8_final_complete_raw.mp4` for 1080p) directly as a Reddit video post with the technical comment below.

---

## 2. X / Twitter Launch Thread

> **Media files ready on disk:**
> - Tweet 1 video (16s at 4× speed — best retention on X): `assets/demo-s8-app-4x.mp4` (58s uncut 1.0× original: `assets/demo-s8-app.mp4`)
> - Tweet 2 image: `assets/architecture.png`
> - Tweet 4 video (12s at 4× speed): `assets/demo-s8-cli-4x.mp4` (39s 1.0× real-time excerpt: `assets/demo-s8-cli.mp4`)
> - Tweet 5 link card: your hosted blog URL (uses `https://saim-x.github.io/qwen4-35b-a3b-s8/assets/og-card.png` automatically)

### Tweet 1 (Attach `demo-s8-app-4x.mp4`)
I got Alibaba's Qwen4-35B-A3B (56.4B stored params, 21.04 GB on disk) running 100% offline in Airplane Mode on a stock, unrooted 2017 Samsung Galaxy S8 with 4 GB RAM.

2.11 tok/s live in the Android app, up to 3.87 tok/s in CLI, 0 MiB process swap. Real screen recording from the phone (4x speed):

### Tweet 2 (Attach `architecture.png`)
The Galaxy S8 has 3.59 GiB of usable RAM, an ARMv8.0-A Exynos 8895 (no dotprod or fp16), Linux 4.4 (no io_uring), and a Mali-G71 GPU with no OpenCL subgroups.

To fit 21.04 GB (19.59 GiB) inside ~2.4 GiB of free RAM, we split weights by access frequency and cut expert stream reads 19.3x (k=6) to 28.6x (k=4).

### Tweet 3
Six low-level fixes took decode from 1.05 tok/s to 1.48–1.97 tok/s (full 8 experts) and 3.44–3.87 tok/s (6 / 4 experts):
- Converted 489 dense matrices to Q4_0/Q8_0 (S8-Turbo), trimming shard 1 by 224.5 MiB
- Hand-wrote ARMv8.0-A 4x8 NEON repacking: hit 10.21 GiB/s (97.3% of the 10.5 GiB/s DRAM cap)
- Fused 30 DeltaNet layers into one pass (4x less state traffic)
- Zero-dep Mali-G71 OpenCL via dlopen: 17.41 GiB/s on output.weight (1.70x faster on that projection, +3.2% end-to-end)
- Pinned big/little barriers on Exynos M2 + A53
- Added a 600–800 MiB hot-expert cache + lossy 0.15 substitution -> 74–88% cache hits

### Tweet 4 (Attach `demo-s8-cli-4x.mp4`)
CLI excerpt off the S8 (`BMOE_MALI=1`, shown at 4x speed, 1.0x version in repo):
- 2.325 tok/s on this run (raw 4-case benchmark logs also committed)
- 83.9% overall cache hit rate
- 6.76 MiB/tok expert stream read
- 0.000 MiB process VmSwap, 1.14 GiB RAM still free

In 6-expert Quality mode (--ppl-step 2.62 on 113-tok smoke check) it passes the $1.10 bat-and-ball check ($0.05).

### Tweet 5
We also documented every dead end that did not work:
- Full-graph Mali-G71 OpenCL + DFlash Q4_0 drafting hit 73% acceptance, but ION buffers + missing CPU expert substitution dropped it to 0.81–1.15 tok/s
- Q2_K dense weights broke reasoning ($0.10)
- clImportMemoryARM ran 15x slower than ALLOC_HOST_PTR

Code, 16.5 KB Android APK, Hugging Face weights, and full write-up:
GitHub: https://github.com/saim-x/qwen4-35b-a3b-s8
Blog: https://saim-x.github.io/qwen4-35b-a3b-s8/blog/
Weights: https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF

---

## 3. Hacker News (`Show HN`)

**Title:**
`Show HN: Running a 56B-Parameter Qwen4 MoE on a 2017 Galaxy S8 (4 GB RAM, No Root)`

**URL:**
`https://saim-x.github.io/qwen4-35b-a3b-s8/blog/`

**Top Comment (post right after submitting):**
Hi HN — I wanted to see how far a spare, unrooted 2017 Galaxy S8 (SM-G950F, Exynos 8895, Mali-G71 MP20, 3.59 GiB usable RAM, Linux 4.4) could be pushed on Alibaba's Qwen4-35B-A3B (35B MoE + 20B per-layer engram table, 21 GB on disk in UD-IQ1_S).

Starting from Helldez's BigMoeOnEdge O_DIRECT streaming runtime, the phone started at 1.05 tok/s with 224 MiB/tok of UFS reads. Profiling showed 91% of decode time was CPU compute and DRAM bandwidth rather than storage.

The main changes that worked:
- `make-s8-turbo-gguf.py`: re-quantized 489 dense matrices across `blk.0..40` (F32 routers, software-emulated BF16 tables, Q8_0 hyper-connections) to Q4_0/Q8_0, trimming shard 1 by 224.5 MiB while leaving all 123 routed expert tensors (7.31 GiB) untouched.
- ARMv8.0-A `!DOTPROD` 4x8 NEON repacking across 995 MiB of dense weights: reached 10.21 GiB/s on `output.weight` (97.3% of the Exynos M2's 10.5 GiB/s memory ceiling).
- Single-pass fused NEON `GATED_DELTA_NET` across 30 recurrent layers (480 -> 120 MiB/tok state traffic).
- Self-contained Mali-G71 OpenCL backend via `dlopen("/vendor/lib64/libOpenCL.so")` using `arm_dot_acc` with zero subgroup dependency: 15.31 ms (17.41 GiB/s) on `output.weight` (1.70x faster on that projection, +3.2% end-to-end on tested k=6 runs).
- Persistent Exynos M2/A53 threadpool with two-tier barriers + 600–800 MiB hot-expert cache (lossy `--expert-substitute 0.15`), cutting expert stream reads 19.3x (k=6) to 28.6x (k=4) with 0.000 MiB process `VmSwap`.

Final measured results on stock Android 9 (Airplane Mode, raw logs committed in `benchmarks/s8-v3-raw-logs.txt`):
- Full 8-expert routing on S8-Turbo (`k=8, sub=0`): 1.476–1.968 tok/s (`--ppl-step 2.24` on 113-tok smoke check)
- Quality CLI (`k=6, c=800`): 2.35–3.441 tok/s (`--ppl-step 2.62`)
- Turbo CLI (`k=4, c=800`): 2.54–3.874 tok/s (`--ppl-step 3.42`)
- Live 16.5 KiB Android WebView shell with hardware telemetry: 2.11 tok/s recorded (up to 3.0 tok/s cool), 0 MiB process `VmSwap`.

The write-up also covers what failed — including a full-graph Mali OpenCL + DFlash Q4_0 speculative decoding branch that reached 61–73% draft acceptance but lost on 4 GB RAM due to unswappable ION buffers and 12% GPU expert cache hit rates.

Code: https://github.com/saim-x/qwen4-35b-a3b-s8
Pre-converted weights: https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF

Happy to answer questions on Exynos 8895, Mali-G71 OpenCL quirks, or MoE flash streaming.

---

## 4. Reddit (`r/LocalLLaMA`)

**Title:**
`Running Qwen4-35B-A3B (56.4B stored, 21.04 GB) offline on a stock 2017 Galaxy S8 (4 GB RAM, no root) — 2.11 tok/s live app, up to 3.87 tok/s CLI`

**Post type:** Upload `assets/demo-s8-app-4x.mp4` (16s, 4x speed badge — best watch completion on Reddit) as a native video post, and link `assets/demo-s8-app.mp4` (58s 1.0x uncut) in the comment:

Tested on a spare, unrooted retail Galaxy S8 (`SM-G950F`, Exynos 8895, Mali-G71 MP20, 3.59 GiB usable RAM, official Android 9) in Airplane Mode.

### Numbers (Measured on Device, 0.000 MiB Process `VmSwap`)
| Mode | Decode | Prefill | Expert Read/tok | Overall Cache Hit | `--ppl-step` (113 tok) | Bat & Ball (`$0.05`) |
|---|---:|---:|---:|---:|---:|---|
| **v3.0 Turbo CLI** (`k=4, c=800, sub=0.15, Mali`) | **2.54–3.874 tok/s** | 4.3 tok/s | **5.58–5.88 MiB** | 80.5–81.5% | 3.42 | Pass |
| **v3.0 Quality CLI** (`k=6, c=800, sub=0.15, Mali`) | **2.35–3.441 tok/s** | 3.4 tok/s | 8.71–9.58 MiB | 74.5–81.5% | **2.62** | Pass |
| **v3.0 Live Android APK** (`t=4 M2, c=350, Mali`) | **2.11–3.0 tok/s** | 3.8 tok/s | 6.8–16 MiB | 72–88% | 2.62 | Pass |
| **v3.0 Full Routing** (`k=8, c=800, sub=0, Mali`) | 1.476–1.968 tok/s | 2.9 tok/s | 77.55–77.74 MiB | 56.8–57.2% | **2.24** | Pass |
| **v1.0 Baseline** (`UD-IQ1_S, k=8, c=0`) | 1.052 tok/s | 2.1 tok/s | 224.0 MiB | 0% | 2.24 | Pass |

### What Actually Moved the Needle
1. **S8-Turbo re-quantization** of 489 dense matrices to `Q4_0`/`Q8_0` (`-224.5 MiB` shard 1 file size, all 123 routed expert tensors untouched).
2. **ARMv8.0-A `!DOTPROD` 4x8 NEON repacking** (`995 MiB` dense weights): hit `10.21 GiB/s` on `output.weight` (`97.3%` of Exynos M2's `10.5 GiB/s` DRAM cap).
3. **Zero-dep Mali-G71 OpenCL `arm_dot_acc` backend** via runtime `dlopen`: `15.31 ms` (`17.41 GiB/s`) on `output.weight` (`1.70x` faster on that projection, `+3.2%` end-to-end on tested `k=6` runs).
4. **Fused single-pass NEON `GATED_DELTA_NET`** across 30 recurrent layers (`480 -> 120 MiB/tok`).
5. **Exynos big.LITTLE two-tier threadpool barriers** + `600–800 MiB` hot-expert cache (lossy `--expert-substitute 0.15`), cutting expert stream reads `19.3x` (`k=6`) to `28.6x` (`k=4`).

### Honest Dead Ends
- Full-graph Mali-G71 OpenCL + `DFlash Q4_0` speculative decoding worked (61–73% draft acceptance, 2.8–3.05 tok/verify with `--chatml`), but unswappable Mali ION buffers + missing CPU expert substitution dropped cache hit rate to 12% (`142 MiB/tok` flash reads -> `0.81–1.15 tok/s`) and risked ION deadlocks on 4 GB RAM.
- `Q2_K` dense weights broke reasoning (`$0.10` instead of `$0.05`, `--ppl-step 4.75`).

- **GitHub (scripts, engine patches, 16.5 KB APK):** https://github.com/saim-x/qwen4-35b-a3b-s8
- **Full engineering blog (with uncut CLI + app recordings):** https://saim-x.github.io/qwen4-35b-a3b-s8/blog/
- **Pre-converted S8-Turbo shard 1 + DFlash Q4_0 on HF:** https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF
