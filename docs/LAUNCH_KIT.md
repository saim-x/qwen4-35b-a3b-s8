# Launch Kit — Qwen4-35B-A3B on Galaxy S8

Everything here is prepared locally while both repositories remain **private**. Nothing has been published or posted yet. Work through the checklist in order when you are ready to go public.

---

## 1. Morning Go-Live Checklist (Order Matters)

1. **Flip Hugging Face model repo to Public**
   - Repo: `https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF`
   - Settings → **Make this model public** (or run `python -c "from huggingface_hub import HfApi; HfApi().update_repo_settings('saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF', private=False)"`).
   - Doing this first ensures every download link in `README.md` and the blog works immediately.

2. **Flip GitHub repo to Public & Set Discovery Metadata**
   - Repo: `https://github.com/saim-x/qwen4-35b-a3b-s8`
   - Settings → General → **Change repository visibility → Make public**.
   - Upload `assets/og-card.png` (`1200×630`) under **Settings → General → Social preview** so GitHub links render the custom dark Obsidian preview card on X, Discord, Slack, and LinkedIn.
   - Apply the short description, website URL, and topics via `gh`:

```powershell
gh repo edit saim-x/qwen4-35b-a3b-s8 `
  --description "Running Alibaba's 56.4B Qwen4-35B-A3B MoE offline on a stock 2017 Galaxy S8 (4 GB RAM, no root) at up to 3.87 tok/s with 0 MiB swap." `
  --homepage "https://saim-x.github.io/qwen4-35b-a3b-s8/blog/" `
  --add-topic "qwen4,mixture-of-experts,edge-ai,android,llama-cpp,opencl,mali-gpu,exynos,local-llm,galaxy-s8,gguf,on-device-ai"
```

3. **Publish the Blog & Submit to Google Search**
   - **Option A — GitHub Pages (zero extra accounts, matches current canonical/sitemap URLs):**
     - GitHub repo → **Settings → Pages → Source: Deploy from a branch → `master` / `/ (root)` → Save**.
     - Blog goes live at `https://saim-x.github.io/qwen4-35b-a3b-s8/blog/` within ~60 seconds.
   - **Option B — Vercel (faster CDN, clean custom domain option):**
     - Run `vercel --prod` from the repository root (`vercel.json` automatically redirects `/` to `/blog/` and wires `/robots.txt` and `/sitemap.xml`).
     - If you attach a custom domain, update `canonical` in `blog/index.html`, `blog/robots.txt`, and `blog/sitemap.xml` to match your domain.
   - **Google Indexing (30 seconds):**
     - Open [Google Search Console](https://search.google.com/search-console), add your blog URL prefix, paste `sitemap.xml`, and click **URL Inspection → Request Indexing** on `/blog/`.
   - **Optional cross-posts for extra search footprint:**
     - Paste `blog/post.md` into Dev.to, Hashnode, or Substack with the canonical URL pointing back to your hosted `/blog/` page so Google attributes search rank to your site.

4. **Publish Social Posts (Stagger over 1–2 hours)**
   - Post the **X/Twitter thread** first (native video upload gets the highest reach).
   - Post **Show HN** (`news.ycombinator.com/submit`) linking straight to the hosted blog URL, then paste the maker comment immediately.
   - Post on **`r/LocalLLaMA`** uploading `assets/demo-s8-app.mp4` (or `E:\qwen4-s8\demo_s8_final_complete_raw.mp4` for 1080p) directly as a Reddit video post with the technical comment below.

---

## 2. X / Twitter Launch Thread

> **Media files ready on disk:**
> - Tweet 1 video: `assets/demo-s8-app.mp4` (or full 1080×2220 master at `E:\qwen4-s8\demo_s8_final_complete_raw.mp4`)
> - Tweet 2 image: `assets/architecture.png`
> - Tweet 4 video: `assets/demo-s8-cli.mp4`
> - Tweet 5 link card: your hosted blog URL (uses `assets/og-card.png` automatically)

### Tweet 1 (Attach `demo-s8-app.mp4`)
I got Alibaba's Qwen4-35B-A3B (56.4B total params, 21 GB on disk) running 100% offline in Airplane Mode on a stock, unrooted 2017 Samsung Galaxy S8 with 4 GB RAM.

Up to 3.87 tok/s. 0 MiB swap. Real-time, uncut screen recording from the phone:

### Tweet 2 (Attach `architecture.png`)
The Galaxy S8 has 3.59 GiB of usable RAM, an ARMv8.0-A Exynos 8895 (no dotprod or fp16), Linux 4.4 (no io_uring), and a Mali-G71 GPU with no OpenCL subgroups.

To fit 21 GB inside ~2.4 GiB of free RAM with zero swap, we split weights by access frequency and cut flash reads 28x (168 -> 5.88 MiB/tok).

### Tweet 3
Six low-level fixes moved decode from 1.05 tok/s to 3.87 tok/s:
- Converted 489 dense tensors to Q4_0/Q8_0 (S8-Turbo), saving 222 MiB RAM
- Hand-wrote ARMv8.0-A 4x8 NEON repacking: hit 10.46 GiB/s (99.6% of DRAM ceiling)
- Fused 30 DeltaNet layers into one pass (4x less state traffic)
- Wrote a zero-dep Mali-G71 OpenCL backend via dlopen: 17.41 GiB/s on output.weight (1.70x faster than 4x big CPU cores)
- Pinned big/little barriers on Exynos M2 + A53
- Added a 600–800 MiB hot-expert cache + 0.15 substitution -> 74–88% cache hits

### Tweet 4 (Attach `demo-s8-cli.mp4`)
Raw 1.0x real-time CLI capture off the S8 (`BMOE_MALI=1`):
- 83.9% expert cache hit rate
- 6.76 MiB/tok UFS 2.1 read
- 0.000 MiB zRAM swap
- 1.14 GiB RAM still free

In Quality mode (6 experts, --ppl-step 2.62) it still hits 3.44 tok/s and solves the $1.10 bat-and-ball trap ($0.05) cleanly.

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
- `make-s8-turbo-gguf.py`: re-quantized 489 dense matrices (F32 routers, software-emulated BF16 tables, Q8_0 hyper-connections) to Q4_0/Q8_0, freeing 222 MiB RAM without touching the 7.85 GiB of experts.
- ARMv8.0-A `!DOTPROD` 4x8 NEON repacking across 995 MiB of dense weights: reached 10.46 GiB/s on `output.weight` (99.6% of the Exynos M2's 10.5 GiB/s memory ceiling).
- Single-pass fused NEON `GATED_DELTA_NET` across 30 recurrent layers (480 -> 120 MiB/tok state traffic).
- Self-contained Mali-G71 OpenCL backend via `dlopen("/vendor/lib64/libOpenCL.so")` using `arm_dot_acc` with zero subgroup dependency: 15.31 ms (17.41 GiB/s) on `output.weight`, 1.70x faster than 4x Exynos M2 cores.
- Persistent Exynos M2/A53 threadpool with two-tier barriers + 600–800 MiB hot-expert cache (`--expert-substitute 0.15`), dropping flash reads 28x to 5.88 MiB/tok with 0 MiB swap.

Final measured results on stock Android 9 (Airplane Mode):
- Turbo CLI (`k=4, c=800`): 3.874 tok/s (`--ppl-step 3.42`, passes bat-and-ball `$0.05`)
- Quality CLI (`k=6, c=800`): 3.441 tok/s (`--ppl-step 2.62`, passes bat-and-ball `$0.05`)
- Lossless Exact (`k=8, sub=0`): 1.476 tok/s (`--ppl-step 2.24`)
- Live 16.5 KB Android APK with hardware telemetry overlay: 1.59–3.0 tok/s, 0 MiB swap.

The write-up also covers what failed — including a full-graph Mali OpenCL + DFlash Q4_0 speculative decoding branch that reached 61–73% draft acceptance but lost on 4 GB RAM due to unswappable ION buffers and 12% GPU expert cache hit rates.

Code: https://github.com/saim-x/qwen4-35b-a3b-s8
Pre-converted weights: https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF

Happy to answer questions on Exynos 8895, Mali-G71 OpenCL quirks, or MoE flash streaming.

---

## 4. Reddit (`r/LocalLLaMA`)

**Title:**
`Running Qwen4-35B-A3B (56.4B total, 21 GB) offline on a stock 2017 Galaxy S8 (4 GB RAM, no root) at 3.87 tok/s with 0 MiB swap`

**Post type:** Upload `assets/demo-s8-app.mp4` (or `E:\qwen4-s8\demo_s8_final_complete_raw.mp4`) as a native video post, then add this text in the body / first comment:

Tested on a spare, unrooted retail Galaxy S8 (`SM-G950F`, Exynos 8895, Mali-G71 MP20, 3.59 GiB usable RAM, official Android 9) in Airplane Mode.

### Numbers (Measured on Device, 0 MiB Swap)
| Mode | Decode | Prefill | Flash Read/tok | Cache Hit | `--ppl-step` | Bat & Ball (`$0.05`) |
|---|---:|---:|---:|---:|---:|---|
| **v3.0 Turbo CLI** (`k=4, c=800, sub=0.15, Mali`) | **3.874 tok/s** | 4.3 tok/s | **5.88 MiB** | 80.5% | 3.42 | Pass |
| **v3.0 Quality CLI** (`k=6, c=800, sub=0.15, Mali`) | **3.441 tok/s** | 3.4 tok/s | 8.71 MiB | 74.5% | **2.62** | Pass |
| **v3.0 Live Android APK** (`t=4 M2, c=350, Mali`) | **1.59–3.0 tok/s** | 3.0 tok/s | 6.8–16 MiB | 72–88% | 2.62 | Pass |
| **v3.0 Lossless Exact** (`k=8, c=800, sub=0, Mali`) | 1.476 tok/s | 2.9 tok/s | 77.74 MiB | 56.8% | **2.24** | Pass |
| **v1.0 Baseline** (`UD-IQ1_S, k=8, c=0`) | 1.052 tok/s | 2.1 tok/s | 224.0 MiB | 0% | 2.24 | Pass |

### What Actually Moved the Needle
1. **S8-Turbo re-quantization** of 489 dense matrices to `Q4_0`/`Q8_0` (`-222 MiB` RAM, experts untouched).
2. **ARMv8.0-A `!DOTPROD` 4x8 NEON repacking** (`995 MiB` dense weights): hit `10.46 GiB/s` on `output.weight` (`99.6%` of Exynos M2's `10.5 GiB/s` DRAM cap).
3. **Zero-dep Mali-G71 OpenCL `arm_dot_acc` backend** via runtime `dlopen`: `15.31 ms` (`17.41 GiB/s`) on `output.weight`, `1.70x` faster than 4x big CPU cores.
4. **Fused single-pass NEON `GATED_DELTA_NET`** across 30 recurrent layers (`480 -> 120 MiB/tok`).
5. **Exynos big.LITTLE two-tier threadpool barriers** + `600–800 MiB` hot-expert cache (`--expert-substitute 0.15`), cutting UFS 2.1 reads `28x`.

### Honest Dead Ends
- Full-graph Mali-G71 OpenCL + `DFlash Q4_0` speculative decoding worked (61–73% draft acceptance, 2.8–3.05 tok/verify with `--chatml`), but unswappable Mali ION buffers + missing CPU expert substitution dropped cache hit rate to 12% (`142 MiB/tok` flash reads -> `0.81–1.15 tok/s`) and risked ION deadlocks on 4 GB RAM.
- `Q2_K` dense weights broke reasoning (`$0.10` instead of `$0.05`, `--ppl-step 4.75`).

- **GitHub (scripts, engine patches, 16.5 KB APK):** https://github.com/saim-x/qwen4-35b-a3b-s8
- **Full engineering blog (with uncut CLI + app recordings):** https://saim-x.github.io/qwen4-35b-a3b-s8/blog/
- **Pre-converted S8-Turbo shard 1 + DFlash Q4_0 on HF:** https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF
