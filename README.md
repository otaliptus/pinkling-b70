# pinkling-b70

Fast, local [`pi`](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) coding-agent inference on a **single 32 GB Intel Arc Pro B70** — running `Inkling-2-Mini` (`pi-adapted`) at **150–250 tok/s** with **~0.5s multi-turn latency** past **200K context**.

**[Engineering Report →](docs/REPORT.md)** · **[Full Benchmark Tables →](docs/BENCHMARKS.md)** · **[Raw Metrics JSON →](bench/results/b70_ablation_metrics.json)**

![Speed and Prefill vs Context on 1x Intel Arc Pro B70](docs/speed-vs-context.png)

---

## At a Glance (1× Arc Pro B70 32 GB)

| Context | Decode Speed (`pi` avg) | Cold Prefill | Multi-Turn TTFT | KV Cache Hit Rate |
| :--- | ---: | ---: | ---: | ---: |
| **16K** | **190 tok/s** *(251 peak)* | **2,095 tok/s** | **0.45 s** | **99 %** |
| **40K** | **174 tok/s** | **2,114 tok/s** | **0.66 s** | **99 %** |
| **100K** | **153 tok/s** | **1,899 tok/s** *(52 s cold)* | **0.80 s** | **99 %** |
| **150K** | **128 tok/s** | **1,624 tok/s** | **0.68 s** | **99 %** |
| **200K+** | **109 tok/s** | **1,481 tok/s** | **0.60 s** | **99 %** |

- **VRAM footprint:** **15.4 GiB** loaded in **13.6 seconds** — leaving ~16 GiB free for KV cache.
- **Max context on one card:** **672K tokens** (`688,128`) on `KV=q8`, or **367K tokens** (`375,808`) on bit-exact `KV=f16`.

---

## How It Fits & Why It's Fast

### 1. Mixed Q4 + Q8 Weights (14.4 GiB)
Only the routed MoE expert matrices use 4-bit quantization (`Q4_K` / `Q5_0` with an importance matrix). All 96 attention projections — with Hugging Face's [`Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) LoRA statically merged in FP32 — plus the 201K output head and loop controllers stay in **8-bit (`Q8_0`)**.

### 2. Lossless 6-Token `DSpark` Speculative Decoding (457 MB)
`Inkling-2-Mini` loops its middle 12 layers three times (**48 transformer passes per token**), making plain 1-token-at-a-time decoding launch-bound. A coupled `Q8_0` `DSpark` drafter with a dynamic 8,192-row GPU session-vocabulary head proposes **6 tokens per step** at **82–90 % acceptance** inside a captured SYCL command graph — verifying ~5–6 tokens in a single pass with **zero distribution loss**.

### 3. Battlemage XMX `INT8` Full-Attention KV (`KV=q8`)
Out of those 48 passes per token, 40 are short 1,024-token sliding windows (kept in exact `FP16`) and **8 are full-context attention**. Quantizing only those 8 full-attention KV rings to symmetric `INT8` and running online FlashDecoding on Xe2 `s8 × s8` XMX matrix engines cuts 100K attention time **2.45×** and nearly doubles max context (`367K → 672K`). Want zero KV quantization? Pass `KV=f16` for 100 % IEEE-754 bit-identical outputs.

### 4. Sub-Second Multi-Turn Tool Loops
In real 100-turn `pi` sessions, single-turn decode speed isn't enough if every tool turn stalls for 2+ seconds before emitting a token. Patch `0064` rewinds post-EOS speculative tokens so consecutive tool turns stay resident in GPU VRAM (`live` KV hits), switches DSpark's Layer-1 KV to ring-shared single-sync DMA, and replaces a `1.27 s` CPU special-token scan at 108K with `< 0.1 ms` incremental tokenization:

![Multi-turn TTFT vs Context](docs/ttft-vs-context.png)

---

## Quality & Benchmarks (`EFFORT=high`)

| Benchmark | Upstream / Baseline | `pinkling-b70` | Notes |
| :--- | ---: | ---: | :--- |
| **Terminal-Bench 4.1 (`tb41-sub10`, Harbor `pi`)** | `10.0 %` (`BF16` vLLM) | **10.0 %** (`1/10`) | Solves `embedding-drift-monitor` **2.3× faster** (`8.2m` vs `19m`); `0` errors across `513K` out tokens up to `224K` ctx |
| **100-Task Polyglot Coding & Science** | `64 / 100` (base `AD-Q4_K`) | **73 / 100** | C++20, Rust & science tasks (`+9` pts from `pi-adapted` merge) |
| **Multi-Turn Conversation (`24` turns)** | `23 / 24` (`KV=f16`) | **24 / 24 (100 %)** | Zero multi-turn drift on `KV=q8` at `256K` ctx |
| **Long-Context (`8K–64K`) + `206K` Needle** | `21 / 21` | **21 / 21 + PASS** | `206,648`-token 7 %-depth needle passed at `112.6 tok/s` |
| **18 Teacher-Forced Full-Vocab Logit Specs** | Reference (`0059`) | **18 / 18 exact** (`f16`) | `KV=f16` is 100 % byte-identical; `KV=q8` 100K KLD = `0.042` nats/tok |

---

## Quickstart

### 1. Build the B70 Runtime & `pi-adapted` GGUF

```bash
# Clones NextSYCL, applies patches 0054–0064, verifies tree hash, and builds AOT for BMG-G31:
./scripts/build-runtime-b70.sh ./runtime-b70

# Statically merges harness-hub/Inkling-2-Mini-pi-adapted in FP32 onto BF16 q/k/v + AD-Q4_K:
python3 ./scripts/build-pi-adapted-gguf.py \
  --ud-bf16 /path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --ad-template /path/to/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  --lora-dir /path/to/Inkling-2-Mini-pi-adapted \
  --out /path/to/Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf
```

*(Need to build the 32K-vocab DSpark drafter GGUF once? Run [`scripts/make-dspark-subvocab.py`](scripts/make-dspark-subvocab.py).)*

### 2. Start the Server

```bash
export RUNTIME=$PWD/runtime-b70
export TARGET=/path/to/Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf
export DRAFT=/path/to/dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf
export API_KEY_FILE=~/inference.key

./bin/pinkling serve --detach
./bin/pinkling status
```

### 3. Launch `pi`

```bash
# Runs `pi` in an isolated ~/.pinkling/agent profile (never touches your existing ~/.pi/agent config):
./bin/pinkling

# Optional: non-destructively add `pinkling/inkling-2-mini` into ~/.pi/agent/models.json:
./bin/pinkling install-user
```

---

## Configuration

| Variable | Default | What it controls |
| :--- | :--- | :--- |
| `KV` | `q8` | `q8` (`INT8` full-attention KV, up to `672K` ctx) or `f16` (100 % bit-exact `FP16` KV, up to `367K` ctx) |
| `CTX` | `262144` | Context window in tokens (`256K` default; up to `688128` on `KV=q8`) |
| `EFFORT` | `high` | Reasoning effort (`low`, `medium`, `high`, `max`) |
| `THINK_BUDGET` | *unset* | Optional token cap on `<\|content_thinking\|>` blocks (closes thought cleanly with zero KV invalidation) |
| `DRAFTS` / `DRAFT_PMIN` | `6` / `0.65` | Speculative draft count & confidence threshold |
| `PORT` / `BIND_HOST` | `18081` / `127.0.0.1` | Listen port & host bind IP (`DOCKER_NETWORK=pinkling-net` attaches sandbox networks like Harbor) |

---

## Repository Map

- [`bin/pinkling`](bin/pinkling) — Turnkey CLI (`serve`, `stop`, `status`, `install-user`, `bench`, and `pi` launcher)
- [`extensions/pinkling-ext.js`](extensions/pinkling-ext.js) — Lightweight `pi` extension for parallel read-only tool batching & `>24 KB` `bash` output truncation
- [`patches/`](patches/) — Full `NextSYCL` B70 kernel, drafter, KV, server & tokenizer patch stack (`0054–0059`, `0061–0064`)
- [`scripts/`](scripts/) — Reproducible runtime builder, FP32 LoRA GGUF merger, DSpark sub-vocab builder & Docker launcher
- [`bench/`](bench/) — Multi-turn TTFT/decode benchmark (`pi_speed_bench.py`) and raw JSON metrics
- [`docs/REPORT.md`](docs/REPORT.md) — Deep-dive engineering story: bottlenecks, kernel design, and failed A/B experiments
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete ablation tables, per-kernel GPU profiles, and Harbor Terminal-Bench 4.1 reproduction

## License

MIT — see [`LICENSE`](LICENSE).
