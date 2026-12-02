# `pinkling-b70`

Empirical single-GPU [`pi`](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) inference stack for **1x Intel Arc Pro B70 (32 GB, BMG-G31)**: `Inkling-2-Mini` (`harness-hub/Inkling-2-Mini-pi-adapted` merged onto `UD-Q8_K_XL` BF16 + `AD-Q4_K`), coupled INT8 `DSpark` speculative decoding (`6` proposals, `p_min = 0.65`, dynamic `8,192`-row GPU OOV head), patched `NextSYCL` (`0054–0059`, `0061–0064`), symmetric INT8 full-attention KV (`256K–672K` context), and a KV-cache-stable `pi` extension.

- Machine-readable empirical tables: [`bench/results/b70_ablation_metrics.json`](bench/results/b70_ablation_metrics.json)
- Full ablation & kernel report: [`docs/REPORT.md`](docs/REPORT.md)

![Speed and Prefill vs Context on 1x Intel Arc Pro B70](docs/speed-vs-context.png)

---

## 1. Multi-Turn `pi` Tool-Loop Benchmark (`1x Arc Pro B70 32 GB`)

Protocol (`bench/pi_speed_bench.py`): OpenAI `/v1/chat/completions` (`stream: true`), `pi` 4-tool schema (`read`, `bash`, `edit`, `write`), `reasoning_effort = "high"` (`0.9`), `temperature = 1.0`, `seed = 1`, `anchor` prefill followed by `3` consecutive tool-call/result turns per context depth.

| Depth (`prompt_tokens`) | Baseline `0063` (`KV=f16`, `128K`)<br>Mean TTFT / Wall / Decode / Source | `0064` (`KV=f16`, `128K`)<br>Mean TTFT / Med Wall / Med Decode / Source | **`0064` (`KV=q8`, `256K`)**<br>**Mean TTFT / Wall / Decode / Source** | Net Delta (`0063 f16` $\to$ `0064 q8`) |
|---|---:|---:|---:|---|
| **`8K`** (`9,636`) | `0.577 s` / `1.09 s` / `176.8 tok/s` (`2/3 live`) | `0.453 s` / `1.07 s` / `149.4 tok/s` (`3/3 live`) | **`0.450 s` / `1.63 s` / `136.9 tok/s` (`3/3 live`)** | **`-22.0 %` TTFT**, `1` ckpt/turn |
| **`40K`** (`41,638`) | `1.161 s` / `2.01 s` / `125.9 tok/s` (`0/3 live`) | `0.503 s` / `1.77 s` / `124.2 tok/s` (`3/3 live`) | **`0.663 s` / `1.06 s` / `174.3 tok/s` (`3/3 live`)** | **`-42.9 %` TTFT, `-47.3 %` Wall, `+38.4 %` tok/s** |
| **`80K`** (`82,291`) | `1.630 s` / `2.41 s` / `116.2 tok/s` (`2/3 live`) | `0.803 s` / `1.21 s` / `109.2 tok/s` (`2/3 live`) | **`0.667 s` / `1.23 s` / `147.2 tok/s` (`2/3 live`)** | **`-59.1 %` TTFT, `-49.0 %` Wall, `+26.7 %` tok/s** |
| **`108K`** (`109,273`) | `2.271 s` / `2.85 s` / `125.3 tok/s` (`2/3 live`) | `0.725 s` / `1.75 s` / `107.8 tok/s` (`3/3 live`) | **`0.796 s` / `1.10 s` / `153.2 tok/s` (`3/3 live`)** | **`-64.9 %` TTFT, `-61.4 %` Wall, `+22.3 %` tok/s** |
| **`150K`** (`153,320`) | *(exceeds `131,072` cap)* | *(exceeds `131,072` cap)* | **`0.681 s` / `3.07 s` / `103.5 tok/s` (`3/3 live`)** | **`>128K` enabled (`82.1 %` draft acc)** |

### Live `pi -p --mode json` End-to-End CLI Benchmark (`n = 3` runs/config)

| Configuration | Wall Time (`s`) | Assistant Turns | Parallel Multi-Tool Turns | Live GPU KV Hits |
|---|---:|---:|---:|---:|
| Stock `pi` (`role: "developer"` dropped by `0063`) | `39.75 s` | `15` | `8` (`3,082` out tok) | `14/14` |
| `0063` + `supportsDeveloperRole: false` (`KV=f16`) | `31.64 s` | `13` | `8` (`2,350` out tok) | `10/12` |
| `0064` (`KV=q8`, `256K`), without `pinkling-ext.js` | `29.74 s` mean (`26.12, 31.02, 32.09`) | `11.3` | `0, 7, 7` | `31/31` (`100 %`) |
| **`0064` (`KV=q8`, `256K`) + `pinkling-ext.js`** | **`25.72 s` mean (`27.34, 24.72, 25.11`; med `25.11 s`)** | **`9.7`** | **`4, 6, 5`** | **`26/26` (`100 %`)** |

---

## 2. Kernel, Context Ceiling & Graded Accuracy Summary

### 100K Per-Token GPU Time (`NS_INK2_PROFILE=gpu`, `192 - 64` steady-state tokens)

| Target KV Mode | Full Attn + Merge (`µs/tok`) | MoE `gu` + `down+conv` (`µs/tok`) | Dense `mv` + Controllers + Drafter (`µs/tok`) | Total GPU (`µs/tok`) | Combined Target+DSpark KV (`KiB/tok`) | Binary-Searched Max Context (`1x 32 GB B70`) |
|---|---:|---:|---:|---:|---:|---:|
| **`KV=f16` (bit-exact)** | `3,703 + 500 = 4,203 µs` (`43.3 %`) | `1,857 + 1,078 = 2,935 µs` | `2,562 µs` | `9,700 µs` | `34.0625 KiB/tok` | **`375,808` (`367K`)** (`418,816` w/o DSpark) |
| **`KV=q8` (XMX `s8` + SLM)** | **`1,609 + 109 = 1,718 µs` (`24.0 %`)** | **`1,828 + 1,055 = 2,883 µs`** | **`2,571 µs`** | **`7,172 µs` (`-26.1 %`)** | **`18.5625 KiB/tok`** | **`688,128` (`672K`)** (`733,184` w/o DSpark) |

### Exactness & Graded Suites

| Suite | `KV=f16` (`0064`) | `KV=q8` (`0064`, `CTX=262144`) |
|---|---|---|
| **18 teacher-forced full-vocab `--score` specs (`900`–`100K`)** | **`18/18` byte-identical** to `0059`/`0061` | `100k:7` KLD = **`0.0416` nats/tok** (`90.1 %` top-1) |
| **14-turn served chat hash replay** | **`14/14` SHA-256 exact** @ `114.51 tok/s` | **`14/14` turns** @ `115.69 tok/s` (`355.8 tok/s` prefill) |
| **100-task polyglot coding + reasoning (`EFFORT=high`)** | — | **`73 / 100` @ `114.0 tok/s`** (vs `64 / 100` unadapted `AD-Q4_K`) |
| **39-task graded suite (`EFFORT=high`, `temp=1.0`)** | **`38 / 39` (`97.4 %`)** @ `122.6 tok/s` | **`35 / 39` (`15/16` code)** @ **`133.9 tok/s`** |
| **Multi-turn `convo` (`8` convos, `24` checked turns)** | `23 / 24` (`95.8 %`) | **`24 / 24` (`100.0 %`)** |
| **Long-context suite (`8K`, `32K`, `64K` — `21` items)** | **`21 / 21`** (`93.7–160.4 tok/s`) | **`21 / 21`** (`101.7–175.4 tok/s`) |
| **`103K` & `206.6K` 7%-depth needle retrieval (`temp=0`)** | `103K` PASS @ `108.0 tok/s` | **`103K` PASS @ `138.4 tok/s` · `206.6K` PASS @ `112.6` client / `101.6` engine `tok/s`** |
| **Terminal-Bench 4.1 (`tb41-sub10`, Harbor `0.27.0` `--agent pi`)** | — | **`1 / 10` (`10.0 %`)** in **`1h 49m 24s`** (`315` turns, `513.4K` out tok @ **`132.8 tok/s` pooled / `150.3` med**, `0.50 s` med TTFT up to **`224.4K` ctx**, `99.4 %` KV reuse) — matches upstream `10.0 %` (`2h`) & beats `6.7 %` (`256K`) |

---

## 3. Root Causes Addressed in Patch `0064` + `pinkling`

1. **`role: "developer"` system-prompt drop (`crates/tok/src/lib.rs` + `models.json`):** `@earendil-works/pi-ai` emits `role: "developer"` when `reasoning: true` unless `compat.supportsDeveloperRole: false`. Stock `inkling_chat` matched only `"system"` and hit `_ => continue`, discarding `pi`'s `786`-token tool/system prompt. Fixed on both server and client.
2. **`211 MB`/turn un-shared DSpark INT8 Layer-1 KV DMA (`dspark.rs`, `crates/core`):** Replaced flat `BufferImage::Bytes` copies on `dl.win == 0 && use_i8` with `Arc<Vec<u8>>` ring-shared `save_ring`/`restore_ring`, `dirty_end` resident skipping (`0` bytes copied on resident hits), and `DevBuf::read_queued`/`write_queued` single-sync Level Zero DMA (`dspark-v2`).
3. **Post-EOS speculative draft tokens breaking `sl.live` (`glue/serve/src/serve.rs`):** Rewound post-EOS accepted draft tokens via `Engine::trim_session`, restricted intermediate `<|message_model|>` checkpoints to open tails (`<= 16` tokens, cutting checkpoints/turn `2 -> 1`), and enabled `TCP_NODELAY`.
4. **`1,270 ms/turn` `O(markers * specials * len)` CPU prompt tokenization at `108K` (`crates/tok`, `serve.rs`):** Pruned inactive specials once per call + tracked monotonic per-special match offsets + added special-boundary `Tokenizer::encode_extending` (`Server::tok_cache`), reducing `108K` incremental prompt tokenization to **`< 0.1 ms/turn`**.
5. **Zero-invalidation `ThinkCap::Ink` (`think_budget` / `NS_THINK_BUDGET`):** Caps `<|content_thinking|>` tokens by forcing `<|end_message|>` at budget exhaustion without mutating the system prompt prefix.
6. **KV-cache-stable `extensions/pinkling-ext.js`:** Static `before_agent_start` rules for 2–4 parallel read-only tool calls per turn + native `read`/`edit`/`write` usage, plus `>24 KB` line-snapped `8 KB` head + `14 KB` tail `bash` output truncation.

---

## 4. Build, Serve & Reproduce

### 1. Build Patched `NextSYCL` Runtime & `pi-adapted` GGUF

```bash
# Clones maxfridbe/nextsycl @ e3f1fd89, applies patches 0054..0064, verifies tree 8acdce12..., builds AOT bmg-g31
./scripts/build-runtime-b70.sh ./runtime-b70

# Exact FP32 LoRA merge: UD-Q8_K_XL BF16 attn_{q,k,v} + AD-Q4_K attn_output (max rel Frobenius err = 0.00617)
python3 ./scripts/build-pi-adapted-gguf.py \
  --ud-bf16 /path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --ad-template /path/to/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  --lora-dir /path/to/Inkling-2-Mini-pi-adapted \
  --out /path/to/Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf
```

*(To build the 32,768-row DSpark sub-vocab drafter GGUF once from upstream DSpark + target GGUF, see [`scripts/make-dspark-subvocab.py`](scripts/make-dspark-subvocab.py).)*

### 2. Launch Server & Run Benchmarks / `pi`

```bash
export RUNTIME=$PWD/runtime-b70
export TARGET=/path/to/Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf
export DRAFT=/path/to/dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf
export API_KEY_FILE=~/inference.key

./bin/pinkling serve --detach
./bin/pinkling status

# Reproduce multi-turn TTFT, decode tok/s, developer-role & parallel-tool checks:
./bin/pinkling bench --developer-probe --multi-tool-check --depths 8,40,80,108,150 --out ./bench/results/run.json

# Run interactive or non-interactive `pi` with isolated ~/.pinkling/agent config:
./bin/pinkling
```

---

## 5. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `KV` | `q8` | `q8` (`18.56 KiB/tok`, up to `688,128` ctx) or `f16` (bit-exact FP16 KV, up to `375,808` ctx) |
| `CTX` | `262144` | Session context window in tokens |
| `EFFORT` | `high` | Reasoning effort (`low`=0.2, `medium`=0.7, `high`=0.9, `max`=0.99) |
| `DRAFTS` / `DRAFT_PMIN` | `6` / `0.65` | Empirically optimal DSpark speculative proposal count & confidence gate on B70 |
| `THINK_BUDGET` | *(unset)* | Optional cap on `<\|content_thinking\|>` tokens (`ThinkCap::Ink`; also per-request `"think_budget"`) |
| `PORT` / `BIND_HOST` | `18081` / `127.0.0.1` | Host listen port & bind address (`172.17.0.1` when serving local Docker benchmark sandboxes) |

## Repository Layout

- [`bin/pinkling`](bin/pinkling) — CLI wrapper (`serve`, `stop`, `status`, `install-user`, `bench`, and `pi` pass-through)
- [`extensions/pinkling-ext.js`](extensions/pinkling-ext.js) — Static parallel-tool prompt guidelines + `>24 KB` line-snapped `bash` truncator
- [`config/`](config/) — Reference `models.template.json` and `settings.json` (`keepRecentTokens: 65536`)
- [`scripts/`](scripts/) — `build-runtime-b70.sh`, `build-pi-adapted-gguf.py`, `make-dspark-subvocab.py`, `serve-b70.sh`
- [`bench/`](bench/) — `pi_speed_bench.py` + [`bench/results/b70_ablation_metrics.json`](bench/results/b70_ablation_metrics.json)
- [`patches/`](patches/) — `NextSYCL` B70 Inkling + DSpark patch stack (`0054`–`0059`, `0061`–`0064`)
- [`docs/REPORT.md`](docs/REPORT.md) — Detailed kernel, server, tokenizer, and negative-A/B engineering report

## License

MIT, see [`LICENSE`](LICENSE).
