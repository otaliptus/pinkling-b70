# `pinkling-b70`

**The fastest local [`pi`](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) coding-agent harness stack on a single Intel Arc Pro B70 (32 GB)** — combining `Inkling-2-Mini` (`pi-adapted` `AD-Q4_K`), coupled INT8 `DSpark` speculative decoding (`90.1 %` draft acceptance), patched `NextSYCL` (`0054–0064`), symmetric INT8 full-attention KV (`256K–672K` context), sub-second `100K–245K` live KV reuse, and a KV-cache-preserving `pi` extension.

---

## Headline Benchmarks (1x Intel Arc Pro B70 32 GB)

| Workload / Metric | Stock `pi` + `0063` (`f16`, `128K`) | **`pinkling-b70` (`0064` `KV=q8`, `256K`)** | Gain |
|---|---:|---:|---|
| **Multi-turn `40K` TTFT / Turn Wall / Decode** | `1.161 s` / `2.01 s` / `125.9 tok/s` | **`0.663 s` / `1.06 s` / `174.3 tok/s`** | **`-42.9 %` TTFT, `-47.3 %` Wall, `+38.4 %` tok/s** |
| **Multi-turn `80K` TTFT / Turn Wall / Decode** | `1.630 s` / `2.41 s` / `116.2 tok/s` | **`0.667 s` / `1.23 s` / `147.2 tok/s`** | **`-59.1 %` TTFT, `-49.0 %` Wall, `+26.7 %` tok/s** |
| **Multi-turn `108K` TTFT / Turn Wall / Decode** | `2.271 s` / `2.85 s` / `125.3 tok/s` | **`0.796 s` / `1.10 s` / `153.2 tok/s`** | **`-64.9 %` TTFT, `-61.4 %` Wall, `+22.3 %` tok/s** |
| **Multi-turn `150K` TTFT / Decode** | *(exceeded `131K` limit)* | **`0.681 s` / `103.5 tok/s`** | **New `>128K` capability**, `100 %` `live` KV |
| **Live `pi -p` multi-file repo audit** | `39.75 s` (`15` turns, `0` multi-tool) | **`25.72 s` mean (`25.11 s` med, `9.7` turns)** | **`-35.3 %` wall**, `4–6` parallel multi-tool turns |
| **25-min autonomous `pi` repo review** | `103.1K` tok (`86.7` eff tok/s), `6` cold restarts, `1` compact @ `113.7K` | **`143.3K` tok (`119.9` eff tok/s, `136.2` decode), `0` restarts, `0` compacts @ `192.8K`, `0.50 s` `100K+` TTFT** | **`+38.3 %` wall tok/s**, `91.4 %` `live` KV |
| **60-min autonomous `pi` repo review** | `103.7K` tok (`52.0` eff tok/s), `9` cold restarts, `4` compacts @ `114.6K` | **`301.7K` tok (`92.9` eff tok/s, `132.5` decode), `51` in-proc, `245.7K` ctx, `0.70 s` `100K+` TTFT (`n=374`)** | **`+78.8 %` wall tok/s (`2.91x` tokens)**, `97.7 %` `live` KV |

- **Empirical max context on 1x 32 GB B70:** **`688,128` tokens (`672K`)** with DSpark ON (`KV=q8`), or **`375,808` tokens (`367K`)** on bit-exact `KV=f16`.
- **Full engineering report & negative A/B log:** [`docs/REPORT.md`](docs/REPORT.md).

---

## Why Stock `pi` + Local Inference Was Losing >55% of Wall Time

1. **Silent `role: "developer"` system-prompt black hole:** When `reasoning: true`, `@earendil-works/pi-ai` sends `role: "developer"` unless `compat.supportsDeveloperRole: false`. Stock `inkling_chat` ignored `"developer"` (`_ => continue`), dropping `pi`'s entire `786`-token system prompt (`0` `read`/`edit`/`write` calls across 541 turns). Fixed on both sides (`inkling_chat` + `compat`).
2. **`211 MB`/turn un-shared DSpark INT8 DMA:** Upgraded DSpark's Layer-1 INT8 KV save/restore (`dspark.rs`) to ring-shared `Arc<Vec<u8>>` intervals + `dirty_end` resident skipping (`0` bytes copied when resident in VRAM) + queued single-sync Level Zero DMA.
3. **Post-EOS draft tokens breaking `sl.live` (`0%` $\to$ `97.7%` live GPU KV hits):** When DSpark accepted draft tokens past `<|content_model_end_sampling|>`, `commit` and `sl.sess.pos()` advanced past EOS so the next tool turn never matched `sl.live`. Rewinding post-EOS tokens (`trim_session`) + halving tool-turn checkpoints (`2` $\to$ `1`) delivers instant `source = "live"` GPU KV continuation.
4. **`1,270 ms/turn` CPU prompt-tokenization stall at `108K`:** Replaced `O(markers * specials * len)` special-token rescanning (`~157 GB` scanned/turn at `108K`) with monotonic active-special offset tracking + barrier-prefix `Tokenizer::encode_extending` (`< 0.1 ms`/turn).
5. **Xe2 ESIMD FlashDecoding + XMX `KV=q8` + Coupled INT8 DSpark (`0061–0063`):** Single-launch L1/SLM ESIMD FlashDecoding, hybrid 46-split `s8 x s8` XMX DPAS + SLM-tail `KV=q8` attention (`2.45x` faster 100K attention), SYCL command graphs, fused graphed inverse-CDF target & DSpark sampling, dynamic `DsOov` (`MAX_OOV = 8,192`), and parallel MoE `tanh`/`exp` SFU lanes.
6. **`pinkling-ext.js` harness multipliers:** 100% KV-cache-stable guidelines for 2–4 parallel read-only tool calls per turn (`Promise.all`), native `read`/`edit`/`write` usage, `>24 KB` smart `8 KB` head + `14 KB` tail `bash` output cap (saving full logs to `/tmp/pi-bash-*.log`), `keepRecentTokens: 65536` at `256K` context, and optional in-process time-budget continuation (`PINKLING_BUDGET_SECS`) + zero-invalidation `ThinkCap::Ink` `think_budget`.

---

## Quickstart

### 1. Build the B70 Runtime & `pi-adapted` Checkpoint

```bash
# 1a. Build patched NextSYCL + AOT bmg-g31 Inkling2 silo (verifies tree 8acdce12...)
./scripts/build-runtime-b70.sh ./runtime-b70

# 1b. Merge harness-hub/Inkling-2-Mini-pi-adapted LoRA onto UD-Q8_K_XL BF16 + AtomicChat AD-Q4_K
python3 ./scripts/build-pi-adapted-gguf.py \
  --ud-bf16 /path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --ad-template /path/to/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
  --lora-dir /path/to/Inkling-2-Mini-pi-adapted \
  --out /path/to/Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf
```

*(If you don't yet have the 32,768-row DSpark sub-vocab drafter `dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf`, build it once with `./scripts/make-dspark-subvocab.py`.)*

### 2. Start the B70 Server (`KV=q8`, `256K` Context, `EFFORT=high`)

```bash
export RUNTIME=$PWD/runtime-b70
export TARGET=/path/to/Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf
export DRAFT=/path/to/dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf
export API_KEY_FILE=~/inference.key

./bin/pinkling serve --detach
./bin/pinkling status
```

### 3. Run `pi` at Full B70 Speed

```bash
# Interactive TUI (uses isolated ~/.pinkling/agent profile with pinkling-ext.js preloaded):
./bin/pinkling

# Non-interactive prompt or unattended budgeted run (stays hot in-process for 30m):
PINKLING_BUDGET_SECS=1800 ./bin/pinkling -p "Audit src/ for auth & state-machine bugs and write reproducers"

# Or install directly into your global ~/.pi/agent config:
./bin/pinkling install-user
```

### 4. Benchmark Your Setup

```bash
./bin/pinkling bench --developer-probe --multi-tool-check --depths 8,40,80,108,150
```

---

## Tuning Knobs

| Variable | Default | Description |
|---|---|---|
| `KV` | `q8` | `q8` for symmetric INT8 full-attention KV (`153–174 tok/s`, up to `672K` ctx); `f16` for 100% bit-exact FP16 KV (`up to 367K` ctx) |
| `CTX` | `262144` | Session context window (`256K` eliminates mid-session compactions; supports up to `688128` on `KV=q8`) |
| `EFFORT` | `high` | Reasoning effort (`low`=0.2, `medium`=0.7, `high`=0.9, `max`=0.99) |
| `THINK_BUDGET` | *(unset)* | Optional server-wide cap on `<\|content_thinking\|>` tokens (`ThinkCap::Ink`, preserves 100% KV cache); also accepted per request as `"think_budget"` |
| `DRAFTS` / `DRAFT_PMIN` | `6` / `0.65` | Empirically optimal DSpark speculative proposal count & confidence gate on B70 |
| `PINKLING_BUDGET_SECS` | `0` | When `> 0`, `pinkling-ext.js` keeps `pi -p` running in-process until the budget expires (`0s` restart gap, `100%` `sl.live` KV reuse) |

---

## Repository Layout

- [`bin/pinkling`](bin/pinkling) — Unified CLI (`serve`, `stop`, `status`, `install-user`, `bench`, and `pi` pass-through)
- [`extensions/pinkling-ext.js`](extensions/pinkling-ext.js) — KV-stable parallel tool batching, `>24 KB` smart `bash` head+tail guardrail & optional in-process budget continuation
- [`config/`](config/) — Reference `~/.pi/agent/models.json` and `settings.json`
- [`scripts/serve-b70.sh`](scripts/serve-b70.sh) — Single-stream B70 Docker launcher (`strata-sycl-dev` + Level Zero)
- [`scripts/build-runtime-b70.sh`](scripts/build-runtime-b70.sh) — Reproducible `nextsycl` patch & AOT `bmg-g31` builder (`0054–0059` + `0061–0064`)
- [`scripts/build-pi-adapted-gguf.py`](scripts/build-pi-adapted-gguf.py) — Exact FP32 LoRA merger (`UD-Q8_K_XL` BF16 `q/k/v` + `AD-Q4_K` `o_proj`)
- [`bench/pi_speed_bench.py`](bench/pi_speed_bench.py) — Standalone multi-turn TTFT, decode `tok/s`, and `live` KV-hit benchmark
- [`patches/`](patches/) — Complete 10-patch `NextSYCL` B70 Inkling + DSpark stack (`0054`–`0059`, `0061`–`0064`)
- [`docs/REPORT.md`](docs/REPORT.md) — Full engineering report, root-cause profiles, and negative A/B results

## License

MIT, see [`LICENSE`](LICENSE).
