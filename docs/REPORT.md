# How `pinkling-b70` Works

**[← Back to README](../README.md)** · **[Full Benchmark Tables →](BENCHMARKS.md)**

Running a coding agent locally feels very different from running a single-turn chat benchmark.

In a single-turn CLI test, you feed a prompt once and measure tokens per second. In a real [`pi`](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) coding session, the agent runs **30 to 100+ back-to-back tool turns** over the same growing transcript — reading files, grepping symbols, editing code, and running tests while context climbs from `8K` past `200K` tokens.

Even after tuning raw GPU decode kernels, profiling live `pi` sessions on a single **32 GB Intel Arc Pro B70** (`578 GB/s` GDDR6) revealed two big surprises:

1. **More than half of short-turn latency wasn't GPU token generation at all** — it was per-turn KV cache management, PCIe checkpoint copies, and a hidden `1.27 s` CPU tokenizer scan.
2. **Two silent protocol mismatches** between `pi` and the local server were quietly degrading the model's tool usage and reasoning effort on every turn.

This document walks through the whole stack — from how the model fits in 32 GB to every bug and bottleneck we fixed (and the ideas we tested and threw away).

---

## 1. Fitting a 48-Pass Looped MoE into 32 GB Without Losing Teeth

`Inkling-2-Mini` has an unusual architecture: it stores **24 transformer layers**, but loops layers `6..17` **three times** on every forward pass. That means every generated token executes **48 layer passes** (`40` short `1,024`-token sliding-window passes and `8` full-context attention passes).

To fit both the model and a massive `256K–672K` KV cache onto one 32 GB card without hurting coding quality, we split precision along architectural lines:

- **MoE experts in 4-bit (`Q4_K` / `Q5_0` with an importance matrix):** The routed FFN experts hold the bulk of the parameter bytes and tolerate imatrix 4-bit quantization cleanly.
- **Attention, output head, and loop controllers in 8-bit (`Q8_0`):** All 96 attention projections (`q, k, v, o`), the 201K-vocabulary output head, and the loop-routing controllers stay in 8-bit.
- **Zero-overhead `pi-adapted` LoRA merge:** Hugging Face's [`Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) is a rank-32 LoRA trained with RL specifically for `pi` at `EFFORT=high`. Instead of paying runtime LoRA kernel overhead on all 48 layer passes, [`scripts/build-pi-adapted-gguf.py`](../scripts/build-pi-adapted-gguf.py) merges the adapter in exact FP32 directly onto upstream BF16 `q/k/v` weights (`0.6 %` max Frobenius error) while leaving the output head byte-identical so the speculative drafter needs zero retraining.

On our 100-task C++20 / Rust / science benchmark, that static merge jumped accuracy from **64 / 100** to **73 / 100** while loading the entire target + drafter stack (`15.4 GiB`) in **13.6 seconds**.

---

## 2. Turning 48 Sequential Passes into 150–250 tok/s

On a `578 GB/s` GPU, running 48 sequential MoE + attention passes for one token caps plain un-drafted decoding at `~64–90 tok/s`. Breaking past `150–250 tok/s` took three layers working together:

### Coupled 6-Token `DSpark` Speculative Decoding (`0%` Quality Loss)
We pair the target model with a `457 MB` `Q8_0` 1-layer `DSpark` drafter (`6` proposals per step, `0.65` confidence gate):

- **Exact coupled sampling:** At `temperature = 1.0`, greedy drafts get rejected constantly. Instead, both the drafter and the target sample from the **same deterministic uniform random draw** `u(seed, position)` via an inverse-CDF GPU kernel. Target verification is mathematically guaranteed to produce the **exact same token distribution** (`byte-for-byte identical` on fixed seeds) while accepting **82–90 %** of proposed tokens.
- **Dynamic 8K GPU session vocabulary:** Static 32K draft heads miss repo-specific identifiers (`snake_case` symbols, file paths, hex constants). After prompt prefill, the engine gathers up to `8,192` out-of-vocabulary token rows from the prompt directly on the GPU so the drafter immediately learns every identifier in the active codebase.
- **SYCL command graphs:** Both drafting and multi-token target verification (`1` to `7` tokens at once) are captured and replayed as native Level Zero command graphs, eliminating hundreds of per-step host kernel launches.

### Xe2 XMX `INT8` Full-Attention KV (`KV=q8`)
At `100K` context, streaming FP16 K and V across 8 full-attention passes reads `3.28 GB` per verify step — taking `4.20 ms` per output token (`43 %` of the entire GPU step).

Because 40 of the 48 passes are tiny `1,024`-token sliding windows, we leave all 40 sliding windows in exact `FP16` and quantize **only the 8 full-attention KV rings** to symmetric per-head-row `INT8` (`KV=q8`), running online FlashDecoding directly on Battlemage `s8 × s8` XMX matrix engines:

![100K GPU Step Breakdown](gpu-step-100k.png)

Full-attention + merge time drops **2.45×** (`4.20 ms → 1.72 ms/tok`), total 100K step time drops **26 %** (`9.70 ms → 7.17 ms/tok`), and single-card maximum context jumps from **367K** to **672K tokens**.

---

## 3. Killing the `2.27s` Multi-Turn Tool-Loop Stall (Patch `0064`)

Once GPU decoding was fast, multi-turn `pi` sessions exposed a completely different problem: as context grew toward `108K`, **Time-To-First-Token (TTFT) climbed linearly to `2.27 seconds` on every single tool call** — even when a tool returned 3 lines of text.

![Turn TTFT vs Context](ttft-vs-context.png)

Profiling the live server turn-by-turn uncovered **four separate bugs** stacked on top of each other:

1. **The silent `role: "developer"` black hole:** When `reasoning: true` is set on an OpenAI-completions model, `@earendil-works/pi-ai` rewrites `"role": "system"` to `"role": "developer"` unless `supportsDeveloperRole: false` is configured. `NextSYCL`'s Inkling chat template only matched `"system"` and silently skipped `"developer"` — **dropping `pi`'s entire 786-token system prompt**. Fixing both server and config immediately cut multi-file task wall time by **20 %**.
2. **Post-EOS draft tokens breaking live VRAM reuse:** Whenever speculative verification accepted 1–5 extra draft tokens *past* the end-of-turn stop token, those extra tokens stayed in the GPU session's `pos` counter. On the next tool turn, the new prompt no longer matched the live GPU prefix — forcing a cold cache restore on every turn. Rolling `pos` back to the exact stop token lifted live GPU VRAM hits to **91–99 %**.
3. **`211 MB` per-turn drafter KV copies:** While target `KV=q8` used incremental ring-shared checkpoints, `DSpark`'s own Layer-1 INT8 KV cache was copying a flat `211 MB` buffer on every save and restore via per-head syncs. Moving it to ring-shared intervals with `dirty_end` skipping (`0` bytes copied when resident in VRAM) and single-sync Level Zero DMA eliminated the PCIe stall.
4. **A `1,270 ms` CPU BPE scanner stall at `108K`:** After fixing GPU state, `108K` TTFT was *still* `1.93 s`! Timing the HTTP handler caught **`1.27 seconds` of single-core Rust CPU time** inside `Tokenizer::encode`: Inkling defines `~1,000` special tokens, and a `108K` tool transcript contains `~700` message/channel markers. At every marker, the tokenizer rescanned the remaining string 1,000 times (`~157 GB` of string scans per turn). Pruning absent specials once and caching tokenized prefixes at `<|end_message|>` boundaries cut `108K` prompt tokenization from **`1,270 ms` to `< 0.1 ms`** (`>10,000×` faster).

---

## 4. Client Multiplier: `extensions/pinkling-ext.js`

`pi` already executes multiple tool calls in a single assistant turn concurrently via `Promise.all`, and Inkling natively supports multi-tool turns with `100 %` KV cache reuse — yet out of the box, the model mostly emitted tools one turn at a time.

[`extensions/pinkling-ext.js`](../extensions/pinkling-ext.js) adds two lightweight, 100 % prefix-stable hooks:

- **Static parallel-tool guidelines:** Appends deterministic rules (zero timestamps or dynamic text, so the prompt prefix never shifts) encouraging native `read`/`edit`/`write` calls and batching `2–4` independent read-only checks per turn.
- **Smart `>24 KB` `bash` output cap:** Saves noisy shell dumps to `/tmp/pi-bash-<id>.log` and returns line-snapped `8 KB` head + `14 KB` tail with a `read` (`offset`/`limit`) pointer so stray logs don't bloat full-attention KV.

Across alternating live `pi` runs, adding the extension cut end-to-end wall time by another **13.5 % mean / 19.1 % median** (`35.3 %` faster overall than stock `pi`).

---

## 5. What Didn't Work (Negative A/B Results)

Every optimization candidate had to beat the previous winner across 3 alternating A/B pairs. Two plausible ideas failed and were dropped:

- **Rebuilding DSpark's 32K vocabulary from `pi` coding traces (`sub32k-pi.gguf`):** Gained `+4.4 %` on isolated `40K` CLI runs, **but** lost `-2.7 %` at `8K` and `-0.6 %` on served multi-turn loops. Why? Because the dynamic `8,192`-row GPU OOV head already loads prompt/session tokens into VRAM after Turn 1 — so swapping out general English/code BPE tokens only hurt Turn-1 coverage.
- **Changing speculative draft length (`DRAFTS = 5` or `DRAFTS = 7`):** Dropping to `5` drafts lost `-3.4 %` geomean decode (`82–90 %` acceptance makes the 6th token well worth proposing). Raising to `7` drafts (`T = 8` verify) gained `+3.1 %` at `100K` CLI, **but** regressed `40K` by **`-8.5 %`** due to wider verify compute and extra graph captures when confidence dipped. `(DRAFTS = 6, PMIN = 0.65)` remained the sweet spot.
