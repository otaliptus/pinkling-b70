# Empirical Benchmark Reference

**[← Back to README](../README.md)** · **[Engineering Report →](REPORT.md)** · **[Raw JSON →](../bench/results/b70_ablation_metrics.json)**

All measurements below were recorded on a single **Intel Arc Pro B70 (32 GB)** (`BMG-G31`, `31.5 GiB` usable Level Zero VRAM, `1.5 GiB` reserved guard, `578 GB/s` GDDR6, `strata-sycl-dev` AOT `-device bmg-g31`, `0` register spills).

---

## 1. Real Agent Speed by Context Depth (`315` Harbor `pi` Turns)

Measured across all `315` model turns (`513,401` generated tokens, `19.68M` cumulative prompt tokens) of the 10-task Terminal-Bench 4.1 run (`KV=q8`, `CTX=262144`, `EFFORT=high`, `DSpark=6`):

| Context Range | Turns | Output Tokens | Avg Turn Speed | Median Turn Speed | Token-Weighted Speed | Median TTFT | Draft Acceptance |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **< 16K** | 75 | 163,597 | **189.5 tok/s** | **196.9 tok/s** | 132.2 tok/s | **0.50 s** | 77.9 % |
| **16K – 32K** | 45 | 94,958 | **169.3 tok/s** | **173.3 tok/s** | 148.6 tok/s | **0.40 s** | 84.5 % |
| **32K – 64K** | 82 | 129,888 | **150.0 tok/s** | **143.1 tok/s** | 135.3 tok/s | **0.40 s** | 83.1 % |
| **64K – 128K** | 70 | 88,777 | **145.7 tok/s** | **143.5 tok/s** | 130.6 tok/s | **0.50 s** | 86.2 % |
| **128K – 224K** | 43 | 36,181 | **117.6 tok/s** | **114.7 tok/s** | 103.7 tok/s | **0.60 s** | 84.5 % |

*(Structured tool/code turns of 100–600 tokens accept 90–100 % of drafts and peak at **251.6 tok/s**, while multi-thousand-token free-form `<|content_thinking|>` planning turns accept ~76–78 % at ~120–130 tok/s.)*

---

## 2. Controlled Multi-Turn `pi` Tool-Loop Ablation (`bench/pi_speed_bench.py`)

Fixed-seed (`seed = 1`, `temp = 1.0`, `EFFORT = high`) `anchor` prefill + `3` consecutive tool turns per depth:

| Depth | Stage | Mean TTFT | Mean Turn Wall | Decode Speed | Live VRAM Hits |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **8K** (`9,636`) | Stock (`0063` `KV=f16`, `128K`) | `0.577 s` | `1.09 s` | `176.8 tok/s` | `2 / 3` |
| **8K** (`9,636`) | `+` Ring DMA & EOS Rollback (`f16`) | `0.488 s` *(med)* | `1.11 s` *(med)* | `147.8 tok/s` | **3 / 3** |
| **8K** (`9,636`) | `+` Incremental Tokenizer (`0064` `f16`) | `0.453 s` | `1.07 s` *(med)* | `149.4 tok/s` | **3 / 3** |
| **8K** (`9,636`) | **`pinkling-b70` (`0064` `KV=q8`, `256K`)** | **0.450 s** | `1.63 s` | `136.9 tok/s` | **3 / 3** |
| **40K** (`41,638`) | Stock (`0063` `KV=f16`, `128K`) | `1.161 s` | `2.01 s` | `125.9 tok/s` | `0 / 3` |
| **40K** (`41,638`) | `+` Ring DMA & EOS Rollback (`f16`) | `0.723 s` *(med)* | `2.03 s` *(med)* | `122.9 tok/s` | **3 / 3** |
| **40K** (`41,638`) | `+` Incremental Tokenizer (`0064` `f16`) | **0.503 s** | `1.77 s` *(med)* | `124.2 tok/s` | **3 / 3** |
| **40K** (`41,638`) | **`pinkling-b70` (`0064` `KV=q8`, `256K`)** | `0.663 s` | **1.06 s** | **174.3 tok/s** | **3 / 3** |
| **80K** (`82,291`) | Stock (`0063` `KV=f16`, `128K`) | `1.630 s` | `2.41 s` | `116.2 tok/s` | `2 / 3` |
| **80K** (`82,291`) | `+` Incremental Tokenizer (`0064` `f16`) | `0.803 s` | `1.21 s` *(med)* | `109.2 tok/s` | `2 / 3` |
| **80K** (`82,291`) | **`pinkling-b70` (`0064` `KV=q8`, `256K`)** | **0.667 s** | **1.23 s** | **147.2 tok/s** | `2 / 3` |
| **108K** (`109,273`) | Stock (`0063` `KV=f16`, `128K`) | `2.271 s` | `2.85 s` | `125.3 tok/s` | `2 / 3` |
| **108K** (`109,273`) | `+` Ring DMA & EOS Rollback (`f16`) | `1.925 s` *(med)* | `3.08 s` *(med)* | `104.3 tok/s` | **3 / 3** |
| **108K** (`109,273`) | `+` Incremental Tokenizer (`0064` `f16`) | **0.725 s** | `1.75 s` *(med)* | `107.8 tok/s` | **3 / 3** |
| **108K** (`109,273`) | **`pinkling-b70` (`0064` `KV=q8`, `256K`)** | `0.796 s` | **1.10 s** | **153.2 tok/s** | **3 / 3** |
| **150K** (`153,320`) | **`pinkling-b70` (`0064` `KV=q8`, `256K`)** | **0.681 s** | **3.07 s** | **103.5 tok/s** | **3 / 3** |

---

## 3. Single-Stream Kernel Progression (`0059` → `0064`)

| Workload | `0059` | `0061` | `0062` (`f16`) | `0063/0064` (`KV=f16`) | **`0063/0064` (`KV=q8`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Short-1024 drafted (`temp=1`)** | — | — | `146.2 tok/s` | **147.2 tok/s** | `143.9 tok/s` |
| **Short-256 plain (`drafts=0`)** | `76.7 tok/s` | `82.6 tok/s` | `88.4 tok/s` | **90.6 tok/s** | `90.5 tok/s` |
| **7.3K drafted (`temp=1`)** | `98.0 tok/s` | `110.6 tok/s` | `133.1 tok/s` | `133.8 tok/s` | **136.9 tok/s** |
| **39K drafted (`temp=1`)** | `98.2 tok/s` | `107.4 tok/s` | `140.8 tok/s` | `141.0 tok/s` | **155.7 tok/s** |
| **100K drafted (`temp=1`)** | `60.2 tok/s` | `64.4 tok/s` | `96.7 tok/s` | `96.8 tok/s` | **113.5 tok/s** |
| **100K drafted (`temp=0`)** | — | — | `103.1 tok/s` | `103.1 tok/s` | **128.1 tok/s** |
| **100K plain (`drafts=0`)** | `42.3 tok/s` | `47.8 tok/s` | `50.9 tok/s` | `53.2 tok/s` | **64.5 tok/s** |
| **100K cold prefill** | `~1,800 tok/s` | `~1,800 tok/s` | `1,824 tok/s` | `1,814 tok/s` | **1,899 tok/s** |
| **14-turn chat replay** | `81.7 tok/s` | `91.2 tok/s` | `112.9 tok/s` | `114.5 tok/s` | **115.7 tok/s** |

---

## 4. Per-Kernel GPU Profile at `100K` Context (`NS_INK2_PROFILE=gpu`)

| Kernel Group | `KV=f16` (`µs/tok`) | `KV=q8` (`µs/tok`) | Speedup |
| :--- | ---: | ---: | :--- |
| `attention silo` (`8` full + `40` SWA passes) | `3,703.0` | **1,609.0** | **2.30×** (`46`-split XMX `s8×s8` + SLM tail) |
| `merge silo` | `500.0` | **109.0** | **4.59×** (single-pass fused merge + gate + `xq`) |
| `experts gu` (MoE gate/up + parallel SFU) | `1,857.0` | **1,828.0** | `1.02×` (`-26 µs` vs serial `tanh`/`exp`) |
| `experts down+conv` (fused MoE combine + conv) | `1,078.0` | **1,055.0** | `1.02×` |
| `mv many` + `mv silo` (dense projections & head) | `1,313.0` | **1,305.0** | `1.01×` |
| Loop controllers + router (`ctrl_down/apply`, `router`) | `500.0` | **484.0** | `1.03×` |
| Norms, `post_qkv` (inline INT8 quant), conv & `xq` | `493.0` | `508.0` | Inline KV quant adds `+8 µs` |
| Coupled `DSpark` attention + `fold` sampling | `194.8` | **187.0** | `1.04×` |
| **Total GPU time per output token** | **9,700.0 µs** | **7,172.0 µs** | **1.35× overall (`2.45×` on full attn + merge)** |

---

## 5. Terminal-Bench 4.1 (`tb41-sub10`) Harbor Results & Reproduction

Evaluated with `harbor 0.27.0` (`--agent pi`, `EFFORT=high`, `CTX=262144`, `max_output_tokens=65536`, `max_turns=100`, `--n-concurrent 1`) over the 10-task Terminal-Bench `v4.1.0` subset from `harness-hub/Inkling-2-Mini-pi-adapted`:

| Task (`terminal-bench@v4.1.0`) | Official Base (`avg@3`) | Official `pi-adapted` (`2h` / `6h`) | **`pinkling-b70` (`1` run)** | Wall Time | Steps / Tools | Output Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bun-sourcemap-leak` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `7.06 m` | `35 / 33` | `40,996` |
| **`embedding-drift-monitor`** | `3 / 3` (`35m`) | `2 / 3` (`19m`) · `1 / 3` | **1.0** | **8.17 m** | **19 / 17** | **24,557** |
| `foodstuff-beta-activity` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `8.95 m` | `23 / 21` | `57,649` |
| `html-js-filter` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `11.79 m` | `14 / 12` | `41,489` |
| `lake-temp-glm` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `7.30 m` | `15 / 13` | `12,424` |
| `mvcc-lsm-compaction` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `9.31 m` | `19 / 18` | `34,814` |
| `react-lead-form` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `16.57 m` | `59 / 57` | `103,886` |
| `roy-polymorph-cn` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `4.59 m` | `13 / 11` | `24,443` |
| `session-window-debug` | `0 / 3` | `1 / 3` · `1 / 3` | `0.0` | `6.84 m` | `27 / 31` | `44,334` |
| `telecom-entity-resolution` | `0 / 3` | `0 / 3` · `0 / 3` | `0.0` | `28.82 m` | `101 / 100` | `128,809` |
| **Total** | **10.0 %** | **10.0 % / 6.7 %** | **10.0 % (`1/10`)** | **1h 49m** | **325 / 313** | **513,401** |

### Reproduce Locally with Harbor

```bash
# 1. Install Harbor and clone Terminal-Bench v4.1.0:
uv tool install harbor
git clone --branch v4.1.0 --depth 1 https://github.com/harbor-framework/terminal-bench.git ./terminal-bench-4.1.0

# 2. Start pinkling-b70 attached to the `pinkling-net` Docker bridge:
DOCKER_NETWORK=pinkling-net ./bin/pinkling serve --detach

# 3. Run the 10-task subset via Harbor's built-in `pi` agent:
export OPENAI_API_KEY="$(tr -d '\r\n' < "$API_KEY_FILE")"
harbor run \
  --path ./terminal-bench-4.1.0/tasks \
  -i bun-sourcemap-leak -i embedding-drift-monitor -i foodstuff-beta-activity \
  -i html-js-filter -i lake-temp-glm -i mvcc-lsm-compaction -i react-lead-form \
  -i roy-polymorph-cn -i session-window-debug -i telecom-entity-resolution \
  --env docker \
  --extra-docker-compose ./config/harbor-pinkling-net.yaml \
  --n-concurrent 1 \
  --agent-timeout-multiplier 0.25 \
  --agent pi \
  --model openai/inkling-2-mini \
  --base-url http://pinkling-b70-18081:18081/v1 \
  --api-key-name OPENAI_API_KEY \
  --api-format openai_chat_completions \
  --effort high \
  --ak context_window=262144 \
  --ak max_output_tokens=65536 \
  --ak max_turns=100 \
  --yes
```
