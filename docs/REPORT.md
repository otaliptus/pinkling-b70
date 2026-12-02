# Empirical Engineering Report: `pi` + Inkling 2 Mini Inference on 1x Intel Arc Pro B70 (32 GB)

- **Hardware:** 1x Intel Arc Pro B70 32 GB (`BMG-G31`, Xe2, `31.5 GiB` usable Level Zero VRAM, `1.5 GiB` reserved headroom, `578 GB/s` GDDR6)
- **Runtime:** `maxfridbe/nextsycl` @ `e3f1fd891b7fda6f478a326d913d28893a4e9811` + patches [`0054–0059`, `0061–0064`](../patches/) (tree `8acdce12676ac705d5fa36da7a89cd76cf2a80d4`), compiled AOT (`-device bmg-g31`, `0` register spills) inside `strata-sycl-dev`
- **Target & Drafter:** `Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf` + `dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf` (`DRAFTS=6`, `DRAFT_PMIN=0.65`, `MAX_OOV=8192`)
- **Harness:** `@earendil-works/pi-coding-agent` (`openai-completions`, `stream: true`, `reasoning_effort = "high"`)
- **Raw metrics JSON:** [`bench/results/b70_ablation_metrics.json`](../bench/results/b70_ablation_metrics.json)

---

## 1. Multi-Turn `pi` Tool-Loop Latency & Throughput Ablation

Single-turn `nextsycl llm generate` benchmarks do not exercise the multi-turn `/v1/chat/completions` state path used by `pi` (`anchor` prompt prefill $\to$ streaming `<|content_thinking|>` + `<|content_invoke_tool_json|>` $\to$ `<|message_tool|>` result append $\to$ incremental KV reuse).

Using [`bench/pi_speed_bench.py`](../bench/pi_speed_bench.py) (`seed = 1`, `temperature = 1.0`, `reasoning_effort = "high"`, `pi` 4-tool schema, `anchor` + `3` consecutive tool turns per depth), each engine/server change was isolated and measured on the same B70 GPU:

- **`c20` (Baseline):** Patches `0054–0063`, `KV=f16`, `CTX=131072`
- **`c22` (`0064` GPU/Server state):** Ring-shared `DSpark` INT8 Layer-1 KV (`save_ring`/`restore_ring` + `dirty_end` + queued single-sync DMA) + post-EOS draft rollback (`Engine::trim_session`) + `1` checkpoint/tool-turn + `TCP_NODELAY` (`KV=f16`)
- **`c24` (`0064` + Tokenizer):** Adds monotonic active-special offset tracking + special-boundary `Tokenizer::encode_extending` (`Server::tok_cache`) (`KV=f16`)
- **`c25` (`0064` + `KV=q8`, `256K`):** Promotes `NS_INK2_KV=q8` + `CTX=262144`

### Controlled Depth Sweep (`8K` to `150K`)

| Depth (`anchor_tokens`) | Stage | Anchor Prefill (`s`) | Mean TTFT (`s`) | Median TTFT (`s`) | Mean / Med Turn Wall (`s`) | Mean / Med Engine Decode (`tok/s`) | KV Reuse Sources (`3` turns) | Drafts Accepted |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **`8K`** (`9,636`) | `c20` (`0063 f16`) | `4.9 s` | `0.577 s` | `0.489 s` | `1.09 s` / `0.98 s` | `176.82` / `179.53` | `live, live, cache` | `211/230` (`91.7 %`) |
| **`8K`** (`9,636`) | `c22` (`+ring/trim f16`) | `4.6 s` | — | `0.488 s` | — / `1.11 s` | — / `147.82` | `live, live, live` | `238/280` (`85.0 %`) |
| **`8K`** (`9,636`) | `c24` (`+tok_cache f16`) | `4.6 s` | `0.453 s` | `0.457 s` | — / `1.07 s` | — / `149.39` | `live, live, live` | `238/280` (`85.0 %`) |
| **`8K`** (`9,636`) | **`c25` (`0064 q8 256K`)** | **`4.6 s`** | **`0.450 s`** | **`0.455 s`** | **`1.63 s` / `1.57 s`** | **`136.94` / `131.35`** | **`live, live, live`** | `305/389` (`78.4 %`) |
| **`40K`** (`41,638`) | `c20` (`0063 f16`) | `16.2 s` | `1.161 s` | `1.151 s` | `2.01 s` / `2.21 s` | `125.92` / `126.62` | `cache, cache, cache` | `272/316` (`86.1 %`) |
| **`40K`** (`41,638`) | `c22` (`+ring/trim f16`) | `15.9 s` | — | `0.723 s` | — / `2.03 s` | — / `122.88` | `live, live, live` | `294/359` (`81.9 %`) |
| **`40K`** (`41,638`) | `c24` (`+tok_cache f16`) | `15.5 s` | `0.503 s` | `0.509 s` | — / `1.77 s` | — / `124.16` | `live, live, live` | `294/359` (`81.9 %`) |
| **`40K`** (`41,638`) | **`c25` (`0064 q8 256K`)** | **`15.1 s`** | **`0.663 s`** | **`0.671 s`** | **`1.06 s` / `0.81 s`** | **`174.26` / `181.26`** | **`live, live, live`** | `212/237` (`89.5 %`) |
| **`80K`** (`82,291`) | `c20` (`0063 f16`) | `24.8 s` | `1.630 s` | `1.440 s` | `2.41 s` / `2.09 s` | `116.16` / `112.09` | `live, live, cache` | `252/290` (`86.9 %`) |
| **`80K`** (`82,291`) | `c22` (`+ring/trim f16`) | `24.7 s` | — | `1.572 s` | — / `1.95 s` | — / `108.59` | `live, live, cache` | `144/170` (`84.7 %`) |
| **`80K`** (`82,291`) | `c24` (`+tok_cache f16`) | `24.4 s` | `0.803 s` | `0.835 s` | — / `1.21 s` | — / `109.18` | `live, live, cache` | `144/170` (`84.7 %`) |
| **`80K`** (`82,291`) | **`c25` (`0064 q8 256K`)** | **`23.1 s`** | **`0.667 s`** | **`0.598 s`** | **`1.23 s` / `1.08 s`** | **`147.16` / `154.29`** | **`live, live, cache`** | `194/227` (`85.5 %`) |
| **`108K`** (`109,273`) | `c20` (`0063 f16`) | `19.9 s` | `2.271 s` | `2.298 s` | `2.85 s` / `2.41 s` | `125.34` / `137.08` | `live, live, cache` | `208/234` (`88.9 %`) |
| **`108K`** (`109,273`) | `c22` (`+ring/trim f16`) | `19.6 s` | — | `1.925 s` | — / `3.08 s` | — / `104.26` | `live, live, live` | `221/247` (`89.5 %`) |
| **`108K`** (`109,273`) | `c24` (`+tok_cache f16`) | `19.4 s` | `0.725 s` | `0.639 s` | — / `1.75 s` | — / `107.81` | `live, live, live` | `221/247` (`89.5 %`) |
| **`108K`** (`109,273`) | **`c25` (`0064 q8 256K`)** | **`18.0 s`** | **`0.796 s`** | **`0.826 s`** | **`1.10 s` / `1.00 s`** | **`153.23` / `159.78`** | **`live, live, live`** | `161/178` (`90.4 %`) |
| **`150K`** (`153,320`) | **`c25` (`0064 q8 256K`)** | **`33.6 s`** | **`0.681 s`** | **`0.672 s`** | **`3.07 s` / `3.30 s`** | **`103.46` / `105.33`** | **`live, live, live`** | `481/586` (`82.1 %`) |

*(Note how `108K` median TTFT stays at `1.925 s` after GPU/DMA fixes in `c22`, then drops immediately to **`0.639 s`** in `c24` once the `1,270 ms` CPU special-token scan is removed.)*

---

## 2.Target LoRA Merge (`scripts/build-pi-adapted-gguf.py`)

`harness-hub/Inkling-2-Mini-pi-adapted` is a rank-32 (`alpha = 64`, `scale = 2.0`) LoRA trained on `pi` (`EFFORT=high`, `temperature=1.0`) across all 96 language-model attention projections (`blk.0..23.attn_{q,k,v,output}`).

To avoid double-quantization error while keeping AtomicChat's imatrix `Q4_K`/`Q5_0` MoE expert weights and `nextsycl` silo tensor layout intact:
1. `attn_q`, `attn_k`, `attn_v` (`72` tensors): dequantizes exact **BF16** tensors from `Inkling-2-Mini-UD-Q8_K_XL.gguf`, adds `2.0 * (B @ A)` in FP32, and quantizes once to `Q8_0`.
2. `attn_output` (`24` tensors): dequantizes `AD-Q4_K` `attn_output`, adds `2.0 * (B @ A)` in FP32, and quantizes to `Q8_0` (`0.00617` max relative Frobenius error across all 96 tensors).
3. All remaining **583 tensors** (`output.weight`, `token_embd.weight`, norms, loop controllers, MoE experts) remain **byte-identical** to `AD-Q4_K`, keeping `dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf`'s `output.weight` sub-vocabulary rows exact without rebuilding the drafter.

---

## 3. Root-Cause Breakdown of Patch `0064`

### 3.1 `role: "developer"` System-Prompt Handling (`crates/tok/src/lib.rs` + `models.json`)
- **Cause:** When `reasoning: true` and `compat.supportsDeveloperRole` is unset, `@earendil-works/pi-ai` rewrites `"role": "system"` to `"role": "developer"`. In `crates/tok/src/lib.rs`, `inkling_chat` matched `"user" | "assistant" | "system" | "tool"` and hit `_ => continue` on `"developer"`, dropping `pi`'s `786`-token system prompt (`canary_present: false`, `prompt_tokens: 29` instead of `71` on `--developer-probe`).
- **Fix:** Mapped `"system" | "developer" => "<|message_system|>"` in `inkling_chat` (`21/21` `nextsycl-tok` unit tests pass, `--developer-probe` `canary_present: true`) and set `supportsDeveloperRole: false` in `config/models.template.json`.

### 3.2 Ring-Shared `DSpark` INT8 Layer-1 KV Checkpoints & Queued DMA (`dspark.rs`, `core`)
- **Cause:** Target `KV=q8` used `save_ring` / `restore_ring` (`Arc<Vec<u8>>` band sharing + `dirty_end` resident skipping), whereas DSpark's full-attention INT8 layer (`dl.win == 0 && use_i8` in `llm/inkling2/src/engine/dspark.rs`) allocated a flat `~211 MB` buffer at `100K` on every `save()` and copied all `211 MB` Host $\to$ GPU on every `restore()` using per-head synchronous Level Zero copies.
- **Fix:** Switched `ds_save` / `ds_restore` (`dl.win == 0 && use_i8`) to `save_ring` / `restore_ring` over the INT8 (`qb`) and F32-scale (`sb`) views with `dirty_end` resident skipping (`0 B` copied when resident in VRAM) + `DevBuf::read_queued` / `write_queued` single-sync Level Zero DMA (`cache_fingerprint` bumped to `dspark-v2`).

### 3.3 Post-EOS Speculative Draft Rollback & Single Tool-Turn Checkpoint (`serve.rs`)
- **Cause:** `Server::commit` appended `y` to `a.committed` *before* checking `if a.finish.is_some()`. Whenever DSpark verify accepted 1–5 draft tokens after `<|content_model_end_sampling|>`, `sl.live` and `sl.sess.pos()` advanced past EOS so the next turn's prompt failed `ids.starts_with(&sl.live)` and fell back to `PromptCache` (`40K` baseline: `cache/cache/cache`, `2` checkpoints/turn).
- **Fix:** Guarded `commit` prior to pushing post-stop tokens, added `Engine::trim_session` (`rollback`) to rewind `sl.sess.pos()` to the exact pre-EOS length, restricted `assistant_turn_marks.last()` in `stops()` to open generation tails (`<= 16` tokens, reducing tool-turn checkpoints `2 -> 1`), and set `TCP_NODELAY`.

### 3.4 Monotonic Special-Token Scanner & `Tokenizer::encode_extending` (`crates/tok`, `serve.rs`)
- **Cause:** Inkling registers `~1,000` special tokens, and a `108K` multi-turn tool transcript (`~400 KB`) contains `~700` `<|message_*|>` / `<|content_*|>` / `<|end_message|>` markers. `Tokenizer::encode_from` ran `self.special.iter().filter_map(|(s, id)| rest.find(s))` at *every* marker (`~157 GB` of substring scans = **`1,270 ms` single-core CPU per turn** at `108K`).
- **Fix:**
  1. Pruned absent specials once per `encode_from` call (`1,000 -> ~8` active specials) and maintained monotonic next-match byte offsets per active special.
  2. Added `Tokenizer::encode_extending` + `Server::tok_cache` anchored at the last special-token boundary (`<|end_message|>`), cutting `108K` incremental prompt tokenization to **`< 0.1 ms`** while remaining bit-identical to full `Tokenizer::encode`.

### 3.5 Zero-Invalidation `ThinkCap::Ink` (`glue/serve/src/serve.rs`)
- **Mechanism:** Tracks tokens emitted after `<|content_thinking|>` and, when `think_budget` (`NS_THINK_BUDGET` or per-request `"think_budget"`) is reached, forces `<|end_message|>` on the next draw so generation transitions cleanly to `<|message_model|><|content_text|>` or `<|content_invoke_tool_json|>` without mutating `Thinking effort level:` in the cached prompt prefix.

---

## 4. Underlying B70 Kernel Stack (`0061–0063`) & Per-Op GPU Profile

### Single-Stream CLI & Served Decode Progression (`AD-Q4_K` + `sub32k` DSpark, `seed=1`)

| Workload | `0059` | `0061` | `0062` (`f16`) | `0063/0064` (`KV=f16` exact) | **`0063/0064` (`KV=q8`)** |
|---|---:|---:|---:|---:|---:|
| **`100K` drafted (`temp=1`, `256` tok)** | `60.2` | `64.4` | `96.3–96.7` | `96.4` (`+50 %` vs `0061`) | **`108.3–113.5` (`+76 %` vs `0061`)** |
| **`100K` drafted (`temp=0`, `256` tok)** | — | — | `103.1` | `103.1` | **`128.1` (`+24 %` vs `0062`)** |
| **`39K` drafted (`temp=1`, `256` tok)** | `98.2` | `107.4` | `140.6–140.8` | `141.0` (`+31 %` vs `0061`) | **`152.4–155.7` (`+45 %` vs `0061`)** |
| **`7.3K` drafted (`temp=1`, `256` tok)** | `98.0` | `110.6` | `133.1` | `133.8` (`+21 %` vs `0061`) | **`136.9` (`+24 %` vs `0061`)** |
| **Short-`1024` steady-state (`temp=1`)** | — | — | `146.2` | **`147.2`** | `142.1–143.9` |
| **`100K` plain (`drafts=0`, `128` tok)** | `42.3` | `47.8` | `50.9` | `53.2` | **`64.5` (`+52.5 %` vs `0059`)** |
| **`100K` prompt prefill (`tok/s`)** | `~1,800` | `~1,800` | `1,813–1,824` | `1,812–1,814` | **`1,891–1,899` (`+4.7 %`)** |
| **14-turn served chat (`tok/s`)** | `81.7` | `91.2` | `112.9` | `114.5` (`14/14` hashes) | **`115.7` (`14/14` turns)** |

### 100K Per-Kernel GPU Profile (`NS_INK2_PROFILE=gpu`, `µs` per generated token)

| Kernel / Op Group | `KV=f16` (`µs/tok`) | `KV=q8` (`µs/tok`) | Speedup / Notes |
|---|---:|---:|---|
| `attention silo` (`8` full + `40` SWA apps) | `3,703.0` | **`1,609.0`** | **2.30x** (`46`-split `xmx::dpas<s8,s8>` prefix + `16..18` SLM tail splits) |
| `merge silo` | `500.0` | **`109.0`** | **4.59x** (single-pass `ns_ink2s_merge_gate_xq` vs `merge_exact`) |
| `experts gu` | `1,857.0` | **`1,828.0`** | Parallel 4/8-lane register-`csel` `tanh`/`exp` SFU (`-26 µs/tok`) |
| `experts down+conv` | `1,078.0` | **`1,055.0`** | Fused `moe_down_conv_res_union` |
| `mv many` + `mv silo` | `711.0 + 602.0` | `711.0 + 594.0` | Batched Q8_0 `sink`, `k_dyn`, `v_dyn` + `q8_head` XMX DPAS |
| `ctrl down` + `ctrl apply` + `router union` | `195 + 117 + 188` | `195 + 117 + 172` | Q8_0 repacked loop controllers + subgroup scan |
| `mix norm` + `rms xq` + `post qkv` + `conv res` + `xq` | `188 + 125 + 94 + 55 + 31` | `195 + 125 + 102 + 55 + 31` | Inline `K`/`V` INT8 quantization inside `post_qkv` (`+8 µs`) |
| `draft attention` + `draft fold samp` + `sample` | `148 + 39 + 7.8` | `148 + 39` | Coupled INT8 inverse-CDF `fold` + graphed sampling |
| **Total GPU time per output token** | **`9,700.0 µs`** | **`7,172.0 µs`** | **`1.35x` total step speedup (`2.45x` on full attn + merge)** |

---

## 5. Harness Extension Ablation (`extensions/pinkling-ext.js`)

`pi`'s `agent-loop.js` executes multiple tool calls emitted in the same assistant turn concurrently via `Promise.all`, and `nextsycl`'s `inkling_channels` + `inkling_chat` round-trip multi-tool turns with `100 %` `live` KV prefix reuse (`--multi-tool-check` Turn 2: `1,124 / 1,134` tokens reused from `live`, `10` fed in `< 0.1 s`).

[`extensions/pinkling-ext.js`](../extensions/pinkling-ext.js) adds two deterministic, prefix-stable client hooks:
1. **Static `before_agent_start` `promptGuidelines`:** Instructs the model to prefer native `read`/`edit`/`write` over `bash` `cat`/`sed`, batch `2–4` independent read-only calls per turn, and bound foreground `bash` output.
2. **Line-snapped `>24 KB` `tool_result` `bash` cap:** Writes verbose `bash` output (`> 24 KB`, vs `pi`'s `50 KB` default) to `/tmp/pi-bash-<id>.log` and returns `8 KB` head + `14 KB` tail with a `read` (`offset`/`limit`) pointer.

Across `3` alternating live `pi -p --mode json` runs against `c25` (`KV=q8`, `256K`):
- **Without extension:** `26.12 s, 31.02 s, 32.09 s` — mean **`29.74 s`**, median **`31.02 s`** (`11.3` mean turns, `2,161` mean generated tokens).
- **With `pinkling-ext.js`:** `27.34 s, 24.72 s, 25.11 s` — mean **`25.72 s` (`-13.5 %`)**, median **`25.11 s` (`-19.1 %`)**, **`9.7` mean turns**, `1,702` mean generated tokens (`-21.2 %`), `100 %` `live` KV hits (`26/26`).

---

## 6. Tested and Dropped Candidates (Negative A/B Results)

Each candidate below was evaluated with 3 alternating A/B pairs against `c25` and rejected:

| Candidate | Hypothesis | 3-Pair Alternating A/B Result | Reason Rejected |
|---|---|---|---|
| **`sub32k-pi.gguf` drafter head rebuild** | Re-rank DSpark's `32,768`-row static head using `pi` multi-turn coding token frequencies (`5.4–9.5 %` static OOV) | `CLI 40K q8`: `144.69 -> 151.06 tok/s` (`+4.4 %`), **but** `CLI 8K q8`: `168.18 -> 163.65 tok/s` (`-2.7 %`) and `Served 40K`: `175.39 -> 174.33 tok/s` (`-0.6 %`) | Patch `0062`'s dynamic GPU `DsOov` (`MAX_OOV = 8,192`) already loads session OOV rows into VRAM after Turn 1; replacing general BPE tokens hurt Turn-1/short-context coverage. |
| **`DRAFTS = 5, PMIN = 0.65`** | Shorter verify batch (`T = 6`) reduces wasted FLOPs on rejections | CLI geomean (`8K/40K/100K`): `153.82 -> 148.62 tok/s` (**`-3.4 %`**) | High `82–90 %` DSpark acceptance makes `6` proposals net-positive at every depth. |
| **`DRAFTS = 7, PMIN = 0.60`** | Wider verify batch (`T = 8`) amortizes `100K` KV reads | `CLI 100K q8`: `114.24 -> 117.77 tok/s` (`+3.1 %`), **but** `CLI 40K q8`: `151.99 -> 139.04 tok/s` (**`-8.5 %`**) and served turn wall: `1.66 s -> 1.71 s` (`+3.0 %`) | Extra `T = 8` SYCL graph capture + wider verify compute when acceptance dips below `0.65` outweighed the `100K` bandwidth saving. Kept `(DRAFTS = 6, DRAFT_PMIN = 0.65)`. |

---

## 7. Terminal-Bench 4.1 (`tb41-sub10`) End-to-End Harbor Evaluation

Evaluated via `harbor 0.27.0` (`--agent pi`, `reasoning_effort = "high"`, `context_window = 262144`, `max_output_tokens = 65536`, `max_turns = 100`, `--n-concurrent 1`, `DOCKER_NETWORK=pinkling-net` via [`config/harbor-pinkling-net.yaml`](../config/harbor-pinkling-net.yaml)) on the 10-task `terminal-bench@v4.1.0` subset (`tb41-sub10`) from `harness-hub/Inkling-2-Mini-pi-adapted`:

- **Score:** **`1 / 10` (`10.0 %`, `0` exceptions)** — matches upstream `Inkling-2-Mini` (`10.0 %`) and `Inkling-2-Mini-pi-adapted` (`10.0 %` @ `131K/2h`, `6.7 %` @ `256K/6h`), solving `embedding-drift-monitor` in **`8.17 min`** (`19` steps, `17` tool calls, `24,557` output tokens; vs `19 min` on the upstream `pi-adapted` card and `35 min` for base).
- **Aggregate B70 engine telemetry across all 10 tasks (`1h 49m 24s` total job wall including Docker builds & verifiers):**
  - **Model turns:** `315` (`19,675,540` cumulative input prompt tokens, **`513,401` generated output tokens** in `3,864.8 s` GPU decode)
  - **Engine decode throughput:** **`132.84 tok/s` pooled** (`150.26 tok/s` median turn, **`251.57 tok/s` max**)
  - **Incremental prefill / read time:** `250.8 s` total across all `315` turns (**`0.50 s` median**, `1.30 s` p90)
  - **Peak prompt context:** **`224,402` tokens** (`telecom-entity-resolution`, `100` tool calls completed in `28.82 min`, `0` compactions)
  - **KV prefix reuse:** **`99.4 %` (`313 / 315`)** — **`91.1 %` (`287 / 315`) `live` VRAM hits** + `8.3 %` (`26 / 315`) `PromptCache` hits
  - **DSpark acceptance:** **`341,956 / 415,223` (`82.35 %`)**

| Task (`terminal-bench@v4.1.0`) | Reward | Total Wall (`min`) | Steps / Tools | Cumulative Input Tok | Generated Output Tok |
|---|---:|---:|---:|---:|---:|
| `bun-sourcemap-leak` | `0.0` | `7.06 m` | `35` / `33` | `1,189,741` | `40,996` |
| **`embedding-drift-monitor`** | **`1.0`** | **`8.17 m`** | **`19` / `17`** | **`356,249`** | **`24,557`** |
| `foodstuff-beta-activity` | `0.0` | `8.95 m` | `23` / `21` | `641,619` | `57,649` |
| `html-js-filter` | `0.0` | `11.79 m` | `14` / `12` | `397,134` | `41,489` |
| `lake-temp-glm` | `0.0` | `7.30 m` | `15` / `13` | `189,660` | `12,424` |
| `mvcc-lsm-compaction` | `0.0` | `9.31 m` | `19` / `18` | `504,779` | `34,814` |
| `react-lead-form` | `0.0` | `16.57 m` | `59` / `57` | `4,432,386` | `103,886` |
| `roy-polymorph-cn` | `0.0` | `4.59 m` | `13` / `11` | `194,306` | `24,443` |
| `session-window-debug` | `0.0` | `6.84 m` | `27` / `31` | `828,663` | `44,334` |
| `telecom-entity-resolution` | `0.0` | `28.82 m` | `101` / `100` | `10,941,003` | `128,809` |
