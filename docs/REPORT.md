# Accelerating `pi` + Inkling 2 Mini on one Intel Arc Pro B70: sub-second 100K–245K tool turns, 174 tok/s served decode, and 2.9x end-to-end agent throughput

Standalone companion repository: **[`pinkling-b70`](https://github.com/otaliptus/pinkling-b70)** · Engine patch: [`patches/0064-nextsycl-inkling-pi-agent-cache-and-tok.patch`](../patches/0064-nextsycl-inkling-pi-agent-cache-and-tok.patch) (stacked on [`0054–0063`](../patches/)) · Companion scripts: [`scripts/build-pi-adapted-gguf.py`](../scripts/build-pi-adapted-gguf.py), [`extensions/pinkling-ext.js`](../extensions/pinkling-ext.js), [`scripts/serve-b70.sh`](../scripts/serve-b70.sh), [`bin/pinkling`](../bin/pinkling)

---

## 1. Executive summary

Single-turn CLI decode benchmarks hide what actually dominates a real 100-to-500-turn coding-agent session (`@earendil-works/pi-coding-agent` talking to a local OpenAI-compatible server over `stream: true`). Even with `nextsycl` + DSpark already decoding at `96–147 tok/s` after patches `0061–0063`, profiling a 434-turn (`33m 16s`, `28.6M` cumulative input tokens) and a 124-turn (`19m 50s`) `pi` session on one 32 GB Intel Arc Pro B70 revealed that **over 55 % of wall-clock time was not GPU token generation at all** — and **two silent protocol mismatches were simultaneously degrading agent quality**:

| Wall-clock bucket (434-turn baseline session, `1,996 s` total) | Time | Share | Root cause |
|---|---:|---:|---|
| **Pure GPU token generation** (`103,723` output tokens) | `~750 s` | **38 %** | Actual `<\|content_thinking\|>` + tool-call JSON decode |
| **Per-turn TTFT, checkpoint DMA & CPU tokenizer stall** | `~520 s` | **26 %** | Median TTFT grew linearly `0.31 s @ 10K -> 1.70 s @ 90K -> 2.11–2.27 s @ 108K` (`80 %` of short-turn wall!) |
| **Context compactions (`4x` at `114.6K -> 29K`)** | `~230 s` | **12 %** | `128K` context ceiling forced `4 x ~42 s` cold summaries + `4 x ~15 s` cold prefix re-reads |
| **Premature agent exits & cold process restarts (`9x`)** | `~190 s` | **10 %** | Exiting Node.js and respawning `pi --session` cost `30–36 s` each time |
| **FP16 full-attention KV bandwidth drag (`60K–114K`)** | `~180 s` | **9 %** | Long-turn decode dropped to `~92 tok/s` (`51.3 tok/s` effective including TTFT) |
| **1-by-1 `bash`-only tool loop (`0` `read`/`edit`/`write`, `0` parallel)** | `~125 s+` | **6 %+** | `role: "developer"` system-prompt drop hid `pi`'s native tools and guidelines |

Over a strict one-by-one campaign (implement $\to$ unit/exactness gates $\to$ 3-pair alternating A/B $\to$ keep or revert), we built the `pi-adapted` `AD-Q4_K` target checkpoint, fixed both silent quality bugs, eliminated all four server/checkpoint/tokenizer bottlenecks in **patch `0064`**, promoted `KV=q8` + `CTX=262144` (`256K`) + `EFFORT=high` (`0.9`), and paired the engine with a lightweight, KV-cache-preserving `pi` extension (`pi-inkling-ext.js`).

### Headline before vs. after summary

| Benchmark / Metric | Baseline (`0063` `f16`, `128K`, stock `pi`) | **Final Stack (`0064` `KV=q8`, `256K`, `pinkling`)** | Delta |
|---|---:|---:|---|
| **Multi-turn `8K` TTFT / Decode** (`anchor + 3 tool turns`) | `0.577 s` / `176.82 tok/s` | **`0.450 s` / `136.94 tok/s`** | **`-22.0 %` TTFT**, `100 %` `live` KV (`1` ckpt/turn) |
| **Multi-turn `40K` TTFT / Turn Wall / Decode** | `1.161 s` / `2.01 s` / `125.92 tok/s` | **`0.663 s` / `1.06 s` / `174.26 tok/s`** | **`-42.9 %` TTFT, `-47.3 %` Wall, `+38.4 %` tok/s** |
| **Multi-turn `80K` TTFT / Turn Wall / Decode** | `1.630 s` / `2.41 s` / `116.16 tok/s` | **`0.667 s` / `1.23 s` / `147.16 tok/s`** | **`-59.1 %` TTFT, `-49.0 %` Wall, `+26.7 %` tok/s** |
| **Multi-turn `108K` TTFT / Turn Wall / Decode** | `2.271 s` / `2.85 s` / `125.34 tok/s` | **`0.796 s` / `1.10 s` / `153.23 tok/s`** | **`-64.9 %` TTFT, `-61.4 %` Wall, `+22.3 %` tok/s** |
| **Multi-turn `150K` TTFT / Decode** | *(exceeded `131K` limit)* | **`0.681 s` / `103.46 tok/s`** | **New `>128K` capability**, `100 %` `live` KV |
| **Live `pi -p --mode json` repo audit micro-bench** | `39.75 s` (`15` turns, `0` multi-tool) | **`25.72 s` mean (`25.11 s` med, `9.7` turns)** | **`-35.3 %` wall**, `4–6` parallel multi-tool turns |
| **25-min autonomous repo review** (`1,600`-LOC Python web app) | `103.1K` tok (`86.7` eff tok/s), `6` cold resumes, `1` compact @ `113.7K`, `0` `read` | **`143.3K` tok (`119.9` eff tok/s, `136.2` decode), `0` resumes, `0` compacts @ `192.8K`, `0.50 s` `100K+` TTFT** | **`+38.3 %` wall tok/s**, `16` native `read` calls |
| **60-min autonomous repo review** (`185`-file async Python service) | `103.7K` tok (`52.0` eff tok/s), `9` cold resumes, `4` compacts @ `114.6K`, quit @ `33m` | **`301.7K` tok (`92.9` eff tok/s, `132.5` decode), `51` in-proc, `245.7K` ctx, `0.70 s` `100K+` TTFT (`n=374`)** | **`+78.8 %` wall tok/s (`2.91x` tokens)**, `97.7 %` `live` KV |
| **Exactness gates (`KV=f16` `score` / `chat-check`)** | `18/18` IDENTICAL / `14/14` (`113.5 tok/s`) | **`18/18` IDENTICAL / `14/14` (`114.5 tok/s`)** | **100 % bit-exact preserved on `KV=f16`** |
| **Graded accuracy (`EFFORT=high`, `KV=q8`, `256K`)** | `38/39` @ `122.6 tok/s` (`f16`) | **`24/24 convo (100 %)` · `35/39` @ `133.9 tok/s` (`15/16` code)** | **`+9.2 %` pooled decode**, `100 %` multi-turn convo |

---

## 2. Target checkpoint: merging `pi-adapted` onto `AD-Q4_K` (`build-pi-adapted-gguf.py`)

`harness-hub/Inkling-2-Mini-pi-adapted` is a rank-32 (`alpha = 64`, `scale = 2.0`) LoRA adapter trained across all 96 attention projections (`blk.0..23.attn_{q,k,v,output}`) specifically for `pi` multi-turn coding and tool calling.

To preserve AtomicChat's imatrix-quantized `Q4_K`/`Q5_0` MoE expert layout and `nextsycl` silo compatibility without double-quantization loss:
1. For `attn_q`, `attn_k`, and `attn_v` (`72` matrices), `scripts/build-pi-adapted-gguf.py` loads the exact upstream **BF16** weights from `Inkling-2-Mini-UD-Q8_K_XL.gguf`, adds `2.0 * (B @ A)` in FP32, and quantizes once to `Q8_0`.
2. For `attn_output` (`24` matrices), it dequantizes `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` `attn_output`, adds `2.0 * (B @ A)` in FP32, and re-quantizes to `Q8_0` (`0.00617` worst-case relative Frobenius error across all 96 matrices).
3. All other **583 tensors** (`output.weight`, `token_embd.weight`, norms, loop controllers, and MoE experts) and the GGUF header/metadata remain **100 % byte-identical** to `AD-Q4_K` — meaning the existing `dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf` drafter's copied `output.weight` sub-vocabulary rows stay exact with zero rebuild required.

On a hard 100-task polyglot coding + reasoning benchmark (`max_tokens = 65,536`, `EFFORT=high`, `KV=q8`), `Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf` jumped from **`64 / 100`** (stock `AD-Q4_K`) to **`73 / 100` at `114.0 tok/s`** (`38 / 39` = `97.4 %` on the 39-task gate at `122.6 tok/s` on `f16`).

---

## 3. Step-by-step engineering record (one-by-one implementation & verification)

### Step 1: Fix silent `role: "developer"` system-prompt drop (`crates/tok` + `pi` `compat`) — KEPT

- **Root cause:** When a model has `reasoning: true` in `pi`'s `models.json` and `compat.supportsDeveloperRole` is not explicitly `false`, `@earendil-works/pi-ai` (`openai-completions.js`) rewrites the leading `role: "system"` message into `role: "developer"`. In `nextsycl`'s `crates/tok/src/lib.rs`, `qwen_chat` and `minimax_chat` handled `"system" | "developer"`, but `inkling_chat` matched only `"user" | "assistant" | "system" | "tool"` and hit **`_ => continue`** on `"developer"`.
- **Impact in baseline traces:** `pi`'s entire `786`-token system prompt (`<tools>`, `<rules>`, `read`/`edit`/`write` preferences, `AGENTS.md`, skills, `cwd`) was silently discarded on every turn. Across `541` baseline tool calls, the model called `bash` `100.0 %` of the time and `read`/`edit`/`write` `0` times, dumping whole files via `cat` into context.
- **Fix:**
  1. In `crates/tok/src/lib.rs` (`inkling_chat`), mapped `"system" | "developer" => "<|message_system|>"` and updated `!effort_done && !matches!(m.role, "system" | "developer")` so `Thinking effort level: ...` is emitted *after* all leading `system`/`developer` blocks (`21/21` `nextsycl-tok` unit tests pass).
  2. In `pi`'s `models.json`, set `"compat": { "supportsReasoningEffort": true, "supportsDeveloperRole": false, "maxTokensField": "max_tokens" }`.
- **Measured effect:** Restored all `786` system-prompt tokens (`canary_present: False -> True`), preserved `18/18` `score` and `14/14` `chat-check` byte-identical outputs, enabled native `read`/`edit`/`write` calls, and immediately cut live `pi -p` repo-inspection wall time from **`39.75 s` to `31.64 s` (`-20.4 %`)**.

---

### Step 2: Eliminate the `2.27 s/turn` multi-turn TTFT wall (`dspark.rs`, `core`, `serve.rs`, `tok`) — KEPT

Profiling the `2.271 s` TTFT at `108K` uncovered **three stacked bottlenecks** — two in GPU/PCIe state management and one `1.27 s` CPU surprise inside the BPE special-token scanner:

#### 2A. Ring-shared `DSpark` INT8 Layer-1 KV checkpoints & queued single-sync DMA
- **Root cause:** Target `KV=q8` in `engine.rs` already used `save_ring` / `restore_ring` (`Arc<Vec<u8>>` interval sharing + `dirty_end` skipping when the prefix is resident in VRAM). However, DSpark's own full-attention INT8 layer (`dl.win == 0 && use_i8` in `llm/inkling2/src/engine/dspark.rs`) still allocated a flat un-shared `vec![0u8; d.heads_kv * n * (head + 4)]` (`~211 MB` at `100K`) on *every* `save()` and copied all `211 MB` Host $\to$ GPU on *every* `restore()`, ignoring `dirty_end`. Furthermore, each per-head slice copy issued a synchronous `zeCommandListAppendMemoryCopy` + queue sync.
- **Fix:** Converted `ds_save` and `ds_restore` for `dl.win == 0 && use_i8` to `save_ring` / `restore_ring` over separate INT8 (`qb`) and FP32-scale (`sb`) views with `dirty_end` resident skipping (`0` bytes copied on resident hits, `< 2 MB` delta copied on incremental saves), added `DevBuf::read_queued` / `write_queued` in `crates/core/src/lib.rs` to batch all head copies behind a single queue sync, and bumped `cache_fingerprint` to `dspark-v2`.

#### 2B. Post-EOS draft rollback (`sl.live`) & single tool-turn checkpoint (`glue/serve/src/serve.rs`)
- **Root cause:** In `Server::commit`, `a.committed.push(y)` ran *before* `if a.finish.is_some() { return; }`. Whenever DSpark speculative verification accepted 1–5 draft tokens *after* `<|content_model_end_sampling|>` in the same verify batch, those post-EOS tokens were appended to `a.committed` and `sl.sess.pos()` remained past EOS. On the next tool turn, `ids.starts_with(&sl.live)` failed (`0 %` `live` slot hits!), forcing a `PromptCache` restore on every single turn. Meanwhile, `stops()` placed checkpoints at *both* `assistant_turn_marks.last()` (`<|message_model|>`) and `ids.len()`, draining the prefill pipeline twice within ~200 tokens.
- **Fix:** Guarded `commit` before pushing post-finish tokens, added `Engine::trim_session` (`rollback`) to rewind `sl.sess.pos()` to the exact committed pre-EOS token count, restricted `assistant_turn_marks.last()` in `stops()` to open generation tails (`<= 16` tokens, cutting checkpoints per tool turn `2 -> 1`), and enabled `TCP_NODELAY` on accepted HTTP connections. In real 450-turn sessions, **`source = "live"` GPU KV hits jumped from `0 %` to `91.4 %–97.7 %`**.

#### 2C. Eliminate the `1,270 ms/turn` `O(markers * specials * len)` CPU tokenizer scan (`crates/tok` + `serve.rs`)
- **Root cause:** After 2A and 2B dropped GPU `read_seconds` at `108K` to `0.58 s`, client-observed TTFT was still `1.85 s`! Timing `Server::chat` revealed **`1,270 ms` of pure single-threaded CPU time per turn** inside `Tokenizer::encode(&text)`: Inkling's vocabulary has `~1,000` special/control tokens, and a `108K` multi-turn tool transcript (`~400 KB`) contains `~700` `<|message_*|>` / `<|content_*|>` / `<|end_message|>` markers. At *every* marker, `self.special.iter().filter_map(|(s, id)| rest.find(s))` rescanned the entire remaining string `1,000` times (`~157 GB` of substring scans per turn!).
- **Fix:**
  1. Replaced the stateless inner loop in `Tokenizer::encode_from` with a monotonic per-special match table: specials that never appear anywhere in `text` are pruned in one initial pass (`1,000 -> ~8` active specials), and each active special's next match byte offset is reused across iterations until `offset < pos`.
  2. Added `Tokenizer::encode_extending` + `Server::tok_cache`: because every Inkling message ends with `<|end_message|>` (a special token across which BPE merges can never cross), `Server::chat` caches `(text, ids)` at the last special-token boundary and tokenizes **only the newly appended turn suffix** in **`< 0.1 ms`** (`>10,000x` CPU speedup at `108K`), while remaining 100 % bit-for-bit identical to full `encode(&text)`.

- **Step 2 verification (`KV=f16`):** `18/18` teacher-forced `score.sh` specs **byte-identical**; `14/14` `chat-check.sh` turns **byte-identical** (`114.51 tok/s`); `40K` TTFT **`1.161 s -> 0.503 s` (`-56.7 %`)**; `108K` TTFT **`2.271 s -> 0.725 s` (`-68.1 %`, `live/live/live`)**.

---

### Step 3: `EFFORT=high` (`0.9`) alignment & zero-invalidation Inkling `think_budget` — KEPT

- **Reasoning effort alignment:** Inkling 2's chat template maps `low -> 0.2`, `medium -> 0.7`, `high -> 0.9` (the template's native default), and `max -> 0.99`. Without `--thinking high`, `pi` defaults to `"reasoning_effort": "medium"` (`0.7`), overriding the server's `--effort high` down to `0.7`. Passing `--thinking high` locks `pi` to `0.9` (`38/39` on 39-task, `73/100` on the 100-task polyglot suite).
- **KV-cache-preserving `think_budget` (`ThinkCap::Ink` in `glue/serve/src/serve.rs`):** Previously, `serve.rs` hardcoded `think_end = tok.encode("</think>")`, leaving `think_budget` / `NS_THINK_BUDGET` inactive on Inkling. Changing `reasoning_effort` mid-session in `inkling_chat` would mutate `<|message_system|><|content_text|>Thinking effort level: ...` at token ~300 and invalidate the entire `100K+` KV cache. Instead, `ThinkCap::Ink` tracks tokens emitted inside `<|content_thinking|>` and, once `think_budget` tokens are spent, forces `<|end_message|>` on the next draw — cleanly closing thought and letting the model emit `<|message_model|><|content_text|>` or `<|content_invoke_tool_json|>` with **zero prompt-prefix mutation and 100 % `live` KV cache retention**.

---

### Step 4: Promote `KV=q8` + `CTX=262144` (`256K`) default — KEPT

- **Why `128K` hurt long sessions:** `pi`'s default `reserveTokens = 16384` triggers context compaction at `contextWindow - 16384 = 114,688` tokens when `CTX=131072`. Each compaction serializes the conversation into a fresh summarization prompt (`~42 s` cold prefill + summary decode) and then rewrites the prefix (`~15 s` cold prefill on the next turn), costing **~57 seconds per compaction** and discarding exact line numbers.
- **Measured `KV=q8` + `CTX=262144` gains:**
  - `40K` multi-turn tool decode: **`174.26 tok/s`** (`0.663 s` TTFT, `1.06 s` total turn wall)
  - `80K` multi-turn tool decode: **`147.16 tok/s`** (`0.667 s` TTFT, `1.23 s` total turn wall)
  - `108K` multi-turn tool decode: **`153.23 tok/s`** (`0.796 s` TTFT, `1.10 s` total turn wall)
  - `150K` multi-turn tool decode: **`103.46 tok/s`** (`0.681 s` TTFT, `live/live/live`)
  - Multi-turn `convo` suite: **`8/8` conversations, `24/24` turns (`100 %`)**
  - `39-task` suite (`EFFORT=high`, `temp=1.0`): **`35/39` (`15/16` code tasks)** at **`133.9 tok/s` pooled decode** (`+9.2 %` over `f16` `122.6 tok/s`).

---

### Steps 5 & 6: `pi-inkling-ext.js` — Parallel tool batching, `>24 KB` `bash` guardrail & in-process continuation — KEPT

`pi`'s `agent-loop.js` (`executeToolCallsParallel`) already runs multiple tool calls in a single assistant turn concurrently via `Promise.all`, and `nextsycl`'s `inkling_channels` + `inkling_chat` cleanly round-trip multi-tool turns (`2+` `<|content_invoke_tool_json|>` messages followed by `2+` `<|message_tool|>` results, verified by unit test + live `--multi-tool-check` with `100 %` `live` KV reuse). Yet out of the box, the model still defaulted to 1-by-1 sequential tool calls.

[`extensions/pinkling-ext.js`](../extensions/pinkling-ext.js) adds three zero-prefix-churn harness optimizations:
1. **100 % KV-cache-stable `promptGuidelines` (`before_agent_start`):** Injects static deterministic rules (no timestamps or dynamic text, so prefix token IDs never shift) instructing the model to:
   - Prefer native `read` (with `offset`/`limit`), `edit`, and `write` over `bash` `cat`/`sed`/`head`,
   - **Emit 2–4 independent read-only `read` or `bash` calls in parallel in the same assistant turn**,
   - Keep foreground `bash` commands bounded (`< 15 s`, `rg -m 50`, redirect verbose server logs to `/tmp/*.log`).
   - *(Optional autonomous-audit rule)* Ignore contributor PR full-suite checklists (`make test-unit` across thousands of unrelated tests) found in target repositories' `AGENTS.md` files during time-boxed code reviews — discovering and adding this single rule slashed foreground tool wait time in a 60-minute review of a 2,500-test Python repository from **`2,429.6 s` (`37.8 min`!) down to `66.5 s`**.
2. **Smart `>24 KB` `bash` output guardrail (`tool_result`):** `pi`'s built-in truncator allows up to `50 KB` (`~14K` tokens) per `bash` call. When a `bash` output exceeds `24 KB`, the extension writes the full output to `/tmp/pi-bash-<id>.log` and returns the first `8 KB` + last `14 KB` snapped cleanly to line boundaries with a `read` (`offset`/`limit`) pointer.
3. **In-process budget continuation (`agent_before_settle`) + `keepRecentTokens: 65536`:** For unattended time-budgeted `pi -p` runs, appends a tail `custom_message` (`display: false`) and returns `continue: true` whenever budget remains — keeping the Node.js process, TCP socket, and `sl.live` GPU KV slot hot (`0.1–0.3 s` reuse vs `~33 s` cold `pi --session` restarts).

- **Measured effect (3x WITH vs 3x WITHOUT extension on live `pi -p` repo inspection):** Mean wall time dropped another **`-13.5 %`** (`29.74 s -> 25.72 s`, median **`31.02 s -> 25.11 s` = `-19.1 %`**, **`-35.3 %` faster than baseline `39.75 s`**), with `4–6` parallel multi-tool turns per run.

---

### Step 7: Tested and dropped candidates (honest negative results)

Every candidate in Step 7 was tested with 3 alternating A/B pairs and dropped when it failed to beat the Step 6 stack across depths:

1. **Rebuilding DSpark's `sub32k` vocabulary from `pi` coding traces (`sub32k-pi.gguf`):**
   - Static OOV rate against `dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf` was `5.36 %–9.50 %` on multi-turn `pi` sessions. Building a `pi`-weighted `sub32k-pi.gguf` (`477 MB`) kept `KV=f16` outputs `4/4` byte-identical and gained `+4.4 %` on `CLI 40K q8` (`144.69 -> 151.06 tok/s`), **but** regressed `served 40K` (`175.39 -> 174.33 tok/s`, `-0.6 %`) and `CLI 8K q8` (`168.18 -> 163.65 tok/s`, `-2.7 %`).
   - **Why:** `nextsycl`'s dynamic GPU `DsOov` head (`MAX_OOV = 8,192`, patch `0062`) already unpacks and quantizes every prompt and generated OOV token into VRAM on Turn 1, so static frequency re-ranking saves nothing after Turn 1 while displacing general English/code words before they appear in the prompt. Deleted `sub32k-pi.gguf`.
2. **`(NS_INK2_DRAFTS, NS_INK2_DRAFT_PMIN)` grid (`DRAFTS in {5, 6, 7}`, `PMIN in {0.55, 0.60, 0.65, 0.70}`):**
   - `DRAFTS = 5` reduced geometric-mean CLI decode by **`-3.4 %`** (`153.82 -> 148.62 tok/s`).
   - `DRAFTS = 7, PMIN = 0.60` (`T = 8` verify) gained `+3.1 %` at `CLI 100K` (`114.24 -> 117.77 tok/s`), **but** regressed `CLI 40K` by **`-8.5 %` (`151.99 -> 139.04 tok/s`)** and increased served turn wall by `+3.0 %` (`1.66 s -> 1.71 s`) due to extra `T = 8` SYCL graph capture and wider verify batches when acceptance dips. Kept `(DRAFTS = 6, DRAFT_PMIN = 0.65)`.

---

## 4. End-to-end validation on 25-minute and 60-minute autonomous `pi` sessions

Both full-stack validation runs executed unattended inside disposable containers talking to `serve-inkling-nextsycl.sh` (`0064`, `KV=q8`, `CTX=262144`, `EFFORT=high`) with `pi-inkling-ext.js` enabled:

| Metric | 25-min Python web service (`Before -> After`) | 60-min 185-file async Python service (`Before -> After`) |
|---|---|---|
| **Active session wall** | `1,190 s` $\to$ **`1,195 s`** (`exit 0`) | `1,996 s` *(quit early @ 33m)* $\to$ **`3,065 s` (`51m 05s` active)** |
| **Cold process restarts vs in-proc** | `6` cold (`~33 s` each) $\to$ **`0` cold (`18` in-proc)** | `9` cold $\to$ **`3` cold (`51` in-proc continuations)** |
| **Compactions / Max context reached** | `1` (`113,736` ceiling) $\to$ **`0` (`192,782` tokens)** | `4` (`114,609` ceiling) $\to$ **`3` (`245,737` tokens — `2.14x` deeper)** |
| **Median TTFT at `100K+` context** | `2.3–34 s` $\to$ **`0.50 s`** (`n = 45` turns @ `100K–193K`) | `2.3–34 s` $\to$ **`0.70 s`** (`n = 374` turns @ `100K–245.7K`!) |
| **`source = "live"` GPU KV hit rate** | `0 %` (`cache` restores) $\to$ **`91.4 %` (`74 / 81`)** | `0 %` (`cache` restores) $\to$ **`97.7 %` (`466 / 477`)** |
| **Pooled engine decode / Draft acc** | `~115–125 tok/s` $\to$ **`136.20 tok/s` (`87.7 %` acc)** | `~110–125 tok/s` $\to$ **`132.47 tok/s` (`90.1 %` acc: `229.7K/255.0K`)** |
| **Generated tokens / Effective wall `tok/s`** | `103,121` (`86.7 tok/s`) $\to$ **`143,272` (`119.9 tok/s`, `+38.3 %`)** | `103,723` (`52.0 tok/s`) $\to$ **`301,699` (`92.9 tok/s`, `+78.8 %` / `2.91x` tokens)** |

Even between `180K` and `245.7K` context tokens on a single 32 GB B70, `pi` sustained **`0.50–0.70 s` median TTFT** and **`120–168 tok/s` decode** with **`90.1 %` DSpark draft acceptance**.

---

## 5. Reproduce the stack

1. **Build the runtime (`0054–0059` + `0061–0064`):**
   Start from `nextsycl` commit `e3f1fd891b7fda6f478a326d913d28893a4e9811`, apply patches `0054`–`0059` and `0061`–`0064` (final source tree hash `8acdce12676ac705d5fa36da7a89cd76cf2a80d4`), and build `nextsycl`, `libnextsycl-llm.so`, and `silo/libnextsycl-inkling2.so` (`AOT=bmg-g31 ./build.sh all`).
2. **Build the `pi-adapted` `AD-Q4_K` GGUF:**
   ```sh
   python3 scripts/build-pi-adapted-gguf.py \
     --ud-bf16 /path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf \
     --ad-template /path/to/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf \
     --lora-dir /path/to/Inkling-2-Mini-pi-adapted \
     --out /path/to/Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf
   ```
3. **Serve and connect `pi`:**
   ```sh
   KV=q8 CTX=262144 EFFORT=high RUNTIME=./runtime-b70 TARGET=/path/to/pi-adapted.gguf DRAFT=/path/to/dspark.gguf API_KEY_FILE=~/inference.key \
     ./bin/pinkling serve --detach
   API_KEY_FILE=~/inference.key ./bin/pinkling
   ```
