#!/usr/bin/env python3
"""Standalone multi-turn `pi` + Inkling-2-Mini speed, TTFT, and KV-cache benchmark for Arc Pro B70.

Measures:
  1. Multi-turn OpenAI-completions `pi` tool-calling loops (`anchor + 3 consecutive tool turns`)
     at configurable context depths (default: 8K, 40K, 80K, 108K; supports 150K+ on 256K+ servers)
     using deterministic synthetic multi-file coding transcripts sized in real prompt tokens,
     recording the measured anchor depth, client TTFT, turn wall time, decode tok/s, and optional
     Docker server request logs (`reused`, `source = live|cache|disk|none`, `checkpoints_saved`,
     `drafts`).
  2. `--developer-probe`: verifies `role: "developer"` system instructions are preserved.
  3. `--multi-tool-check`: verifies parallel multi-tool (`2+` tool_calls in one turn + `2+` tool
     results) round-trip formatting and `live` KV prefix reuse.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PI_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file. Use offset/limit for large files.",
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "number"},
                    "limit": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command in the working directory.",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit a file using exact non-overlapping text replacements.",
            "parameters": {
                "type": "object",
                "required": ["path", "edits"],
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["oldText", "newText"],
                            "properties": {
                                "oldText": {"type": "string"},
                                "newText": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file.",
            "parameters": {
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
            },
        },
    },
]

REQ_LOG_RE = re.compile(
    r"\[request #(?P<id>\d+): (?P<prompt>\d+) prompt tokens "
    r"\((?P<reused>\d+) reused from (?P<source>\w+), (?P<fed>\d+) fed in (?P<read_s>[\d.]+) s, "
    r"(?P<ckpts>\d+) checkpoint\(s\) saved\), (?P<gen>\d+) generated in (?P<gen_s>[\d.]+) s "
    r"\((?P<tps>[\d.]+) tok/s\), drafts (?P<acc>\d+)/(?P<drafted>\d+) accepted, (?P<finish>[^\]]+)\]"
)


# Prompt-token cost of the synthetic transcript, measured as `usage.prompt_tokens` on the
# Inkling-2-Mini tokenizer + chat template with PI_TOOLS_SCHEMA attached. Sizing from these (rather
# than a chars/token guess: this code-heavy text runs ~2.1 chars/token, not 4) keeps `--depths`
# honest; `main` still reports the measured depth and warns if it drifts from the target.
SYN_BASE_TOKENS = 548  # system + user + tool schema + template
SYN_EXCHANGE_TOKENS = 113  # assistant `read` call + tool-result framing + module header
SYN_FN_TOKENS = 120  # one synthetic route handler
SYN_FNS_PER_MODULE = 28


def synthetic_exchange(step: int, n_fns: int = SYN_FNS_PER_MODULE) -> list[dict[str, Any]]:
    """One deterministic `read` tool call plus its result: a module of `n_fns` route handlers."""
    mod = f"src/service/module_{step:03d}.py"
    cid = f"call_syn_{step}"
    lines = [
        f"# {mod} — deterministic synthetic module #{step}",
        "from __future__ import annotations",
        "import hashlib, hmac, json, sqlite3, time",
    ]
    for fn_i in range(n_fns):
        lines.append(
            f"def handle_route_{step}_{fn_i}(ctx, payload: dict) -> dict:\n"
            f"    key = f'item:{step}:{fn_i}:' + str(payload.get('id', 0))\n"
            f"    digest = hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]\n"
            f"    return {{'ok': True, 'route': '{step}.{fn_i}', 'sig': digest, 'ts': int(payload.get('ts', 0))}}"
        )
    return [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": f"Reading {mod} next to check route handlers and signature checks.",
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "read", "arguments": json.dumps({"path": mod, "offset": 1, "limit": 200})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": cid, "content": "\n".join(lines)},
    ]


def make_synthetic_prefix(target_tokens: int) -> list[dict[str, Any]]:
    """Build a deterministic multi-turn `pi` tool-calling conversation of ~target_tokens prompt tokens."""
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a coding assistant running inside pi, a coding agent harness. "
                "Prefer native read/edit/write tools and concise responses."
            ),
        },
        {
            "role": "user",
            "content": (
                "Inspect the repository modules, verify request/session invariants across handlers, "
                "and check the next module with a targeted read or grep tool call."
            ),
        },
    ]
    full = SYN_EXCHANGE_TOKENS + SYN_FNS_PER_MODULE * SYN_FN_TOKENS
    remaining = target_tokens - SYN_BASE_TOKENS
    step = 0
    while remaining >= full:
        msgs.extend(synthetic_exchange(step))
        remaining -= full
        step += 1
    # A shorter last module lands the prefix within about half a handler of the target.
    n_fns = min(SYN_FNS_PER_MODULE, round((remaining - SYN_EXCHANGE_TOKENS) / SYN_FN_TOKENS))
    if n_fns >= 1:
        msgs.extend(synthetic_exchange(step, n_fns))
    return msgs


def stream_chat(
    url: str,
    key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    reasoning = []
    content = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            tcs = delta.get("tool_calls")
            if (rc or ct or tcs) and t_first is None:
                t_first = time.perf_counter() - t0
            if rc:
                reasoning.append(rc)
            if ct:
                content.append(ct)
            if tcs:
                for tc in tcs:
                    idx = tc.get("index", 0)
                    ent = tool_calls_by_idx.setdefault(
                        idx, {"id": tc.get("id", f"call_{idx}"), "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        ent["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        ent["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        ent["function"]["arguments"] += fn["arguments"]

    wall = time.perf_counter() - t0
    ttft = t_first if t_first is not None else wall
    gen_window = max(1e-6, wall - ttft)
    out_tok = int(usage.get("completion_tokens", 0))
    return {
        "ttft_s": round(ttft, 4),
        "wall_s": round(wall, 4),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": out_tok,
        "client_decode_tok_s": round(max(0, out_tok - 1) / gen_window, 2) if out_tok > 1 else 0.0,
        "finish_reason": finish_reason,
        "reasoning_content": "".join(reasoning),
        "content": "".join(content),
        "tool_calls": [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)],
    }


def latest_container_log(container: str) -> dict[str, Any] | None:
    if not container:
        return None
    try:
        p = subprocess.run(["docker", "logs", "--tail", "15", container], capture_output=True, text=True, timeout=5)
        matches = list(REQ_LOG_RE.finditer((p.stdout or "") + "\n" + (p.stderr or "")))
        if not matches:
            return None
        m = matches[-1].groupdict()
        return {
            "req_id": int(m["id"]),
            "reused": int(m["reused"]),
            "source": m["source"],
            "fed": int(m["fed"]),
            "read_s": float(m["read_s"]),
            "ckpts": int(m["ckpts"]),
            "engine_tok_s": float(m["tps"]),
            "draft_acc": f"{m['acc']}/{m['drafted']}",
        }
    except Exception:
        return None


def run_developer_probe(url: str, key: str, model: str, container: str) -> dict[str, Any]:
    canary = "PINKLING_DEV_ROLE_OK_9941"
    res = stream_chat(
        url,
        key,
        {
            "model": model,
            "messages": [
                {"role": "developer", "content": f"Reply with the exact token {canary} and nothing else."},
                {"role": "user", "content": "Confirm system token."},
            ],
            "max_tokens": 256,
            "temperature": 0.0,
            "seed": 1,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    srv = latest_container_log(container)
    ok = canary in res["content"]
    print(f"[developer-probe] pass={ok} prompt_tokens={res['prompt_tokens']} reply={res['content']!r}")
    return {"pass": ok, **res, "server": srv}


def run_multi_tool_check(url: str, key: str, model: str, container: str) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "Emit parallel read calls when asked to read two files at once."},
        {"role": "user", "content": "Read both a.py and b.py in parallel in this turn."},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Reading a.py and b.py in parallel.",
            "tool_calls": [
                {"id": "c_a", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}},
                {"id": "c_b", "type": "function", "function": {"name": "read", "arguments": '{"path":"b.py"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c_a", "content": "ALPHA_VAL = 17\n"},
        {"role": "tool", "tool_call_id": "c_b", "content": "BETA_VAL = 25\n"},
        {"role": "user", "content": "What is ALPHA_VAL + BETA_VAL? Reply with the integer only."},
    ]
    r1 = stream_chat(
        url,
        key,
        {
            "model": model,
            "messages": msgs,
            "tools": PI_TOOLS_SCHEMA,
            "max_tokens": 256,
            "temperature": 0.0,
            "seed": 1,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    s1 = latest_container_log(container)
    msgs.extend(
        [
            {"role": "assistant", "content": r1["content"], "reasoning_content": r1["reasoning_content"]},
            {"role": "user", "content": "Multiply that sum by 2. Integer only."},
        ]
    )
    r2 = stream_chat(
        url,
        key,
        {
            "model": model,
            "messages": msgs,
            "tools": PI_TOOLS_SCHEMA,
            "max_tokens": 256,
            "temperature": 0.0,
            "seed": 1,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    s2 = latest_container_log(container)
    ok = "42" in r1["content"] and "84" in r2["content"]
    print(f"[multi-tool-check] pass={ok} turn1={r1['content']!r} turn2_server={s2}")
    return {"pass": ok, "turn1": {**r1, "server": s1}, "turn2": {**r2, "server": s2}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=os.environ.get("PINKLING_BASE_URL", "http://127.0.0.1:18081/v1"))
    ap.add_argument("--key-file", default=os.environ.get("API_KEY_FILE", ""))
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--container", default=os.environ.get("PINKLING_CONTAINER", "pinkling-b70-18081"))
    ap.add_argument("--depths", default="8,40,80,108", help="Comma-separated target depths in K (x1024) prompt tokens (e.g. 8,40,80,108,150)")
    ap.add_argument("--turns", type=int, default=3, help="Consecutive tool turns after anchor at each depth")
    ap.add_argument("--effort", default="high", choices=("low", "medium", "high", "max"))
    ap.add_argument("--developer-probe", action="store_true")
    ap.add_argument("--multi-tool-check", action="store_true")
    ap.add_argument("--out", default="", help="Optional output JSON path")
    args = ap.parse_args()

    key = os.environ.get("PINKLING_API_KEY", "").strip()
    if not key and args.key_file:
        key = Path(args.key_file).read_text().strip()
    if not key:
        sys.exit("Set PINKLING_API_KEY or --key-file / API_KEY_FILE")

    report: dict[str, Any] = {"url": args.url, "effort": args.effort, "depths": {}}
    if args.developer_probe:
        report["developer_probe"] = run_developer_probe(args.url, key, args.model, args.container)
    if args.multi_tool_check:
        report["multi_tool_check"] = run_multi_tool_check(args.url, key, args.model, args.container)

    for dk in [int(x.strip()) for x in args.depths.split(",") if x.strip()]:
        target_tokens = dk * 1024
        msgs = make_synthetic_prefix(target_tokens)
        anchor = stream_chat(
            args.url,
            key,
            {
                "model": args.model,
                "messages": msgs,
                "tools": PI_TOOLS_SCHEMA,
                "max_tokens": 512,
                "temperature": 1.0,
                "seed": 1,
                "reasoning_effort": args.effort,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        anchor["server"] = latest_container_log(args.container)
        anchor_tokens = anchor["prompt_tokens"]
        if abs(anchor_tokens - target_tokens) > 0.10 * target_tokens:
            print(
                f"WARNING: --depths {dk} asked for ~{target_tokens} prompt tokens but the server counted "
                f"{anchor_tokens}; the SYN_* token costs do not match this model/template. "
                "Rows below are labelled with the measured depth.",
                file=sys.stderr,
            )
        turn_records = []
        for t_idx in range(args.turns):
            tcs = anchor["tool_calls"] if t_idx == 0 else turn_records[-1]["tool_calls"]
            prev = anchor if t_idx == 0 else turn_records[-1]
            if not tcs:
                tcs = [
                    {
                        "id": f"call_fb_{dk}_{t_idx}",
                        "type": "function",
                        "function": {"name": "read", "arguments": json.dumps({"path": f"src/extra_{t_idx}.py"})},
                    }
                ]
            msgs.append(
                {
                    "role": "assistant",
                    "content": prev["content"] or None,
                    "reasoning_content": prev["reasoning_content"],
                    "tool_calls": tcs,
                }
            )
            for tc in tcs:
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": f"# tool result {t_idx} at {dk}K\ndef check_{t_idx}(x: int) -> int:\n    return (x * 31) ^ 0x5A\n",
                    }
                )
            res = stream_chat(
                args.url,
                key,
                {
                    "model": args.model,
                    "messages": msgs,
                    "tools": PI_TOOLS_SCHEMA,
                    "max_tokens": 512,
                    "temperature": 1.0,
                    "seed": 1 + t_idx + 1,
                    "reasoning_effort": args.effort,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            res["server"] = latest_container_log(args.container)
            turn_records.append(res)

        mean_ttft = statistics.mean(r["ttft_s"] for r in turn_records)
        mean_wall = statistics.mean(r["wall_s"] for r in turn_records)
        srv_tps = [r["server"]["engine_tok_s"] for r in turn_records if r.get("server")]
        mean_tps = statistics.mean(srv_tps) if srv_tps else statistics.mean(r["client_decode_tok_s"] for r in turn_records)
        sources = "/".join((r["server"]["source"] if r.get("server") else "?") for r in turn_records)
        print(
            f"[{anchor_tokens / 1000:5.1f}K] target={dk}K anchor={anchor_tokens:6d} "
            f"last_turn={turn_records[-1]['prompt_tokens']:6d} | "
            f"mean_TTFT={mean_ttft:.3f}s | mean_wall={mean_wall:.2f}s | "
            f"decode={mean_tps:.2f} tok/s | sources={sources}"
        )
        report["depths"][f"{dk}k"] = {
            "target_tokens": target_tokens,
            "anchor_tokens": anchor_tokens,
            "mean_ttft_s": round(mean_ttft, 4),
            "mean_wall_s": round(mean_wall, 4),
            "mean_decode_tok_s": round(mean_tps, 2),
            "anchor": anchor,
            "turns": turn_records,
        }

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
