#!/usr/bin/env python3
"""Merge harness-hub/Inkling-2-Mini-pi-adapted LoRA (r=32, alpha=64) into AD-Q4_K GGUF layout.

Applies the exact FP32 LoRA delta (alpha/r * B @ A) across all 96 attention projections
(blk.0..23.attn_{q,k,v,output}):
  - attn_q, attn_k, attn_v: exact upstream BF16 (from UD-Q8_K_XL) + delta -> Q8_0
  - attn_output: AD-Q4_K template attn_output + delta -> Q8_0
All 583 other tensors (including output.weight, token_embd.weight, and imatrix MoE experts)
and GGUF header/metadata remain 100% byte-identical to the AD-Q4_K template.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import dequantize, quantize

PROJ_MAP = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
}


def load_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + n])
    off = 8 + n
    out: dict[str, np.ndarray] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        assert info["dtype"] == "F32", (k, info["dtype"])
        a, b = info["data_offsets"]
        out[k] = np.frombuffer(raw[off + a : off + b], dtype=np.float32).reshape(info["shape"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ud-bf16", required=True, type=Path, help="Path to Inkling-2-Mini-UD-Q8_K_XL.gguf (BF16 q/k/v donor)")
    ap.add_argument("--ad-template", required=True, type=Path, help="Path to Inkling-2-Mini-Uncensored-AD-Q4_K.gguf")
    ap.add_argument("--lora-dir", required=True, type=Path, help="Directory with adapter_config.json & adapter_model.safetensors")
    ap.add_argument("--out", required=True, type=Path, help="Output GGUF path")
    ap.add_argument("--mode", choices=("unc-stack", "clean-attn"), default="unc-stack")
    args = ap.parse_args()

    cfg = json.loads((args.lora_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    print(f"LoRA r={cfg['r']} alpha={cfg['lora_alpha']} scale={scale}", flush=True)

    lora = load_safetensors_f32(args.lora_dir / "adapter_model.safetensors")
    u_tensors = {t.name: t for t in gguf.GGUFReader(str(args.ud_bf16)).tensors}
    t_tensors = {t.name: t for t in gguf.GGUFReader(str(args.ad_template)).tensors}

    new_bytes: dict[str, bytes] = {}
    f32_targets: dict[str, np.ndarray] = {}

    for layer in range(24):
        for h_proj, g_proj in PROJ_MAP.items():
            g_name = f"blk.{layer}.{g_proj}.weight"
            assert t_tensors[g_name].tensor_type.name == "Q8_0", (g_name, t_tensors[g_name].tensor_type)
            sa = lora[f"base_model.model.model.language_model.layers.{layer}.self_attn.{h_proj}.linear.lora_A.weight"]
            sb = lora[f"base_model.model.model.language_model.layers.{layer}.self_attn.{h_proj}.linear.lora_B.weight"]
            delta = scale * (sb @ sa)

            if args.mode == "unc-stack" and g_proj == "attn_output":
                base_w = dequantize(np.asarray(t_tensors[g_name].data), t_tensors[g_name].tensor_type).astype(np.float32)
            else:
                assert u_tensors[g_name].tensor_type.name == "BF16", (g_name, u_tensors[g_name].tensor_type)
                base_w = dequantize(np.asarray(u_tensors[g_name].data), u_tensors[g_name].tensor_type).astype(np.float32)

            merged = base_w + delta.reshape(base_w.shape)
            q_bytes = quantize(merged, gguf.GGMLQuantizationType.Q8_0).tobytes()
            assert len(q_bytes) == t_tensors[g_name].n_bytes
            new_bytes[g_name] = q_bytes
            f32_targets[g_name] = merged
        if (layer + 1) % 6 == 0:
            print(f"  quantized layers 0..{layer} ({len(new_bytes)} tensors)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.ad_template, args.out)
    with open(args.out, "r+b") as f:
        for g_name, b_data in new_bytes.items():
            f.seek(t_tensors[g_name].data_offset)
            f.write(b_data)

    b_tensors = {t.name: t for t in gguf.GGUFReader(str(args.out)).tensors}
    assert list(t_tensors) == list(b_tensors), "tensor list mismatch"
    worst_rel = 0.0
    for g_name, target in f32_targets.items():
        deq = dequantize(np.asarray(b_tensors[g_name].data), b_tensors[g_name].tensor_type).astype(np.float32).reshape(target.shape)
        rel = float(np.linalg.norm(target - deq) / np.linalg.norm(target))
        worst_rel = max(worst_rel, rel)

    h = hashlib.sha256()
    with open(args.out, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    print(f"VERIFIED {args.out.name}: 96 Q8_0 tensors updated (max rel err={worst_rel:.5f}); sha256={h.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
