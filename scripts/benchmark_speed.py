#!/usr/bin/env python3
"""Benchmark inference latency, throughput, parameter count, and peak VRAM on GPU."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import LSCLoRAModel, load_tokenizer


@torch.no_grad()
def benchmark_llm(model_name: str, seq_len: int, device: torch.device) -> Dict[str, float]:
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tok = load_tokenizer(model_name)
    model = LSCLoRAModel.from_pretrained_lora(model_name, dtype=dtype).to(device)
    model.eval()
    params = model.parameter_summary()["deploy_params"]

    sample_text = " ".join(["the movie was surprisingly engaging and well directed"] * 8)
    enc1 = tok([sample_text], padding="max_length", truncation=True, max_length=seq_len, return_tensors="pt")
    ids1, mask1 = enc1["input_ids"].to(device), enc1["attention_mask"].to(device)

    # Warmup BS=1
    for _ in range(10):
        _ = model(ids1, mask1)
    if device.type == "cuda":
        torch.cuda.synchronize()

    n_iter = 50
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = model(ids1, mask1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    bs1_ms = (time.perf_counter() - t0) * 1000.0 / n_iter

    # Batch BS=32 throughput
    bs = 32
    ids32 = ids1.repeat(bs, 1)
    mask32 = mask1.repeat(bs, 1)
    for _ in range(5):
        _ = model(ids32, mask32)
    if device.type == "cuda":
        torch.cuda.synchronize()

    n_batch_iter = 20
    t1 = time.perf_counter()
    for _ in range(n_batch_iter):
        _ = model(ids32, mask32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t1
    throughput = (bs * n_batch_iter) / elapsed
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "deploy_params_m": round(params / 1e6, 2),
        "peak_infer_vram_gb": round(peak_vram_gb, 3),
        "latency_bs1_ms": round(bs1_ms, 2),
        "throughput_bs32_sps": round(throughput, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference speed and VRAM.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "speed_benchmark.json")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("hf_endpoint") and "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = cfg["hf_endpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    for key in ("student_06b", "student_17b", "teacher"):
        mname = cfg["models"][key]
        print(f"[Bench] Benchmarking {key}: {mname} (seq_len={args.seq_len})...")
        res = benchmark_llm(mname, args.seq_len, device)
        res["role"] = key
        results.append(res)
        print("  ", res)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Bench DONE] Saved to {args.out}")


if __name__ == "__main__":
    main()
