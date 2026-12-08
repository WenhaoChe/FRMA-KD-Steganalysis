#!/usr/bin/env python3
"""Export offline cache from a trained 1.7B FRMA-KD model to act as Teaching Assistant (TAKD: 8B -> 1.7B -> 0.6B)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import StegoCollator, StegoDataset
from src.metrics import compute_binary_metrics
from src.models import LSCLoRAModel, load_tokenizer


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export 1.7B Teaching Assistant offline cache.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "remote_a40.json")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    base_model = cfg["models"]["student_17b"]
    ckpt_dir = ROOT / cfg["runs_dir"] / f"student_qwen3_17b_frma_kd_{args.dataset}_s{args.seed}" / "best_ckpt"
    cache_path = ROOT / cfg["cache_dir"] / f"ta17b_{args.dataset}_s{args.seed}.pt"

    tok = load_tokenizer(base_model)
    train_ds = StegoDataset(ROOT / cfg["data_dir"] / args.dataset / "train.csv")
    loader = DataLoader(train_ds, batch_size=64, shuffle=False, collate_fn=StegoCollator(tok, max_length=160))

    model = LSCLoRAModel.load_checkpoint(base_model, ckpt_dir, dtype=dtype).to(device)
    model.eval()

    n = len(train_ds)
    logits_buf = torch.empty((n, 2), dtype=torch.float32)
    hidden_buf = torch.empty((n, model.hidden_size), dtype=torch.float16)
    labels_buf = torch.empty((n,), dtype=torch.long)

    for batch in loader:
        ids = batch["ids"]
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        logits_buf[ids] = out["logits"].float().cpu()
        hidden_buf[ids] = out["hidden"].to(torch.float16).cpu()
        labels_buf[ids] = batch["labels"]

    probs = F.softmax(logits_buf, dim=-1)[:, 1].numpy()
    tm = compute_binary_metrics(labels_buf.numpy(), probs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "logits": logits_buf,
            "hidden": hidden_buf,
            "labels": labels_buf,
            "hidden_size": model.hidden_size,
            "train_metrics": tm,
        },
        cache_path,
    )
    print(f"[TA Cache DONE] {args.dataset} d_TA={model.hidden_size} train_acc={tm['acc']:.2f} -> {cache_path}")


if __name__ == "__main__":
    main()
