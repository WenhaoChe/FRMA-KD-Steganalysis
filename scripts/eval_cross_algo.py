#!/usr/bin/env python3
"""Zero-shot cross-algorithm generalization evaluation (e.g., trained on AC/HC5, tested on unseen ADG)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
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
def eval_ckpt_on_dataset(
    base_model: str,
    ckpt_dir: Path,
    test_csv: Path,
    device: torch.device,
    max_length: int = 160,
    batch_size: int = 64,
) -> Dict[str, float]:
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tok = load_tokenizer(base_model)
    ds = StegoDataset(test_csv)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=StegoCollator(tok, max_length=max_length))

    model = LSCLoRAModel.load_checkpoint(base_model, ckpt_dir, dtype=dtype).to(device)
    model.eval()
    ys, ps = [], []
    for batch in loader:
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        probs = F.softmax(out["logits"].float(), dim=-1)[:, 1]
        ys.append(batch["labels"].numpy())
        ps.append(probs.cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return compute_binary_metrics(np.concatenate(ys), np.concatenate(ps))


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot cross-algorithm evaluation.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "remote_a40.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "cross_algo_results.json")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = [
        ("imdb_ac", "imdb_adg"),
        ("imdb_hc5", "imdb_adg"),
        ("imdb_adg", "imdb_ac"),
        ("imdb_adg", "imdb_hc5"),
    ]
    models_to_eval = [
        ("student_06b", "sft", cfg["models"]["student_06b"], "student_qwen3_06b_sft_{src}_s42"),
        ("student_06b", "vanilla_kd", cfg["models"]["student_06b"], "student_qwen3_06b_vanilla_kd_{src}_s42"),
        ("student_06b", "frma_kd", cfg["models"]["student_06b"], "student_qwen3_06b_frma_kd_{src}_s42"),
        ("student_17b", "sft", cfg["models"]["student_17b"], "student_qwen3_17b_sft_{src}_s42"),
        ("student_17b", "vanilla_kd", cfg["models"]["student_17b"], "student_qwen3_17b_vanilla_kd_{src}_s42"),
        ("student_17b", "frma_kd", cfg["models"]["student_17b"], "student_qwen3_17b_frma_kd_{src}_s42"),
        ("teacher", "ls_c", cfg["models"]["teacher"], "teacher_qwen3_8b_{src}_s42"),
    ]

    results: List[Dict[str, object]] = []
    for src, tgt in pairs:
        test_csv = ROOT / cfg["data_dir"] / tgt / "test.csv"
        for role, mode, base_model, run_tpl in models_to_eval:
            run_name = run_tpl.format(src=src)
            ckpt_dir = ROOT / cfg["runs_dir"] / run_name / "best_ckpt"
            if not ckpt_dir.exists():
                print(f"[SKIP] missing {ckpt_dir}")
                continue
            m = eval_ckpt_on_dataset(base_model, ckpt_dir, test_csv, device)
            row = {"src": src, "tgt": tgt, "role": role, "mode": mode, **m}
            results.append(row)
            print(f"[CrossAlgo] {src} -> {tgt} | {role:11s} {mode:10s} | Acc={m['acc']:5.2f} F1={m['f1']:5.2f} AUC={m['auc']:5.2f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[CrossAlgo DONE] Saved to {args.out}")


if __name__ == "__main__":
    main()
