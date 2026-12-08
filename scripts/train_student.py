#!/usr/bin/env python3
"""Train lightweight Student (Qwen3-0.6B / 1.7B) with SFT, Vanilla-KD, or FRMA-KD."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import StegoCollator, StegoDataset
from src.losses import FRMAKDLoss, KDConfig
from src.metrics import compute_binary_metrics, seed_everything
from src.models import LSCLoRAModel, load_tokenizer


@torch.no_grad()
def evaluate(
    model: LSCLoRAModel,
    loader: DataLoader,
    device: torch.device,
    collect_features: bool = False,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    model.eval()
    all_ids, all_labels, all_probs = [], [], []
    all_logits, all_hidden = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask, return_proj=False)
        logits = out["logits"].float()
        probs = F.softmax(logits, dim=-1)[:, 1]

        all_ids.append(batch["ids"].numpy())
        all_labels.append(batch["labels"].numpy())
        all_probs.append(probs.cpu().numpy())
        if collect_features:
            all_logits.append(logits.cpu().numpy())
            all_hidden.append(out["hidden"].float().cpu().numpy())

    labels = np.concatenate(all_labels)
    probs_pos = np.concatenate(all_probs)
    metrics = compute_binary_metrics(labels, probs_pos)

    extra: Dict[str, np.ndarray] = {"ids": np.concatenate(all_ids), "labels": labels, "probs": probs_pos}
    if collect_features:
        extra["logits"] = np.concatenate(all_logits, axis=0)
        extra["hidden"] = np.concatenate(all_hidden, axis=0)
    return metrics, extra


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Student model with SFT / Vanilla-KD / FRMA-KD.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--student-size", type=str, choices=["06b", "17b"], default="06b")
    parser.add_argument("--model", type=str, default=None, help="Override student model path/repo")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["sft", "vanilla_kd", "ma_kd", "fa_kd", "ra_kd", "frma_kd"],
        default="frma_kd",
    )
    parser.add_argument("--teacher-cache", type=Path, default=None)
    parser.add_argument("--teacher-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--lambda-feat", type=float, default=None)
    parser.add_argument("--lambda-rel", type=float, default=None)
    parser.add_argument("--no-error-filter", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("hf_endpoint") and "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = cfg["hf_endpoint"]

    seed_everything(args.seed)
    scfg = cfg["student_train"]
    kcfg = cfg["kd"]

    model_name = args.model or cfg["models"][f"student_{args.student_size}"]
    epochs = args.epochs or int(scfg["epochs"])
    batch_size = args.batch_size or int(scfg["batch_size"])
    eval_bs = int(scfg["eval_batch_size"])
    lr = args.lr or float(scfg["lr"])
    max_length = int(scfg["max_length"])

    kd_cfg = KDConfig(
        mode=args.mode,
        temperature=args.temperature if args.temperature is not None else float(kcfg["temperature"]),
        alpha=args.alpha if args.alpha is not None else float(kcfg["alpha"]),
        gamma=args.gamma if args.gamma is not None else float(kcfg["gamma"]),
        lambda_feat=args.lambda_feat if args.lambda_feat is not None else float(kcfg["lambda_feat"]),
        lambda_rel=args.lambda_rel if args.lambda_rel is not None else float(kcfg["lambda_rel"]),
        filter_teacher_errors=(not args.no_error_filter) and bool(kcfg["filter_teacher_errors"]),
    )

    run_name = args.run_name or f"student_qwen3_{args.student_size}_{args.mode}_{args.dataset}_s{args.seed}"
    run_dir = ROOT / cfg["runs_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    teacher_cache = None
    teacher_hidden_size = None
    if args.mode != "sft":
        cache_path = args.teacher_cache or (ROOT / cfg["cache_dir"] / f"{args.dataset}_s{args.teacher_seed}.pt")
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Teacher cache not found at {cache_path}. Run train_teacher.py first!"
            )
        teacher_cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        teacher_hidden_size = int(teacher_cache["hidden_size"])
        print(f"[Student] Loaded offline teacher cache: {cache_path} (d_T={teacher_hidden_size})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    print(f"[Student] run={run_name} model={model_name} mode={args.mode} dataset={args.dataset} device={device}")
    tokenizer = load_tokenizer(model_name)
    collator = StegoCollator(tokenizer, max_length=max_length)

    ds_root = ROOT / cfg["data_dir"] / args.dataset
    train_ds = StegoDataset(ds_root / "train.csv", teacher_cache=teacher_cache)
    val_ds = StegoDataset(ds_root / "val.csv")
    test_ds = StegoDataset(ds_root / "test.csv")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)

    need_proj = args.mode in {"fa_kd", "frma_kd"}
    model = LSCLoRAModel.from_pretrained_lora(
        model_name_or_path=model_name,
        lora_r=int(scfg["lora_r"]),
        lora_alpha=int(scfg["lora_alpha"]),
        lora_dropout=float(scfg["lora_dropout"]),
        target_modules=scfg["target_modules"],
        dtype=dtype,
        teacher_hidden_size=teacher_hidden_size if need_proj else None,
    ).to(device)

    param_info = model.parameter_summary()
    print(f"[Student] params={param_info}")

    criterion = FRMAKDLoss(kd_cfg)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=float(scfg["weight_decay"]),
    )
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * float(scfg["warmup_ratio"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_score = (-1.0, -1.0)
    best_epoch = 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sums: Dict[str, float] = {"total": 0.0, "ce": 0.0, "resp": 0.0, "feat": 0.0, "rel": 0.0}
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            out = model(input_ids=input_ids, attention_mask=attention_mask, return_proj=need_proj)
            t_logits = batch["teacher_logits"].to(device, non_blocking=True) if "teacher_logits" in batch else None
            t_hidden = batch["teacher_hidden"].to(device, non_blocking=True) if "teacher_hidden" in batch else None

            loss, stats = criterion(
                student_logits=out["logits"],
                labels=labels,
                teacher_logits=t_logits,
                student_hidden=out["hidden"],
                student_proj=out.get("proj"),
                teacher_hidden=t_hidden,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            for k, v in stats.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v

        n_steps = max(1, len(train_loader))
        avg_losses = {k: round(v / n_steps, 5) for k, v in loss_sums.items()}
        val_metrics, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "losses": avg_losses, "val": val_metrics})
        print(
            f"[Student][Epoch {epoch}/{epochs}] total={avg_losses['total']:.4f} "
            f"(ce={avg_losses['ce']:.4f} resp={avg_losses['resp']:.4f} "
            f"feat={avg_losses['feat']:.4f} rel={avg_losses['rel']:.4f}) "
            f"val_acc={val_metrics['acc']:.2f} val_f1={val_metrics['f1']:.2f} val_auc={val_metrics['auc']:.2f}"
        )

        score = (val_metrics["acc"], val_metrics["f1"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            model.save_checkpoint(run_dir / "best_ckpt")

    train_seconds = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_model = LSCLoRAModel.load_checkpoint(model_name, run_dir / "best_ckpt", dtype=dtype).to(device)
    test_metrics, test_extra = evaluate(best_model, test_loader, device, collect_features=True)

    np.savez_compressed(
        run_dir / "test_features.npz",
        ids=test_extra["ids"],
        labels=test_extra["labels"],
        probs=test_extra["probs"],
        logits=test_extra["logits"],
        hidden=test_extra["hidden"].astype(np.float16),
    )

    summary = {
        "run_name": run_name,
        "role": f"student_{args.student_size}",
        "mode": args.mode,
        "model": model_name,
        "dataset": args.dataset,
        "seed": args.seed,
        "kd_config": kd_cfg.__dict__,
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "params": param_info,
        "test": test_metrics,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Student DONE] mode={args.mode} test_acc={test_metrics['acc']:.2f} "
        f"test_f1={test_metrics['f1']:.2f} test_auc={test_metrics['auc']:.2f} "
        f"time={train_seconds:.1f}s peak_vram={peak_vram_gb:.2f}GB"
    )


if __name__ == "__main__":
    main()
