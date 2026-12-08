#!/usr/bin/env python3
"""Train LS-C 8B Teacher (Qwen3-8B + LoRA) and export offline teacher cache for distillation."""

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


@torch.no_grad()
def export_teacher_cache(
    model: LSCLoRAModel,
    loader: DataLoader,
    device: torch.device,
    cache_path: Path,
) -> Dict[str, float]:
    """Export ordered teacher logits and hidden states indexed by sample id."""
    model.eval()
    n = len(loader.dataset)
    logits_buf = torch.empty((n, 2), dtype=torch.float32)
    hidden_buf = torch.empty((n, model.hidden_size), dtype=torch.float16)
    labels_buf = torch.empty((n,), dtype=torch.long)

    for batch in loader:
        ids = batch["ids"]
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask, return_proj=False)
        logits_buf[ids] = out["logits"].float().cpu()
        hidden_buf[ids] = out["hidden"].to(torch.float16).cpu()
        labels_buf[ids] = batch["labels"]

    probs = F.softmax(logits_buf, dim=-1)[:, 1].numpy()
    train_metrics = compute_binary_metrics(labels_buf.numpy(), probs)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "logits": logits_buf,
            "hidden": hidden_buf,
            "labels": labels_buf,
            "hidden_size": model.hidden_size,
            "train_metrics": train_metrics,
        },
        cache_path,
    )
    return train_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LS-C 8B Teacher and export offline cache.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, help="Override teacher model path/repo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("hf_endpoint") and "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = cfg["hf_endpoint"]

    seed_everything(args.seed)
    tcfg = cfg["teacher_train"]
    model_name = args.model or cfg["models"]["teacher"]
    epochs = args.epochs or int(tcfg["epochs"])
    batch_size = args.batch_size or int(tcfg["batch_size"])
    eval_bs = int(tcfg["eval_batch_size"])
    lr = args.lr or float(tcfg["lr"])
    max_length = int(tcfg["max_length"])

    run_name = args.run_name or f"teacher_qwen3_8b_{args.dataset}_s{args.seed}"
    run_dir = ROOT / cfg["runs_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ROOT / cfg["cache_dir"] / f"{args.dataset}_s{args.seed}.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    print(f"[Teacher] run={run_name} model={model_name} dataset={args.dataset} device={device} dtype={dtype}")
    tokenizer = load_tokenizer(model_name)
    collator = StegoCollator(tokenizer, max_length=max_length)

    ds_root = ROOT / cfg["data_dir"] / args.dataset
    train_ds = StegoDataset(ds_root / "train.csv")
    val_ds = StegoDataset(ds_root / "val.csv")
    test_ds = StegoDataset(ds_root / "test.csv")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator, num_workers=2, pin_memory=True)
    train_eval_loader = DataLoader(train_ds, batch_size=eval_bs, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)

    model = LSCLoRAModel.from_pretrained_lora(
        model_name_or_path=model_name,
        lora_r=int(tcfg["lora_r"]),
        lora_alpha=int(tcfg["lora_alpha"]),
        lora_dropout=float(tcfg["lora_dropout"]),
        target_modules=tcfg["target_modules"],
        dtype=dtype,
        gradient_checkpointing=args.grad_checkpointing,
    ).to(device)

    param_info = model.parameter_summary()
    print(f"[Teacher] params={param_info}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=float(tcfg["weight_decay"]),
    )
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * float(tcfg["warmup_ratio"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_score = (-1.0, -1.0)
    best_epoch = 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            out = model(input_ids=input_ids, attention_mask=attention_mask, return_proj=False)
            loss = F.cross_entropy(out["logits"].float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))
        val_metrics, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val": val_metrics})
        print(
            f"[Teacher][Epoch {epoch}/{epochs}] loss={avg_loss:.4f} "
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

    # Reload best checkpoint for test eval & teacher cache export
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_model = LSCLoRAModel.load_checkpoint(model_name, run_dir / "best_ckpt", dtype=dtype).to(device)
    test_metrics, test_extra = evaluate(best_model, test_loader, device, collect_features=True)
    cache_train_metrics = export_teacher_cache(best_model, train_eval_loader, device, cache_path)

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
        "role": "teacher",
        "mode": "ls_c",
        "model": model_name,
        "dataset": args.dataset,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "params": param_info,
        "cache_path": str(cache_path),
        "cache_train_metrics": cache_train_metrics,
        "test": test_metrics,
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Teacher DONE] test_acc={test_metrics['acc']:.2f} test_f1={test_metrics['f1']:.2f} "
        f"test_auc={test_metrics['auc']:.2f} time={train_seconds:.1f}s peak_vram={peak_vram_gb:.2f}GB "
        f"cache={cache_path}"
    )


if __name__ == "__main__":
    main()
