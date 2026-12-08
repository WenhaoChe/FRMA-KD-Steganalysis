#!/usr/bin/env python3
"""Train FCN (SPL 2019) and Zou BERT-base (IWDW 2021) baselines on identical dataset splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import compute_binary_metrics, seed_everything


def load_csv_rows(path: Path) -> List[Tuple[str, int]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r["text"], int(r["label"])))
    return rows


# ---------------------------------------------------------------------------
# Baseline 1: FCN (Yang et al., IEEE SPL 2019)
# ---------------------------------------------------------------------------
class FCNModel(nn.Module):
    def __init__(self, vocab_size: int, embed_size: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.fc1 = nn.Linear(embed_size * 4, embed_size)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(embed_size, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)  # [B, L, D]
        m = mask.unsqueeze(-1).float()  # [B, L, 1]
        denom = m.sum(dim=1).clamp(min=1.0)
        mean = (e * m).sum(dim=1) / denom
        var = (((e - mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / denom
        std = torch.sqrt(var + 1e-6)
        e_max = e.masked_fill(mask.unsqueeze(-1) == 0, -1e9).max(dim=1).values
        e_min = e.masked_fill(mask.unsqueeze(-1) == 0, 1e9).min(dim=1).values
        feat = torch.cat([mean, std, e_max, e_min], dim=-1)
        h = self.drop(F.relu(self.fc1(feat)))
        return self.fc2(h)


class WordDataset(Dataset):
    def __init__(self, rows: List[Tuple[str, int]], vocab: Dict[str, int], max_len: int = 128) -> None:
        self.rows = rows
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        text, label = self.rows[idx]
        toks = text.lower().split()[: self.max_len]
        ids = [self.vocab.get(w, 1) for w in toks] or [1]
        return ids, label


def collate_words(batch: List[Tuple[List[int], int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(x[0]) for x in batch)
    x = torch.zeros((len(batch), max_l), dtype=torch.long)
    mask = torch.zeros((len(batch), max_l), dtype=torch.long)
    y = torch.tensor([b[1] for b in batch], dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        x[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[i, : len(ids)] = 1
    return x, mask, y


# ---------------------------------------------------------------------------
# Baseline 2: Zou (BERT-base + BiLSTM/Linear, IWDW 2021)
# ---------------------------------------------------------------------------
class ZouBERTModel(nn.Module):
    def __init__(self, model_name: str, hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        from transformers import AutoModel

        self.bert = AutoModel.from_pretrained(model_name, use_kernels=False)
        d = int(self.bert.config.hidden_size)
        self.lstm = nn.LSTM(d, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        lstm_out, _ = self.lstm(out)
        m = attention_mask.unsqueeze(-1).float()
        pooled = (lstm_out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(self.drop(pooled))


def run_fcn(cfg: dict, dataset: str, seed: int, device: torch.device) -> None:
    bcfg = cfg["baselines"]["fcn"]
    ds_root = ROOT / cfg["data_dir"] / dataset
    tr_rows = load_csv_rows(ds_root / "train.csv")
    va_rows = load_csv_rows(ds_root / "val.csv")
    te_rows = load_csv_rows(ds_root / "test.csv")

    counter = Counter(w for t, _ in tr_rows for w in t.lower().split())
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, c in counter.items():
        if c >= 2:
            vocab[w] = len(vocab)

    tr_ld = DataLoader(WordDataset(tr_rows, vocab, bcfg["max_length"]), batch_size=bcfg["batch_size"], shuffle=True, collate_fn=collate_words)
    va_ld = DataLoader(WordDataset(va_rows, vocab, bcfg["max_length"]), batch_size=64, shuffle=False, collate_fn=collate_words)
    te_ld = DataLoader(WordDataset(te_rows, vocab, bcfg["max_length"]), batch_size=64, shuffle=False, collate_fn=collate_words)

    model = FCNModel(len(vocab), bcfg["embed_size"], bcfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=bcfg["lr"], weight_decay=bcfg["weight_decay"])

    best_state = None
    best_score = (-1.0, -1.0)
    t0 = time.perf_counter()
    for ep in range(1, int(bcfg["epochs"]) + 1):
        model.train()
        for x, m, y in tr_ld:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.to(device), m.to(device)), y.to(device))
            loss.backward()
            opt.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, m, y in va_ld:
                probs = F.softmax(model(x.to(device), m.to(device)), dim=-1)[:, 1]
                ys.append(y.numpy())
                ps.append(probs.cpu().numpy())
        vm = compute_binary_metrics(np.concatenate(ys), np.concatenate(ps))
        if (vm["acc"], vm["f1"]) > best_score:
            best_score = (vm["acc"], vm["f1"])
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, m, y in te_ld:
            probs = F.softmax(model(x.to(device), m.to(device)), dim=-1)[:, 1]
            ys.append(y.numpy())
            ps.append(probs.cpu().numpy())
    tm = compute_binary_metrics(np.concatenate(ys), np.concatenate(ps))

    run_name = f"baseline_fcn_{dataset}_s{seed}"
    run_dir = ROOT / cfg["runs_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_name": run_name,
        "role": "baseline_fcn",
        "mode": "fcn",
        "model": "FCN",
        "dataset": dataset,
        "seed": seed,
        "train_seconds": round(train_s, 2),
        "params": {"total_params": sum(p.numel() for p in model.parameters())},
        "test": tm,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FCN DONE] {dataset} acc={tm['acc']:.2f} f1={tm['f1']:.2f} auc={tm['auc']:.2f}")


def run_zou(cfg: dict, dataset: str, seed: int, device: torch.device) -> None:
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    bcfg = cfg["baselines"]["zou"]
    bert_name = cfg["models"]["bert"]
    ds_root = ROOT / cfg["data_dir"] / dataset
    tr_rows = load_csv_rows(ds_root / "train.csv")
    va_rows = load_csv_rows(ds_root / "val.csv")
    te_rows = load_csv_rows(ds_root / "test.csv")

    tok = AutoTokenizer.from_pretrained(bert_name)

    def collate_bert(batch):
        enc = tok([b[0] for b in batch], padding=True, truncation=True, max_length=bcfg["max_length"], return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.tensor([b[1] for b in batch], dtype=torch.long)

    tr_ld = DataLoader(tr_rows, batch_size=bcfg["batch_size"], shuffle=True, collate_fn=collate_bert, num_workers=2)
    va_ld = DataLoader(va_rows, batch_size=64, shuffle=False, collate_fn=collate_bert, num_workers=2)
    te_ld = DataLoader(te_rows, batch_size=64, shuffle=False, collate_fn=collate_bert, num_workers=2)

    model = ZouBERTModel(bert_name, bcfg["hidden_dim"], bcfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=bcfg["lr"], weight_decay=bcfg["weight_decay"])
    total_steps = len(tr_ld) * int(bcfg["epochs"])
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    best_state = None
    best_score = (-1.0, -1.0)
    t0 = time.perf_counter()
    for ep in range(1, int(bcfg["epochs"]) + 1):
        model.train()
        for ids, mask, y in tr_ld:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids.to(device), mask.to(device)), y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for ids, mask, y in va_ld:
                probs = F.softmax(model(ids.to(device), mask.to(device)), dim=-1)[:, 1]
                ys.append(y.numpy())
                ps.append(probs.cpu().numpy())
        vm = compute_binary_metrics(np.concatenate(ys), np.concatenate(ps))
        print(f"[Zou-BERT][{dataset}][Ep {ep}] val_acc={vm['acc']:.2f} val_f1={vm['f1']:.2f}")
        if (vm["acc"], vm["f1"]) > best_score:
            best_score = (vm["acc"], vm["f1"])
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for ids, mask, y in te_ld:
            probs = F.softmax(model(ids.to(device), mask.to(device)), dim=-1)[:, 1]
            ys.append(y.numpy())
            ps.append(probs.cpu().numpy())
    tm = compute_binary_metrics(np.concatenate(ys), np.concatenate(ps))

    run_name = f"baseline_zou_{dataset}_s{seed}"
    run_dir = ROOT / cfg["runs_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_name": run_name,
        "role": "baseline_zou",
        "mode": "zou_bert",
        "model": bert_name,
        "dataset": dataset,
        "seed": seed,
        "train_seconds": round(train_s, 2),
        "params": {"total_params": sum(p.numel() for p in model.parameters())},
        "test": tm,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Zou-BERT DONE] {dataset} acc={tm['acc']:.2f} f1={tm['f1']:.2f} auc={tm['auc']:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FCN or Zou-BERT baseline.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--method", choices=["fcn", "zou"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("hf_endpoint") and "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = cfg["hf_endpoint"]
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.method == "fcn":
        run_fcn(cfg, args.dataset, args.seed, device)
    else:
        run_zou(cfg, args.dataset, args.seed, device)


if __name__ == "__main__":
    main()
