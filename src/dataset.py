"""Dataset and collator utilities supporting offline teacher logit/feature caches."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset


class StegoDataset(Dataset):
    """Binary linguistic steganalysis dataset with optional offline teacher cache."""

    def __init__(
        self,
        csv_path: Path,
        teacher_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        self.rows: List[Dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.rows.append(
                    {
                        "id": int(row["id"]),
                        "text": row["text"],
                        "label": int(row["label"]),
                        "source": row.get("source", ""),
                    }
                )
        self.teacher_cache = teacher_cache
        if teacher_cache is not None:
            n_cache = int(teacher_cache["logits"].shape[0])
            if n_cache != len(self.rows):
                raise ValueError(
                    f"Teacher cache size ({n_cache}) != dataset size ({len(self.rows)}) for {csv_path}"
                )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        item: Dict[str, Any] = {
            "id": row["id"],
            "text": row["text"],
            "label": row["label"],
        }
        if self.teacher_cache is not None:
            rid = row["id"]
            item["teacher_logits"] = self.teacher_cache["logits"][rid]
            item["teacher_hidden"] = self.teacher_cache["hidden"][rid]
        return item


class StegoCollator:
    """Right-padding tokenizer collator that preserves offline teacher tensors."""

    def __init__(self, tokenizer: Any, max_length: int = 160) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        out: Dict[str, torch.Tensor] = {
            "ids": torch.tensor([b["id"] for b in batch], dtype=torch.long),
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        }
        if "teacher_logits" in batch[0]:
            out["teacher_logits"] = torch.stack([b["teacher_logits"] for b in batch], dim=0)
            out["teacher_hidden"] = torch.stack([b["teacher_hidden"] for b in batch], dim=0)
        return out
