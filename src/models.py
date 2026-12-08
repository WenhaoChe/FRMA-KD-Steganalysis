"""LS-C (Classification-Mode LLM with LoRA) wrapper for Teacher and Student models."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModel, AutoTokenizer


def load_tokenizer(model_name_or_path: str) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


class LSCLoRAModel(nn.Module):
    """Single-pass Classification-Mode LLM (LS-C) with LoRA and optional KD feature projector.

    Extracts the last non-padding token's final-layer hidden state h in R^d,
    maps it via a linear head to binary logits z in R^2, and optionally projects h
    to teacher hidden dimension d_T during distillation training (discarded at inference).
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_labels: int = 2,
        dropout: float = 0.1,
        teacher_hidden_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

        self.projector: Optional[nn.Module] = None
        if teacher_hidden_size is not None:
            self.projector = nn.Sequential(
                nn.Linear(hidden_size, teacher_hidden_size),
            )
            nn.init.xavier_uniform_(self.projector[0].weight)
            nn.init.zeros_(self.projector[0].bias)

    @classmethod
    def from_pretrained_lora(
        cls,
        model_name_or_path: str,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
        dtype: torch.dtype = torch.bfloat16,
        teacher_hidden_size: Optional[int] = None,
        gradient_checkpointing: bool = False,
    ) -> "LSCLoRAModel":
        base = AutoModel.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            use_kernels=False,
            trust_remote_code=False,
        )
        if gradient_checkpointing and hasattr(base, "gradient_checkpointing_enable"):
            base.gradient_checkpointing_enable()
            if hasattr(base, "enable_input_require_grads"):
                base.enable_input_require_grads()

        if target_modules is None:
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        peft_backbone = get_peft_model(base, lora_cfg)
        hidden_size = int(base.config.hidden_size)
        return cls(
            backbone=peft_backbone,
            hidden_size=hidden_size,
            teacher_hidden_size=teacher_hidden_size,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_proj: bool = False,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state  # [B, L, D]

        # Extract last non-padding token representation (right-padded)
        seq_lengths = attention_mask.long().sum(dim=1).clamp(min=1) - 1
        batch_indices = torch.arange(last_hidden.size(0), device=last_hidden.device)
        pooled = last_hidden[batch_indices, seq_lengths].float()  # [B, D] in fp32

        logits = self.classifier(self.dropout(pooled))
        res: Dict[str, torch.Tensor] = {"logits": logits, "hidden": pooled}
        if return_proj and self.projector is not None:
            res["proj"] = self.projector(pooled)
        return res

    def save_checkpoint(self, save_dir: Path) -> None:
        """Save only LoRA adapter + classifier head (projector discarded for deployment)."""
        save_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(save_dir / "lora_adapter")
        torch.save(
            {
                "classifier": self.classifier.state_dict(),
                "hidden_size": self.hidden_size,
            },
            save_dir / "head.pt",
        )

    @classmethod
    def load_checkpoint(
        cls,
        base_model_name: str,
        ckpt_dir: Path,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "LSCLoRAModel":
        base = AutoModel.from_pretrained(
            base_model_name,
            dtype=dtype,
            use_kernels=False,
            trust_remote_code=False,
        )
        peft_backbone = PeftModel.from_pretrained(base, ckpt_dir / "lora_adapter")
        head_state = torch.load(ckpt_dir / "head.pt", map_location="cpu", weights_only=True)
        model = cls(backbone=peft_backbone, hidden_size=int(head_state["hidden_size"]))
        model.classifier.load_state_dict(head_state["classifier"])
        return model

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        deploy_total = sum(
            p.numel() for n, p in self.named_parameters() if not n.startswith("projector.")
        )
        return {
            "total_params": total,
            "trainable_params": trainable,
            "deploy_params": deploy_total,
        }
