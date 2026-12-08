"""Loss functions for SFT, Vanilla-KD, and FRMA-KD (Feature-Relation & Margin-Aware KD)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KDConfig:
    mode: str = "frma_kd"  # sft | vanilla_kd | ma_kd | fa_kd | ra_kd | frma_kd
    temperature: float = 2.0
    alpha: float = 0.5
    gamma: float = 1.0
    lambda_feat: float = 0.5
    lambda_rel: float = 0.5
    filter_teacher_errors: bool = True


class FRMAKDLoss(nn.Module):
    """Modular distillation loss supporting every ablation stage cleanly.

    Modes:
      - sft        : L_CE
      - vanilla_kd : (1 - alpha) L_CE + alpha * L_KL(T)
      - ma_kd      : (1 - alpha) L_CE + alpha * L_MA_KL(T, gamma, error_filter)
      - fa_kd      : ma_kd + lambda_feat * L_feat
      - ra_kd      : ma_kd + lambda_rel  * L_rel
      - frma_kd    : ma_kd + lambda_feat * L_feat + lambda_rel * L_rel
    """

    VALID_MODES = {"sft", "vanilla_kd", "ma_kd", "fa_kd", "ra_kd", "frma_kd"}

    def __init__(self, cfg: KDConfig) -> None:
        super().__init__()
        if cfg.mode not in self.VALID_MODES:
            raise ValueError(f"Unknown KD mode '{cfg.mode}'. Valid: {sorted(self.VALID_MODES)}")
        self.cfg = cfg

    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        student_hidden: Optional[torch.Tensor] = None,
        student_proj: Optional[torch.Tensor] = None,
        teacher_hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z_s = student_logits.float()
        y = labels.long()
        loss_ce = F.cross_entropy(z_s, y)

        if self.cfg.mode == "sft":
            return loss_ce, {"total": float(loss_ce.item()), "ce": float(loss_ce.item())}

        if teacher_logits is None:
            raise ValueError(f"teacher_logits required for mode='{self.cfg.mode}'")

        z_t = teacher_logits.detach().float()
        T = self.cfg.temperature

        # Per-sample KL(p_T(T) || p_S(T))
        log_p_s = F.log_softmax(z_s / T, dim=-1)
        p_t = F.softmax(z_t / T, dim=-1)
        kl_per_sample = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (T * T)

        if self.cfg.mode == "vanilla_kd":
            loss_resp = kl_per_sample.mean()
        else:
            # Error-Filtered Margin-Aware Response KD
            p_t_raw = F.softmax(z_t, dim=-1)
            margin = torch.abs(p_t_raw[:, 1] - p_t_raw[:, 0])  # in [0, 1]
            weights = 1.0 + self.cfg.gamma * (1.0 - margin)
            if self.cfg.filter_teacher_errors:
                correct_mask = (z_t.argmax(dim=-1) == y).float()
                weights = weights * correct_mask

            w_sum = weights.sum()
            if w_sum > 1e-6:
                norm_weights = weights * (weights.numel() / w_sum)
                loss_resp = (norm_weights * kl_per_sample).mean()
            else:
                loss_resp = z_s.new_tensor(0.0)

        total = (1.0 - self.cfg.alpha) * loss_ce + self.cfg.alpha * loss_resp
        stats = {
            "ce": float(loss_ce.item()),
            "resp": float(loss_resp.item()),
            "feat": 0.0,
            "rel": 0.0,
        }

        # Feature Alignment (Cosine distance between P(h_S) and sg(h_T))
        if self.cfg.mode in {"fa_kd", "frma_kd"}:
            if student_proj is None or teacher_hidden is None:
                raise ValueError("student_proj and teacher_hidden required for feature alignment")
            h_s_p = F.normalize(student_proj.float(), p=2, dim=-1)
            h_t = F.normalize(teacher_hidden.detach().float(), p=2, dim=-1)
            loss_feat = (1.0 - (h_s_p * h_t).sum(dim=-1)).mean()
            total = total + self.cfg.lambda_feat * loss_feat
            stats["feat"] = float(loss_feat.item())

        # Batch Relation Alignment (Frobenius MSE on B x B cosine similarity Gram matrices)
        if self.cfg.mode in {"ra_kd", "frma_kd"}:
            if student_hidden is None or teacher_hidden is None:
                raise ValueError("student_hidden and teacher_hidden required for relation alignment")
            hs_n = F.normalize(student_hidden.float(), p=2, dim=-1)
            ht_n = F.normalize(teacher_hidden.detach().float(), p=2, dim=-1)
            gram_s = hs_n @ hs_n.T
            gram_t = ht_n @ ht_n.T
            loss_rel = F.mse_loss(gram_s, gram_t)
            total = total + self.cfg.lambda_rel * loss_rel
            stats["rel"] = float(loss_rel.item())

        stats["total"] = float(total.item())
        return total, stats
