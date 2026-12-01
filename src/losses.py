import torch
import torch.nn as nn
import torch.nn.functional as F

class ReversalEquivariantLoss(nn.Module):
    def __init__(
        self,
        rev_perm: list[int] | None = None,
        neg_label_id: int = 3,
        lambda_cons: float = 0.5,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0
    ):
        super().__init__()
        if rev_perm is None:
            # 0: BACKWARD <-> 1: FORWARD, 2: EQUIVALENCE, 3: NEG_OTHER
            rev_perm = [1, 0, 2, 3]
        self.register_buffer("rev_perm", torch.tensor(rev_perm, dtype=torch.long))
        self.neg_label_id = neg_label_id
        self.lambda_cons = lambda_cons
        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing
        )

    def consistency_loss(
        self,
        logits_orig: torch.Tensor,
        logits_rev: torch.Tensor,
        labels_orig: torch.Tensor | None = None,
        labels_rev: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.lambda_cons <= 0.0 or logits_rev is None:
            return logits_orig.new_tensor(0.0)

        p_orig = F.softmax(logits_orig, dim=-1)
        p_rev_aligned = F.softmax(logits_rev, dim=-1)[:, self.rev_perm]

        log_p = torch.log(p_orig.clamp_min(1e-8))
        log_q = torch.log(p_rev_aligned.clamp_min(1e-8))

        kl_pq = F.kl_div(log_q, p_orig, reduction="none").sum(dim=-1)
        kl_qp = F.kl_div(log_p, p_rev_aligned, reduction="none").sum(dim=-1)
        sym_kl = 0.5 * (kl_pq + kl_qp)

        mask = torch.ones_like(sym_kl, dtype=torch.bool)
        if labels_orig is not None:
            mask = mask & (labels_orig != self.neg_label_id)
        if labels_rev is not None:
            mask = mask & (labels_rev != self.neg_label_id)

        if mask.any():
            return sym_kl[mask].mean()
        return logits_orig.new_tensor(0.0)

    def forward(
        self,
        logits_orig: torch.Tensor,
        labels_orig: torch.Tensor,
        logits_rev: torch.Tensor | None = None,
        labels_rev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ce_loss = self.ce(logits_orig, labels_orig)
        if logits_rev is not None and labels_rev is not None:
            ce_rev = self.ce(logits_rev, labels_rev)
            sup_loss = 0.5 * (ce_loss + ce_rev)
        else:
            sup_loss = ce_loss

        cons_loss = self.consistency_loss(logits_orig, logits_rev, labels_orig, labels_rev)
        total_loss = sup_loss + self.lambda_cons * cons_loss

        metrics = {
            "loss_total": float(total_loss.detach().cpu()),
            "loss_sup": float(sup_loss.detach().cpu()),
            "loss_cons": float(cons_loss.detach().cpu())
        }
        return total_loss, metrics
