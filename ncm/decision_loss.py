"""Proper-scoring decision loss, carried over from the s1 parent project (s1-public/s1/decoder.py).

Soft-target cross-entropy + Brier, plus a ranked probability score for ordinal "score" questions. All
three are proper scoring rules, so minimising them drives the predicted option distribution toward the
teacher soft target. I apply it to the single-field NCM-S1 readout: at one level the letter-to-code map
is a bijection, so the generator final-level code logits restricted to a field option-letter codes are
exactly the option logits, and I score those against the teacher distribution.
"""
from __future__ import annotations

import torch


def decision_loss(logits_rows, targets, types):
    """Per-row ragged form, identical to the parent. logits_rows[i], targets[i] are 1-D over row i options."""
    losses = []
    for z, t, typ in zip(logits_rows, targets, types):
        logp = torch.log_softmax(z.float(), -1)
        p = logp.exp()
        loss = -(t * logp).sum() + 0.5 * ((p - t) ** 2).sum()
        if typ == "score" and len(t) > 1:
            loss = loss + 0.5 * ((p.cumsum(0) - t.cumsum(0)) ** 2).sum() / (len(t) - 1)
        losses.append(loss)
    return torch.stack(losses).mean()


def decision_loss_batched(opt_logits, target, mask, is_score):
    """Batched form over padded option slots, equal to the mean of decision_loss per row.

    opt_logits [B, M] option logits (pad columns ignored via mask), target [B, M] soft target (pad 0,
    each row sums to 1 over its real options), mask [B, M] bool for real options, is_score [B] bool.
    """
    z = opt_logits.masked_fill(~mask, torch.finfo(opt_logits.dtype).min)
    logp = torch.log_softmax(z.float(), -1)
    p = logp.exp()
    ce = -(target * logp).sum(-1)                       # target is 0 on pads, so pads drop out
    brier = 0.5 * (((p - target) ** 2) * mask).sum(-1)
    loss = ce + brier
    if bool(is_score.any()):
        pc = (p * mask).cumsum(-1)
        tc = (target * mask).cumsum(-1)
        nopt = mask.sum(-1).clamp(min=2)
        rps = 0.5 * (((pc - tc) ** 2) * mask).sum(-1) / (nopt - 1)
        loss = loss + torch.where(is_score, rps, torch.zeros_like(rps))
    return loss.mean()
