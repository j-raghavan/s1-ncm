"""Shared single-field readout: at one level the letter-to-code map is a bijection, so the generator
final-level code logits restricted to a field option-letter codes are the option logits. Train and eval
both read the decision this way, so there is no train/eval readout mismatch.
"""
from __future__ import annotations

import torch

from ncm.s1_tokenize import letter_ids


@torch.no_grad()
def build_code_map(codec, dev):
    """Map each letter A..Z to its level-0 code under the frozen tokenizer."""
    lid = letter_ids()
    letters = list(lid)
    toks = torch.tensor([[lid[L]] for L in letters], device=dev)     # [26, 1]
    codes = codec.encode(toks)                                       # [26, sumL=1]
    return {L: int(codes[i, 0]) for i, L in enumerate(letters)}


def pack_options(meta, code_of, dev):
    """Per-row option codes [N,M], soft target [N,M], mask [N,M], gold index [N], is_score [N]."""
    M = max(len(m["letters"]) for m in meta)
    N = len(meta)
    opt = torch.zeros(N, M, dtype=torch.long)
    tgt = torch.zeros(N, M, dtype=torch.float)
    msk = torch.zeros(N, M, dtype=torch.bool)
    gold = torch.zeros(N, dtype=torch.long)
    is_score = torch.zeros(N, dtype=torch.bool)
    for i, m in enumerate(meta):
        n = len(m["letters"])
        codes = [code_of[L] for L in m["letters"]]
        if len(set(codes)) != n:
            raise ValueError(f"option letters collide to the same code at row {i}: {m[letters]} -> {codes}")
        opt[i, :n] = torch.tensor(codes)
        tgt[i, :n] = torch.tensor(m["target"])
        msk[i, :n] = True
        gold[i] = m["letters"].index(m["gold"])
        is_score[i] = (m["task_type"] == "score")
    return opt.to(dev), tgt.to(dev), msk.to(dev), gold.to(dev), is_score.to(dev)


def option_logits(gen, codec, ctx, P, opt_codes, pad_mask):
    """Single-level forward, then gather the option-code logits. ctx [B,P], opt_codes [B,M] -> [B,M]."""
    z_prefix = codec.encoder.wte(ctx)[:, :P, :]
    q0 = gen.build_l0_query_input(ctx.size(0), z_prefix.dtype)
    x = torch.cat([z_prefix, q0], dim=1)
    logits = gen(x, prefix_pad_mask=pad_mask)        # [B, 1, codebook]
    return logits[:, 0, :].gather(1, opt_codes)      # [B, M]
