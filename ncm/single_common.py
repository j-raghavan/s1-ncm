"""Shared single-field readout. At one level the letter-to-code map is close to a bijection, so the
generator final-level code logits restricted to a field option-letter codes are the option logits, and
train and eval read the decision the same way. A single-token VQ does not always separate every one of
the 17 possible letters; the frequent letters (through G) are separated, which covers the shipped eval
splits (custom_test uses at most 7 options, dev at most 5). A training row whose own options happen to
collide to one code is dropped (reported), so the readout is never ambiguous within a scored row.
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
    """Per-row option codes [N,M], soft target [N,M], mask [N,M], gold index [N], is_score [N], keep [N].

    keep is False for a row whose option letters collide to the same code (its decision would be
    ambiguous); callers drop those rows. For the shipped eval splits no row collides.
    """
    M = max(len(m["letters"]) for m in meta)
    N = len(meta)
    opt = torch.zeros(N, M, dtype=torch.long)
    tgt = torch.zeros(N, M, dtype=torch.float)
    msk = torch.zeros(N, M, dtype=torch.bool)
    gold = torch.zeros(N, dtype=torch.long)
    is_score = torch.zeros(N, dtype=torch.bool)
    keep = torch.ones(N, dtype=torch.bool)
    for i, m in enumerate(meta):
        n = len(m["letters"])
        codes = [code_of[L] for L in m["letters"]]
        if len(set(codes)) != n:
            keep[i] = False
            continue
        opt[i, :n] = torch.tensor(codes)
        tgt[i, :n] = torch.tensor(m["target"])
        msk[i, :n] = True
        gold[i] = m["letters"].index(m["gold"])
        is_score[i] = (m["task_type"] == "score")
    return (opt.to(dev), tgt.to(dev), msk.to(dev), gold.to(dev), is_score.to(dev), keep.to(dev))


def option_logits(gen, codec, ctx, P, opt_codes, pad_mask):
    """Single-level forward, then gather the option-code logits. ctx [B,P], opt_codes [B,M] -> [B,M]."""
    z_prefix = codec.encoder.wte(ctx)[:, :P, :]
    q0 = gen.build_l0_query_input(ctx.size(0), z_prefix.dtype)
    x = torch.cat([z_prefix, q0], dim=1)
    logits = gen(x, prefix_pad_mask=pad_mask)        # [B, 1, codebook]
    return logits[:, 0, :].gather(1, opt_codes)      # [B, M]
