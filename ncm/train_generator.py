"""Train the Next-Concept Transformer generator on a frozen Sudoku tokenizer, from scratch.

Reimplements stage-2 training per the NCM paper (Algorithm 1): all K levels predicted in one pass with a
per-level-weighted cross-entropy against the tokenizer's codes, conditioned on the puzzle prefix through
the prefix-LM / block-diagonal attention. The input/target layout is the one the oracle probe validated
against the released checkpoints (full-idx target; input = [l0 queries; idx_to_ncm_input(idx)]; prefix =
encoder.wte(puzzle)).

The frozen tokenizer's codes are constant for a fixed board set, so they are precomputed once rather than
recomputed every step (codec.encode, the 12-level residual-quantization loop, was the dominant per-step
cost). With no conditioning corruption the per-level inputs idx_to_ncm_input(idx) are constant too and are
cached as well; with corruption they are rebuilt per step from the corrupted codes. The target stays the
clean full-idx and the training math is unchanged.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F

import ncm_build
from sudoku_data import make_dataset


def lr_at(step, warmup, total, peak, floor):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t))


def level_weights(levels, gamma, device):
    """Per-code weight w_k = lambda_k^-gamma / sum_j lambda_j^(1-gamma); gamma=0 => equal per code."""
    lam = torch.tensor([float(x) for x in levels], device=device)
    denom = (lam ** (1.0 - gamma)).sum()
    w_level = (lam ** (-gamma)) / denom
    return torch.cat([w_level[k].expand(int(levels[k])) for k in range(len(levels))])


def corrupt_codes(idx, levels, vocab, mean_rate):
    """Replace a fraction of INPUT codes per level (linearly decreasing, mean mean_rate) with random codes."""
    if mean_rate <= 0:
        return idx
    K = len(levels)
    out = idx.clone()
    off = 0
    for k in range(K):
        lam = int(levels[k])
        rate = mean_rate * 2.0 * (K - 1 - k) / max(1, K - 1)
        if rate > 0:
            block = out[:, off:off + lam]
            mask = torch.rand_like(block, dtype=torch.float) < rate
            out[:, off:off + lam] = torch.where(mask, torch.randint(0, int(vocab), block.shape, device=idx.device), block)
        off += lam
    return out


@torch.no_grad()
def encode_cache(codec, solutions, want_ncm, dev, chunk=512):
    """Precompute the frozen tokenizer codes (and per-level inputs) for a fixed board set, once."""
    idx_parts, ncm_parts = [], []
    for i in range(0, solutions.size(0), chunk):
        if i % (chunk * 8) == 0:
            print(f"[gen] precompute {i}/{solutions.size(0)}", flush=True)
        so = solutions[i:i + chunk].to(dev)
        idx = codec.encode(so)
        idx_parts.append(idx.to("cpu"))
        if want_ncm:
            ncm_parts.append(codec.vq.idx_to_ncm_input(idx).float().to("cpu"))
    return torch.cat(idx_parts), (torch.cat(ncm_parts) if want_ncm else None)


@torch.no_grad()
def solve_rate(gen, codec, puzzles, solutions, device, batch=200, top_k=1):
    gen.eval()
    ok = n = 0
    for i in range(0, puzzles.size(0), batch):
        pz = puzzles[i:i + batch].to(device)
        so = solutions[i:i + batch].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, latent = gen.generate(None, pz, temperature=1.0, top_k=top_k, top_p=1.0,
                                     use_kv_cache=True, soft_decisions=True, soft_temperature=1.0,
                                     return_latent=True)
            pred = codec.decoder(latent).argmax(-1)
        ok += (pred == so).all(dim=1).float().sum().item()
        n += pz.size(0)
    gen.train()
    return ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--corrupt", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-n", type=int, default=20000)
    ap.add_argument("--held-n", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compile", type=int, default=1)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = a.device
    cfg = ncm_build.load_cfg(a.difficulty)
    codec = ncm_build.build_vqvae(cfg).to(dev)
    codec.load_state_dict(torch.load(a.tokenizer, map_location="cpu")["model"], strict=True)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    gen = ncm_build.build_generator(cfg, codec).to(dev).train()
    if a.compile:
        torch._dynamo.config.cache_size_limit = 256
        gen.transformer.blocks = torch.nn.ModuleList(
            [torch.compile(b, dynamic=False) for b in gen.transformer.blocks])

    P = int(cfg.model.prefix_len)
    levels = list(codec.vq.levels)
    vocab = int(cfg.tokenizer.vqvae.vqvae_vocab_size[0])
    wpos = level_weights(levels, a.gamma, dev)

    pz_tr, so_tr = make_dataset(a.train_n, a.difficulty, seed=a.seed)
    pz_hl, so_hl = make_dataset(a.held_n, a.difficulty, seed=a.seed + 10_000)
    pz_tr = torch.tensor(pz_tr, dtype=torch.long)
    pz_hl = torch.tensor(pz_hl, dtype=torch.long)
    so_hl = torch.tensor(so_hl, dtype=torch.long)

    cache_ncm = a.corrupt == 0
    idx_tr, ncm_tr = encode_cache(codec, torch.tensor(so_tr, dtype=torch.long), cache_ncm, dev)
    print(f"[gen] difficulty={a.difficulty} levels={levels} sumL={sum(levels)} P={P} "
          f"train={pz_tr.shape} gamma={a.gamma} corrupt={a.corrupt} "
          f"cached idx={tuple(idx_tr.shape)} ncm={'none' if ncm_tr is None else tuple(ncm_tr.shape)}", flush=True)

    params = [p for p in gen.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.warmup, a.steps, a.lr, a.min_lr)
        micro = a.batch // a.accum
        wloss = 0.0
        for _ in range(a.accum):
            sel = torch.randint(0, idx_tr.size(0), (micro,))
            idx = idx_tr[sel].to(dev)
            pz = pz_tr[sel].to(dev)
            with torch.no_grad():
                if cache_ncm:
                    ncm_in = ncm_tr[sel].to(dev)
                else:
                    ncm_in = codec.vq.idx_to_ncm_input(corrupt_codes(idx, levels, vocab, a.corrupt))
                q0 = gen.build_l0_query_input(micro, ncm_in.dtype)
                x = torch.cat([codec.encoder.wte(pz)[:, :P, :], torch.cat([q0, ncm_in], dim=1)], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = gen(x)
                ce_pos = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                         idx.reshape(-1), reduction="none").view(idx.size(0), -1)
                loss = (ce_pos * wpos[None, :]).sum(dim=1).mean() / a.accum
            loss.backward()
            wloss += float(loss.detach()) * a.accum
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 100 == 0 or step == a.steps - 1:
            print(f"[gen] step {step:6d} lr {opt.param_groups[0]['lr']:.2e} wloss {wloss:.4f} "
                  f"({(time.time()-t0)/max(1,step+1)*1000:.0f} ms/step)", flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            sr = solve_rate(gen, codec, pz_hl, so_hl, dev)
            print(f"[gen] step {step:6d} HELD solve-rate {sr:.4f}", flush=True)
            torch.save({"model": gen.state_dict(), "step": step, "solve_rate": sr},
                       os.path.join(a.out, "generator.pt"))
    print(f"[gen] done in {(time.time()-t0)/60:.1f} min -> {a.out}/generator.pt", flush=True)


if __name__ == "__main__":
    main()
