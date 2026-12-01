"""Train the Next-Concept Transformer generator on a frozen Sudoku tokenizer, from scratch.

Reimplements stage-2 training per the NCM paper (Algorithm 1): all K levels predicted in one pass with a
per-level-weighted cross-entropy against the tokenizer's codes, conditioned on the puzzle prefix through
the prefix-LM / block-diagonal attention. The input/target layout is the one the oracle probe validated
against the released checkpoints (full-idx target; input = [l0 queries; idx_to_ncm_input(idx)]; prefix =
encoder.wte(puzzle)). Optional conditioning corruption makes the generator robust to its own code errors.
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
    per_pos = torch.cat([w_level[k].expand(int(levels[k])) for k in range(len(levels))])
    return per_pos  # [sum(levels)], sums to 1


def corrupt_codes(idx, levels, vocab, mean_rate, rng):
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
            rand = torch.randint(0, int(vocab), block.shape, device=idx.device)
            out[:, off:off + lam] = torch.where(mask, rand, block)
        off += lam
    return out


@torch.no_grad()
def solve_rate(gen, codec, puzzles, solutions, device, batch=200, top_k=1):
    gen.eval()
    ok = n = 0
    for i in range(0, puzzles.size(0), batch):
        pz = puzzles[i:i + batch].to(device)
        so = solutions[i:i + batch].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, latent = gen.generate(None, pz, temperature=1.0, top_k=top_k, top_p=1.0,
                                     use_kv_cache=True, return_latent=True)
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
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--corrupt", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-n", type=int, default=100000)
    ap.add_argument("--held-n", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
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

    P = int(cfg.model.prefix_len)
    levels = list(codec.vq.levels)
    vocab = int(cfg.tokenizer.vqvae.vqvae_vocab_size[0])
    wpos = level_weights(levels, a.gamma, dev)
    rng = torch.Generator(device=dev)

    pz_tr, so_tr = make_dataset(a.train_n, a.difficulty, seed=a.seed)
    pz_hl, so_hl = make_dataset(a.held_n, a.difficulty, seed=a.seed + 10_000)
    pz_tr = torch.tensor(pz_tr, dtype=torch.long); so_tr = torch.tensor(so_tr, dtype=torch.long)
    pz_hl = torch.tensor(pz_hl, dtype=torch.long); so_hl = torch.tensor(so_hl, dtype=torch.long)
    print(f"[gen] difficulty={a.difficulty} levels={levels} sumL={sum(levels)} P={P} "
          f"train={pz_tr.shape} gamma={a.gamma} corrupt={a.corrupt}", flush=True)

    params = [p for p in gen.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.warmup, a.steps, a.lr, a.min_lr)
        micro = a.batch // a.accum
        ce_acc = 0.0
        for _ in range(a.accum):
            sel = torch.randint(0, pz_tr.size(0), (micro,))
            pz = pz_tr[sel].to(dev); so = so_tr[sel].to(dev)
            with torch.no_grad():
                idx = codec.encode(so)                                  # [B, sumL] clean target
                idx_in = corrupt_codes(idx, levels, vocab, a.corrupt, rng)
                ncm_in = codec.vq.idx_to_ncm_input(idx_in)              # [B, sumL-l0, embed]
                q0 = gen.build_l0_query_input(micro, ncm_in.dtype)
                x_target = torch.cat([q0, ncm_in], dim=1)              # [B, sumL, embed]
                z_prefix = codec.encoder.wte(pz)[:, :P, :]
                x = torch.cat([z_prefix, x_target], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = gen(x)                                        # [B, sumL, vocab]
                ce_pos = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                         idx.reshape(-1), reduction="none").view(idx.size(0), -1)
                loss = (ce_pos * wpos[None, :]).sum(dim=1).mean() / a.accum
            loss.backward()
            ce_acc += float(loss) * a.accum / a.accum
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 100 == 0 or step == a.steps - 1:
            print(f"[gen] step {step:6d} lr {opt.param_groups[0]['lr']:.2e} wloss {ce_acc:.4f} "
                  f"({(time.time()-t0)/max(1,step+1)*1000:.0f} ms/step)", flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            sr = solve_rate(gen, codec, pz_hl, so_hl, dev)
            print(f"[gen] step {step:6d} HELD solve-rate {sr:.4f}", flush=True)
            torch.save({"model": gen.state_dict(), "step": step, "solve_rate": sr},
                       os.path.join(a.out, "generator.pt"))
    print(f"[gen] done in {(time.time()-t0)/60:.1f} min -> {a.out}/generator.pt", flush=True)


if __name__ == "__main__":
    main()
