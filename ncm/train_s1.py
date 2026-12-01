"""Train NCM-S1 (or the single-level baseline) on decision forms. Config-driven: the same code trains the
multi-level model (decisions.yaml) and the one-pass baseline (decisions-baseline.yaml); only the level
ladder differs. Two stages: the VQ-VAE tokenizer over the answer slots, then the Next-Concept generator
conditioned on the context prefix. Reuses the training contract validated on Sudoku (oracle probe).

    python -m ncm.train_s1 --stage tokenizer --config ncm/configs/decisions.yaml --data outputs/s1-data --out outputs/s1-ncm
    python -m ncm.train_s1 --stage generator --config ncm/configs/decisions.yaml --data outputs/s1-data --out outputs/s1-ncm
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import ncm.ncm_build as ncm_build
from ncm.s1_tokenize import PAD_ID


def lr_at(step, warmup, total, peak, floor):
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t))


def level_weights(levels, gamma, device):
    K = len(levels)
    w_level = torch.tensor([(K / lv) ** gamma for lv in levels], device=device, dtype=torch.float32)
    w_level = w_level / w_level.sum() * K
    return torch.cat([w_level[k].expand(int(levels[k])) for k in range(K)])


def corrupt_codes(idx, levels, vocab, mean_rate, gen):
    """Replace a fraction of input codes per level with random codes, linearly decreasing across levels."""
    if mean_rate <= 0:
        return idx
    out = idx.clone()
    K = len(levels)
    off = 0
    for k in range(K):
        lv = int(levels[k])
        rate = mean_rate * 2 * (K - k) / (K + 1) / K * K  # linear decrease, mean ~ mean_rate
        rate = max(0.0, min(1.0, mean_rate * (2.0 * (K - k) / (K + 1))))
        if rate > 0:
            m = (torch.rand(idx.size(0), lv, generator=gen, device=idx.device) < rate)
            r = torch.randint(0, vocab, (idx.size(0), lv), generator=gen, device=idx.device)
            out[:, off:off + lv] = torch.where(m, r, out[:, off:off + lv])
        off += lv
    return out


def load_split(data_dir, name, device):
    d = torch.load(os.path.join(data_dir, f"{name}.pt"))
    return d["context"].to(device), d["answer"].to(device)


@torch.no_grad()
def recon_eval(vqvae, answers, device, batch=512):
    vqvae.eval()
    tok_ok = slot_ok = n = 0
    for i in range(0, answers.size(0), batch):
        x = answers[i:i + batch].to(device)
        logits, *_ = vqvae(x)
        pred = logits.argmax(-1)
        tok_ok += (pred == x).float().sum().item()
        slot_ok += (pred == x).all(dim=1).float().sum().item()
        n += x.size(0)
    vqvae.train()
    return tok_ok / (n * answers.size(1)), slot_ok / n


def train_tokenizer(a, cfg, dev):
    vqvae = ncm_build.build_vqvae(cfg).to(dev).train()
    _, ans_tr = load_split(a.data, "train", "cpu")
    _, ans_hl = load_split(a.data, "dev", "cpu")
    ans_tr, ans_hl = ans_tr.to(dev), ans_hl.to(dev)
    print(f"[tok] train={tuple(ans_tr.shape)} dev={tuple(ans_hl.shape)} in_vocab={cfg.tokenizer.vqvae.in_vocab_size}", flush=True)
    params = [p for p in vqvae.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    t0 = time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.warmup, a.steps, a.lr, a.min_lr)
        sel = torch.randint(0, ans_tr.size(0), (a.batch,), device=dev)
        x = ans_tr[sel]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, vq_loss, *_ = vqvae(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), x.reshape(-1))
            loss = ce + vq_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        if step % 200 == 0 or step == a.steps - 1:
            print(f"[tok] step {step:5d} lr {opt.param_groups[0]['lr']:.2e} ce {ce.item():.4f} vq {float(vq_loss):.4f} "
                  f"({(time.time()-t0)/max(1,step+1)*1000:.0f} ms/step)", flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            tacc, sacc = recon_eval(vqvae, ans_hl, dev)
            print(f"[tok] step {step:5d} HELD token-acc {tacc:.4f} slot-acc {sacc:.4f}", flush=True)
            torch.save({"model": vqvae.state_dict(), "step": step, "token_acc": tacc, "slot_acc": sacc},
                       os.path.join(a.out, "tokenizer.pt"))
    print(f"[tok] done in {(time.time()-t0)/60:.1f} min", flush=True)


def train_generator(a, cfg, dev):
    codec = ncm_build.build_vqvae(cfg).to(dev)
    codec.load_state_dict(torch.load(os.path.join(a.out, "tokenizer.pt"), map_location="cpu")["model"], strict=True)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    gen = ncm_build.build_generator(cfg, codec).to(dev).train()

    P = int(cfg.model.prefix_len)
    levels = list(codec.vq.levels)
    vocab = int(cfg.tokenizer.vqvae.vqvae_vocab_size[0])
    wpos = level_weights(levels, a.gamma, dev)
    rng = torch.Generator(device=dev); rng.manual_seed(a.seed)

    ctx_tr, ans_tr = load_split(a.data, "train", dev)
    with torch.no_grad():
        idx_tr = torch.cat([codec.encode(ans_tr[i:i+1024]) for i in range(0, ans_tr.size(0), 1024)], dim=0)
    print(f"[gen] levels={levels} sumL={sum(levels)} P={P} train={tuple(ctx_tr.shape)} "
          f"idx={tuple(idx_tr.shape)} corrupt={a.corrupt}", flush=True)

    params = [p for p in gen.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    t0 = time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.warmup, a.steps, a.lr, a.min_lr)
        sel = torch.randint(0, ctx_tr.size(0), (a.batch,), device=dev)
        ctx = ctx_tr[sel]; idx = idx_tr[sel]
        pad_mask = (ctx == PAD_ID)
        with torch.no_grad():
            idx_in = corrupt_codes(idx, levels, vocab, a.corrupt, rng)
            z_prefix = codec.encoder.wte(ctx)[:, :P, :]
            q0 = gen.build_l0_query_input(ctx.size(0), z_prefix.dtype)
            if len(levels) > 1:
                # Multi-level: level-0 queries followed by the cumulative-reconstruction inputs of levels 1..K-1.
                ncm_in = codec.vq.idx_to_ncm_input(idx_in)
                x_target = torch.cat([q0, ncm_in], dim=1)
            else:
                # Single-level baseline: all slots predicted from the level-0 queries in one pass, no refinement.
                x_target = q0
            x = torch.cat([z_prefix, x_target], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = gen(x, prefix_pad_mask=pad_mask)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), idx.reshape(-1), reduction="none").view(idx.size(0), -1)
            loss = (ce * wpos[None, :]).sum(dim=1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        if step % 100 == 0 or step == a.steps - 1:
            print(f"[gen] step {step:5d} lr {opt.param_groups[0]['lr']:.2e} wloss {float(loss):.4f} "
                  f"({(time.time()-t0)/max(1,step+1)*1000:.0f} ms/step)", flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            torch.save({"model": gen.state_dict(), "step": step}, os.path.join(a.out, "generator.pt"))
    print(f"[gen] done in {(time.time()-t0)/60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tokenizer", "generator"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="outputs/s1-data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--corrupt", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    cfg = OmegaConf.load(a.config)
    if a.stage == "tokenizer":
        a.lr, a.min_lr, a.warmup = 5e-4, 5e-5, 500
        train_tokenizer(a, cfg, a.device)
    else:
        train_generator(a, cfg, a.device)


if __name__ == "__main__":
    main()
