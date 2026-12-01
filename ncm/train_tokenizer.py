"""Train the multiscale residual VQ-VAE tokenizer on Sudoku boards, from scratch.

Reimplements the stage-1 training the NCM paper describes (the official repo ships no training code):
reconstruction cross-entropy plus the VQ commitment loss, with EMA codebooks and nested dropout handled
inside the vendored VQ-VAE under train(). Validates on held-out boards by exact token and board accuracy.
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


@torch.no_grad()
def evaluate(vqvae, boards, device, batch=512):
    vqvae.eval()
    tok_ok = brd_ok = n = 0
    for i in range(0, boards.size(0), batch):
        x = boards[i:i + batch].to(device)
        logits, *_ = vqvae(x)
        pred = logits.argmax(-1)
        tok_ok += (pred == x).float().sum().item()
        brd_ok += (pred == x).all(dim=1).float().sum().item()
        n += x.size(0)
    vqvae.train()
    return tok_ok / (n * boards.size(1)), brd_ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-n", type=int, default=50000)
    ap.add_argument("--held-n", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = a.device
    cfg = ncm_build.load_cfg(a.difficulty)
    vqvae = ncm_build.build_vqvae(cfg).to(dev).train()

    _, sol_train = make_dataset(a.train_n, a.difficulty, seed=a.seed)
    _, sol_held = make_dataset(a.held_n, a.difficulty, seed=a.seed + 10_000)
    train = torch.tensor(sol_train, dtype=torch.long)
    held = torch.tensor(sol_held, dtype=torch.long)
    print(f"[tok] difficulty={a.difficulty} train={train.shape} held={held.shape} "
          f"L={train.size(1)} vocab_in={cfg.tokenizer.vqvae.in_vocab_size}", flush=True)

    params = [p for p in vqvae.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.warmup, a.steps, a.lr, a.min_lr)
        micro = a.batch // a.accum
        ce_acc = vq_acc = 0.0
        for _ in range(a.accum):
            sel = torch.randint(0, train.size(0), (micro,))
            x = train[sel].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, vq_loss, *_ = vqvae(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), x.reshape(-1))
                loss = (ce + vq_loss) / a.accum
            loss.backward()
            ce_acc += ce.item() / a.accum
            vq_acc += float(vq_loss) / a.accum
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 100 == 0 or step == a.steps - 1:
            print(f"[tok] step {step:6d} lr {opt.param_groups[0]['lr']:.2e} "
                  f"ce {ce_acc:.4f} vq {vq_acc:.4f} ({(time.time()-t0)/max(1,step+1)*1000:.0f} ms/step)",
                  flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            tacc, bacc = evaluate(vqvae, held, dev)
            print(f"[tok] step {step:6d} HELD token-acc {tacc:.4f} board-acc {bacc:.4f}", flush=True)
            torch.save({"model": vqvae.state_dict(), "step": step,
                        "token_acc": tacc, "board_acc": bacc},
                       os.path.join(a.out, "tokenizer.pt"))
    print(f"[tok] done in {(time.time()-t0)/60:.1f} min -> {a.out}/tokenizer.pt", flush=True)


if __name__ == "__main__":
    main()
