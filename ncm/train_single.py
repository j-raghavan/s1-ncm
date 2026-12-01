"""Train the single-field NCM-S1 generator with the soft teacher target.

The tokenizer is trained first with the shared loop (python -m ncm.train_s1 --stage tokenizer
--config ncm/configs/decisions-single.yaml ...). Here I train the generator: a single-level, one-pass
conditional classifier (the hierarchy is degenerate at L=1), reading the option-letter codes and scoring
them against the teacher distribution with the proper-scoring decision loss.

    python -m ncm.train_single --config ncm/configs/decisions-single.yaml --data outputs/s1-single --out outputs/s1-single --steps 4000 --batch 256
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from omegaconf import OmegaConf

import ncm.ncm_build as ncm_build
from ncm.decision_loss import decision_loss_batched
from ncm.s1_tokenize import PAD_ID
from ncm.single_common import build_code_map, option_logits, pack_options
from ncm.train_s1 import load_split, lr_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="outputs/s1-single")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    cfg = OmegaConf.load(a.config)

    codec = ncm_build.build_vqvae(cfg).to(dev)
    codec.load_state_dict(torch.load(os.path.join(a.out, "tokenizer.pt"), map_location="cpu")["model"], strict=True)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    gen = ncm_build.build_generator(cfg, codec).to(dev).train()

    P = int(cfg.model.prefix_len)
    code_of = build_code_map(codec, dev)
    ctx_tr, _ = load_split(a.data, "train", dev)
    meta_tr = json.load(open(os.path.join(a.data, "train.meta.json")))
    opt, tgt, msk, gold, is_score, keep = pack_options(meta_tr, code_of, dev)
    kept = keep.nonzero(as_tuple=True)[0]
    ctx_tr = ctx_tr[kept]; opt = opt[kept]; tgt = tgt[kept]; msk = msk[kept]; is_score = is_score[kept]
    print(f"[single-gen] dropped {int((~keep).sum())} train rows with colliding option codes", flush=True)
    print(f"[single-gen] train={tuple(ctx_tr.shape)} options<=({opt.size(1)}) "
          f"score_rows={int(is_score.sum())} levels={list(codec.vq.levels)}", flush=True)

    params = [p for p in gen.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    t0 = time.time()
    for step in range(a.steps):
        for g in optim.param_groups:
            g["lr"] = lr_at(step, a.warmup, a.steps, a.lr, a.min_lr)
        sel = torch.randint(0, ctx_tr.size(0), (a.batch,), device=dev)
        c = ctx_tr[sel]
        pad = (c == PAD_ID)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ol = option_logits(gen, codec, c, P, opt[sel], pad)
            loss = decision_loss_batched(ol, tgt[sel], msk[sel], is_score[sel])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        optim.step()
        if step % 100 == 0 or step == a.steps - 1:
            print(f"[single-gen] step {step:5d} lr {optim.param_groups[0]["lr"]:.2e} loss {float(loss):.4f} "
                  f"({(time.time()-t0)/max(1,step+1)*1000:.0f} ms/step)", flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            torch.save({"model": gen.state_dict(), "step": step}, os.path.join(a.out, "generator.pt"))
    print(f"[single-gen] done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
