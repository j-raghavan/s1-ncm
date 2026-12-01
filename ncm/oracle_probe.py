"""Oracle probe: validate the reimplemented training contract against the released NCM checkpoints.

Loads a released tokenizer + generator (frozen) and checks two things:
  (a) the tokenizer round-trips held-out boards at near 100% exact token accuracy;
  (b) under the teacher-forcing layout my trainer uses (full-idx target; input = [l0 queries;
      idx_to_ncm_input(idx)]; prefix = encoder.wte(puzzle)), the frozen generator predicts its own
      codes at low cross-entropy / high top-1 accuracy.
If (b) is near chance, the training layout is wrong. This is the gate before any from-scratch training.
"""
from __future__ import annotations

import argparse
import math
import os
import pickle

import torch
import torch.nn.functional as F
from models.next_concept import NextConceptTransformer
from omegaconf import OmegaConf
from tokenization.vqvae_tokenizer import VQVAETokenizer

import ncm_build  # noqa: F401  (puts the vendored NCM modules on the path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True, help="dir with tokenizer.pt, generator.pt, config.yaml")
    ap.add_argument("--data", required=True, help="dir with puzzles.pickle, solutions.pickle")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = a.device
    cfg = OmegaConf.load(os.path.join(a.artifacts, "config.yaml"))
    cfg.tokenizer.vqvae.checkpoint_path = os.path.join(a.artifacts, "tokenizer.pt")
    tok = VQVAETokenizer.from_config(cfg.tokenizer)
    codec = tok.vqvae.to(dev).eval()
    gen = NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
    gen.load_state_dict(torch.load(os.path.join(a.artifacts, "generator.pt"),
                                   map_location="cpu", weights_only=True)["model"], strict=True)

    P = int(cfg.model.prefix_len)
    puz = pickle.load(open(os.path.join(a.data, "puzzles.pickle"), "rb"))
    sol = pickle.load(open(os.path.join(a.data, "solutions.pickle"), "rb"))
    pz = torch.tensor(puz[:a.n], device=dev)
    so = torch.tensor(sol[:a.n], device=dev)

    with torch.no_grad():
        idx = codec.encode(so)
        tok_acc = (codec.decode(idx).argmax(-1) == so).float().mean().item()
        ncm_in = codec.vq.idx_to_ncm_input(idx)
        q0 = gen.build_l0_query_input(a.n, ncm_in.dtype)
        x = torch.cat([codec.encoder.wte(pz)[:, :P, :], torch.cat([q0, ncm_in], dim=1)], dim=1)
        logits = gen(x)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), idx.reshape(-1)).item()
        top1 = (logits.argmax(-1) == idx).float().mean().item()

    vocab = int(cfg.tokenizer.vqvae.vqvae_vocab_size[0])
    ok = tok_acc > 0.99 and top1 > 0.5
    print(f"tokenizer exact-token acc : {tok_acc:.4f}  (target > 0.99)")
    print(f"teacher-forcing CE        : {ce:.4f}  (random ~ {math.log(vocab):.3f})")
    print(f"teacher-forcing top1 code : {top1:.4f}  (chance ~ {1.0/vocab:.3f})")
    print("PROBE:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
