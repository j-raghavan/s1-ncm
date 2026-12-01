"""Evaluate an NCM-S1 model (or the baseline) on held decision forms.

Generate the answer for each form coarse to fine, decode the final level to GPT-2-vocab logits at each
answer slot, read each field's option distribution with the letter readout, and score:
  - full-form exact-match: every field of the form correct at once (the joint-consistency headline);
  - per-field accuracy.
Run it for decisions.yaml (NCM-S1) and decisions-baseline.yaml (one-pass) and compare the exact-match.

    python -m ncm.eval_s1 --config ncm/configs/decisions.yaml --ckpt-dir outputs/s1-ncm --data outputs/s1-data --split test
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from omegaconf import OmegaConf

import ncm.ncm_build as ncm_build
from ncm.s1_tokenize import letter_ids


@torch.no_grad()
def generate_answers(gen, codec, ctx, dev, batch=200):
    """Return predicted GPT-2 token id per answer slot: [N, L]."""
    gen.eval()
    preds = []
    for i in range(0, ctx.size(0), batch):
        c = ctx[i:i + batch].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = gen.generate(None, c, temperature=1.0, top_k=1, top_p=1.0,
                               use_kv_cache=True, cfg_scale=0.0, return_latent=True)
            latent = out[1] if isinstance(out, (tuple, list)) else out
            logits = codec.decoder(latent)             # [B, L, vocab]
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds, dim=0)


def score(pred_tokens, meta):
    """pred_tokens: [N, L] GPT-2 ids. meta: per-form field list. Full-form exact-match + per-field acc."""
    lid = letter_ids()
    forms_ok = 0
    field_ok = field_n = 0
    for i, m in enumerate(meta):
        all_ok = True
        for j, f in enumerate(m["fields"]):
            opt_ids = [lid[L] for L in f["letters"]]
            # pick the option whose letter token id the model put at this slot; if none match, nearest by id
            tok = int(pred_tokens[i, j])
            pred_letter = f["letters"][opt_ids.index(tok)] if tok in opt_ids else None
            ok = (pred_letter == f["gold"])
            field_ok += int(ok); field_n += 1
            all_ok = all_ok and ok
        forms_ok += int(all_ok)
    return forms_ok / len(meta), field_ok / field_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--data", default="outputs/s1-data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    cfg = OmegaConf.load(a.config)
    codec = ncm_build.build_vqvae(cfg).to(dev)
    codec.load_state_dict(torch.load(os.path.join(a.ckpt_dir, "tokenizer.pt"), map_location="cpu")["model"], strict=True)
    codec.eval()
    gen = ncm_build.build_generator(cfg, codec).to(dev)
    gen.load_state_dict(torch.load(os.path.join(a.ckpt_dir, "generator.pt"), map_location="cpu")["model"], strict=True)
    gen.eval()

    d = torch.load(os.path.join(a.data, f"{a.split}.pt"))
    meta = json.load(open(os.path.join(a.data, f"{a.split}.meta.json")))
    pred = generate_answers(gen, codec, d["context"], dev)
    exact, field = score(pred, meta)
    print(f"[eval] {a.config} split={a.split} forms={len(meta)} levels={list(codec.vq.levels)} "
          f"FULL-FORM-EXACT {exact:.4f} per-field {field:.4f}", flush=True)


if __name__ == "__main__":
    main()
