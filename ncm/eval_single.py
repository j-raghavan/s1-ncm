"""Evaluate the single-field NCM-S1 classifier on the shipped custom splits.

Read each question option distribution from the generator (single-level code logits restricted to the
option-letter codes), and report accuracy, 10-bin ECE and multiclass Brier, per task type and overall,
raw and after per-task temperature calibration fitted on dev only. Dev selects and calibrates; test is
read once.

    python -m ncm.eval_single --config ncm/configs/decisions-single.yaml --ckpt-dir outputs/s1-single --data outputs/s1-single
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from omegaconf import OmegaConf

import ncm.ncm_build as ncm_build
from ncm.s1_tokenize import PAD_ID
from ncm.single_common import build_code_map, option_logits, pack_options

NEG = torch.finfo(torch.float32).min
TASK_ORDER = ["choice", "noul", "score"]


@torch.no_grad()
def collect_logits(gen, codec, ctx, P, opt, dev, batch=256):
    gen.eval()
    rows = []
    for i in range(0, ctx.size(0), batch):
        c = ctx[i:i + batch].to(dev)
        pad = (c == PAD_ID)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ol = option_logits(gen, codec, c, P, opt[i:i + batch], pad)
        rows.append(ol.float().cpu())
    return torch.cat(rows, 0)


def probs_from(ol, msk, T):
    z = (ol / T).masked_fill(~msk, NEG)
    return torch.softmax(z, -1)


def ece_10bin(conf, correct, n):
    edges = torch.linspace(0, 1, 11)
    ece = 0.0
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (m.float().sum() / n).item() * abs(correct[m].mean().item() - conf[m].mean().item())
    return ece


def metrics(ol, msk, gold, T):
    """ol, msk [N,M]; gold [N]. Returns acc, ece (10-bin), brier, nll over these rows."""
    p = probs_from(ol, msk, T)
    conf, pred = p.max(-1)
    correct = (pred == gold).float()
    onehot = torch.zeros_like(p).scatter_(1, gold[:, None], 1.0)
    brier = (((p - onehot) ** 2) * msk).sum(-1).mean().item()
    nll = -(p.gather(1, gold[:, None]).clamp_min(1e-12).log()).mean().item()
    return {"acc": correct.mean().item(), "ece": ece_10bin(conf, correct, ol.size(0)),
            "brier": brier, "nll": nll, "n": ol.size(0)}


def fit_temperature(ol, msk, gold):
    best_T, best_nll = 1.0, float("inf")
    for T in torch.linspace(0.3, 6.0, 115).tolist():
        nll = metrics(ol, msk, gold, T)["nll"]
        if nll < best_nll:
            best_nll, best_T = nll, T
    return best_T


def load_split(data, name):
    d = torch.load(os.path.join(data, f"{name}.pt"))
    meta = json.load(open(os.path.join(data, f"{name}.meta.json")))
    return d["context"], meta


def by_type(meta):
    idx = {}
    for i, m in enumerate(meta):
        idx.setdefault(m["task_type"], []).append(i)
    return {k: torch.tensor(v) for k, v in idx.items()}


def report(tag, ol, msk, gold, meta, Tmap):
    groups = by_type(meta)
    print(f"--- {tag} ---", flush=True)
    print(f"{'slice':<10}{'n':>6}{'acc':>9}{'ece':>9}{'brier':>9}{'T':>7}", flush=True)
    for typ in TASK_ORDER:
        if typ not in groups:
            continue
        sel = groups[typ]
        T = Tmap.get(typ, 1.0)
        r = metrics(ol[sel], msk[sel], gold[sel], T)
        print(f"{typ:<10}{r['n']:>6}{r['acc']:>9.4f}{r['ece']:>9.4f}{r['brier']:>9.4f}{T:>7.2f}", flush=True)
    # overall with the per-type T baked in per row
    p = torch.zeros(ol.size(0), ol.size(1))
    for typ, sel in groups.items():
        p[sel] = probs_from(ol[sel], msk[sel], Tmap.get(typ, 1.0))
    conf, pred = p.max(-1)
    correct = (pred == gold).float()
    onehot = torch.zeros_like(p).scatter_(1, gold[:, None], 1.0)
    brier = (((p - onehot) ** 2) * msk).sum(-1).mean().item()
    ece = ece_10bin(conf, correct, ol.size(0))
    print(f"{'overall':<10}{ol.size(0):>6}{correct.mean().item():>9.4f}{ece:>9.4f}{brier:>9.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--data", default="outputs/s1-single")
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
    P = int(cfg.model.prefix_len)
    code_of = build_code_map(codec, dev)

    out = {}
    for name in ["dev", "test"]:
        ctx, meta = load_split(a.data, name)
        opt, _, msk, gold, _, keep = pack_options(meta, code_of, dev)
        kept = keep.nonzero(as_tuple=True)[0]
        if int((~keep).sum()):
            print(f"[single-eval] {name}: dropped {int((~keep).sum())} colliding rows", flush=True)
        ctx = ctx[kept.cpu()]
        opt = opt[kept]
        meta = [meta[i] for i in kept.tolist()]
        ol = collect_logits(gen, codec, ctx, P, opt, dev)
        out[name] = (ol, msk[kept].cpu(), gold[kept].cpu(), meta)

    dev_ol, dev_msk, dev_gold, dev_meta = out["dev"]
    groups = by_type(dev_meta)
    Tmap = {typ: fit_temperature(dev_ol[sel], dev_msk[sel], dev_gold[sel]) for typ, sel in groups.items()}

    ones = {}
    for name in ["dev", "test"]:
        ol, msk, gold, meta = out[name]
        report(f"{name} RAW (T=1)", ol, msk, gold, meta, ones)
        report(f"{name} CALIBRATED (per-type T from dev)", ol, msk, gold, meta, Tmap)
    print(f"[single-eval] per-type T = {json.dumps({k: round(v, 3) for k, v in Tmap.items()})}", flush=True)


if __name__ == "__main__":
    main()
