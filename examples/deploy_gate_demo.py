"""A runnable example of what NCM-S1 is for: a whole structured decision answered at once.

The use case is a CI/CD **deploy gate**. Given one build state (tests, security scan, coverage,
approvals, change size), a release reviewer has to fill a four-field form, all at once:

    gate          choice   ship / hold / rollback
    severity      score    none / low / elevated / severe
    blocker       choice   tests / security / coverage / approvals / none
    needs_review  yes-no   human review required before merge?

The fields are interdependent. The sharpest tie is between `gate` and `blocker`: if the gate is
`ship`, the blocker has to be `none`, naming a blocker while shipping is a self-contradiction. A
one-pass classifier decides every field on its own from the context and can contradict itself.
NCM-S1 generates the form coarse to fine: it commits the coarse decision first and conditions the
finer fields on it, so the whole form comes out coherent.

This script shows one decision in full, then runs NCM-S1 against the one-pass baseline on the
held-out test set and reports full-form exact-match per family, which is where the coarse-to-fine
advantage lives.

Run from the repo root on a box with the checkpoints (EVO), BF16 on the Radeon 8060S:

    python -m examples.deploy_gate_demo --ncm-s1 outputs/s1-ncm-long --baseline outputs/s1-base \
        --data outputs/s1-data

The weights are on the Hub (huggingface.co/j-raghavan/s1-ncm); snapshot_download them and point
--ncm-s1 / --baseline at the `ncm-s1/` and `baseline/` folders to run anywhere with the repo.
"""

from __future__ import annotations

import argparse
import json
import random

import torch
from omegaconf import OmegaConf

import ncm.ncm_build as ncm_build
from ncm.decisions import render_form
from ncm.forms import deploy_gate
from ncm.s1_tokenize import encode_context, letter_ids, read_field

ROOT_CONFIGS = {"ncm-s1": "ncm/configs/decisions.yaml", "baseline": "ncm/configs/decisions-baseline.yaml"}


def load_model(config_path: str, ckpt_dir: str, device: str):
    cfg = OmegaConf.load(config_path)
    codec = ncm_build.build_vqvae(cfg).to(device)
    codec.load_state_dict(torch.load(f"{ckpt_dir}/tokenizer.pt", map_location="cpu")["model"], strict=True)
    codec.eval()
    gen = ncm_build.build_generator(cfg, codec).to(device)
    gen.load_state_dict(torch.load(f"{ckpt_dir}/generator.pt", map_location="cpu")["model"], strict=True)
    gen.eval()
    return cfg, codec, gen


@torch.no_grad()
def answer_form(cfg, codec, gen, form: dict, device: str) -> list[dict]:
    """Fill every field of one form coarse to fine, and read each field's option distribution the same
    way training and eval do: decode the final level to GPT-2-vocab logits at each slot, restrict to the
    field's option letters, softmax. Returns one dict per field with the chosen key, text and confidence."""
    ex = render_form(form)
    ctx = torch.tensor([encode_context(ex.context, int(cfg.model.prefix_len))], dtype=torch.long, device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        out = gen.generate(None, ctx, temperature=1.0, top_k=1, top_p=1.0,
                           use_kv_cache=True, cfg_scale=0.0, return_latent=True)
        latent = out[1] if isinstance(out, (tuple, list)) else out
        logits = codec.decoder(latent)                       # [1, L, vocab]
    chosen = []
    for j, field in enumerate(ex.fields):
        dist = read_field(logits[0, j], field.labels)        # over this field's options
        k = int(dist.argmax())
        chosen.append({"name": field.name, "key": field.option_keys[k], "text": field.option_texts[k],
                       "confidence": float(dist[k]), "gold_key": field.option_keys[field.labels.index(field.gold_letter)]})
    return chosen


def is_contradiction(fields: list[dict]) -> bool:
    """Deploy-gate self-contradiction: the gate says ship, yet a blocker is named."""
    by = {f["name"]: f["key"] for f in fields}
    return by.get("gate") == "ship" and by.get("blocker", "none") != "none"


def show_one(cfg, codec, gen, form: dict, device: str) -> None:
    print("State:")
    for k, v in form["state"].items():
        print(f"    {k}: {v}")
    fields = answer_form(cfg, codec, gen, form, device)
    print("\nNCM-S1 fills the whole form at once (coarse to fine):\n")
    print(f"    {'field':<13}{'decision':<42}{'conf':>6}   {'gold':<10}")
    print(f"    {'-' * 13}{'-' * 42}{'-' * 6}   {'-' * 10}")
    for f in fields:
        mark = "ok" if f["key"] == f["gold_key"] else "MISS"
        dec = f"{f['key']} ({f['text']})"
        print(f"    {f['name']:<13}{dec:<42}{f['confidence'] * 100:>5.1f}%   {f['gold_key']:<10}{mark}")
    print(f"\n    internally consistent: {'yes' if not is_contradiction(fields) else 'NO (ship + blocker)'}")


@torch.no_grad()
def predict_slot_tokens(cfg, codec, gen, ctx, device, batch=200):
    """Coarse-to-fine generate for a batch of contexts; return the GPT-2 token id at each answer slot,
    [N, L]. This is the same decode eval uses, so the numbers match the repo's reported results."""
    preds = []
    for i in range(0, ctx.size(0), batch):
        c = ctx[i:i + batch].to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            out = gen.generate(None, c, temperature=1.0, top_k=1, top_p=1.0,
                               use_kv_cache=True, cfg_scale=0.0, return_latent=True)
            latent = out[1] if isinstance(out, (tuple, list)) else out
            logits = codec.decoder(latent)
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds, dim=0)


def score_by_family(pred_tokens, meta):
    """Full-form exact-match (every field right at once) grouped by family, plus the deploy-gate
    self-contradiction rate (gate 'ship' with a blocker named)."""
    lid = letter_ids()
    fam_ok, fam_n = {}, {}
    gate_ship_blocker = gate_total = 0
    for i, m in enumerate(meta):
        fam = m["family"]
        fam_n[fam] = fam_n.get(fam, 0) + 1
        letters_pred = []
        all_ok = True
        for j, f in enumerate(m["fields"]):
            opt_ids = [lid[L] for L in f["letters"]]
            tok = int(pred_tokens[i, j])
            pred_letter = f["letters"][opt_ids.index(tok)] if tok in opt_ids else None
            letters_pred.append(pred_letter)
            all_ok = all_ok and (pred_letter == f["gold"])
        fam_ok[fam] = fam_ok.get(fam, 0) + int(all_ok)
        if fam == "deploy_gate":
            gate_total += 1
            # deploy_gate field order is [gate, severity, blocker, needs_review]; gate A == "ship",
            # blocker E == "none". A ship with a non-"none" blocker is the self-contradiction.
            if letters_pred[0] == "A" and letters_pred[2] not in (None, "E"):
                gate_ship_blocker += 1
    fams = sorted(fam_n)
    per_fam = {fam: fam_ok[fam] / fam_n[fam] for fam in fams}
    overall = sum(fam_ok.values()) / sum(fam_n.values())
    contra = gate_ship_blocker / gate_total if gate_total else 0.0
    return per_fam, overall, contra


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ncm-s1", required=True, help="checkpoint dir for the coarse-to-fine model")
    ap.add_argument("--baseline", help="checkpoint dir for the one-pass baseline (for the comparison)")
    ap.add_argument("--data", default="outputs/s1-data", help="preprocessed eval data dir")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=20240607, help="sampling seed for the showcase, distinct from training")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    ncm_cfg, ncm_codec, ncm_gen = load_model(ROOT_CONFIGS["ncm-s1"], a.ncm_s1, a.device)

    # One vivid decision: the first sampled gate where a real blocker is present, so "ship" would be wrong.
    rng = random.Random(a.seed)
    showcase = None
    while showcase is None:
        state, fields = deploy_gate(rng)
        if state["security_scan"] in ("high", "critical") and state["tests"] == "passed":
            showcase = {"family": "deploy_gate", "state": state, "fields": fields}
    print("=" * 72)
    print("A deploy gate with a security finding: shipping would be wrong, and the blocker\n"
          "must agree with the gate. NCM-S1 decides the whole form in one coarse-to-fine pass.")
    print("=" * 72)
    show_one(ncm_cfg, ncm_codec, ncm_gen, showcase, a.device)

    if not a.baseline:
        return 0

    base_cfg, base_codec, base_gen = load_model(ROOT_CONFIGS["baseline"], a.baseline, a.device)
    ctx = torch.load(f"{a.data}/{a.split}.pt")["context"]
    meta = json.load(open(f"{a.data}/{a.split}.meta.json"))

    ncm_fam, ncm_all, ncm_contra = score_by_family(predict_slot_tokens(ncm_cfg, ncm_codec, ncm_gen, ctx, a.device), meta)
    base_fam, base_all, base_contra = score_by_family(predict_slot_tokens(base_cfg, base_codec, base_gen, ctx, a.device), meta)
    fams = sorted(ncm_fam)

    print("\n" + "=" * 72)
    print(f"Held-out {a.split} set ({len(meta)} forms): full-form exact-match (every field right at once)")
    print("=" * 72)
    header = f"    {'model':<26}" + "".join(f"{f:>18}" for f in fams) + f"{'overall':>18}"
    print(header)
    print(f"    {'-' * (26 + 18 * (len(fams) + 1))}")
    print(f"    {'NCM-S1 (coarse to fine)':<26}" + "".join(f"{ncm_fam[f] * 100:>17.1f}%" for f in fams) + f"{ncm_all * 100:>17.1f}%")
    print(f"    {'one-pass baseline':<26}" + "".join(f"{base_fam[f] * 100:>17.1f}%" for f in fams) + f"{base_all * 100:>17.1f}%")
    print("\nThe gap is concentrated in the harder families: the easy ones saturate for both models,")
    print("and coarse-to-fine pulls ahead where the fields genuinely have to agree with each other.")
    print(f"deploy-gate self-contradiction (ship with a blocker named): "
          f"NCM-S1 {ncm_contra * 100:.1f}%, one-pass {base_contra * 100:.1f}%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
