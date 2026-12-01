"""Build NCM-S1 training data: tokenised (context, answer) pairs from multi-field decision forms.

Each form becomes a context prefix (GPT-2 ids, length prefix_len) and an answer of one option-letter token
per field, padded to L slots. I cache the tensors plus the per-example field metadata (option letters and
gold letter per field) so evaluation can run the calibrated letter readout and full-form exact-match.

The forms are the joint-consistency showcase: their fields are interdependent (all derived from one state),
so a self-consistent answer requires them to agree. Train, dev and test use disjoint seeds.

    python -m ncm.s1_data --per-family 4000 --out outputs/s1-data
"""

from __future__ import annotations

import argparse
import json
import os

import torch

import ncm.decisions as D
import ncm.forms as F
from ncm.s1_tokenize import PAD_ID, encode_answer, encode_context


def build_split(per_family: int, seed: int, prefix_len: int, max_fields: int):
    forms = F.generate(per_family, seed=seed)
    ctx, ans, meta = [], [], []
    for form in forms:
        ex = D.render_form(form)
        ctx.append(encode_context(ex.context, prefix_len))
        ans.append(encode_answer([f.gold_letter for f in ex.fields], max_fields))
        meta.append({"family": form["family"], "n_fields": len(ex.fields),
                     "fields": [{"name": f.name, "letters": f.labels, "gold": f.gold_letter}
                                for f in ex.fields]})
    return (torch.tensor(ctx, dtype=torch.long),
            torch.tensor(ans, dtype=torch.long), meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=4000)
    ap.add_argument("--dev-per-family", type=int, default=400)
    ap.add_argument("--test-per-family", type=int, default=400)
    ap.add_argument("--prefix-len", type=int, default=512)
    ap.add_argument("--max-fields", type=int, default=8)
    ap.add_argument("--out", default="outputs/s1-data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for name, per, seed in (("train", a.per_family, 42),
                            ("dev", a.dev_per_family, 10_042),
                            ("test", a.test_per_family, 20_042)):
        ctx, ans, meta = build_split(per, seed, a.prefix_len, a.max_fields)
        torch.save({"context": ctx, "answer": ans}, os.path.join(a.out, f"{name}.pt"))
        with open(os.path.join(a.out, f"{name}.meta.json"), "w") as fh:
            json.dump(meta, fh)
        real = (ans != PAD_ID).sum(dim=1)
        print(f"[s1_data] {name}: context={tuple(ctx.shape)} answer={tuple(ans.shape)} "
              f"forms={len(meta)} fields/form={sorted(set(real.tolist()))}", flush=True)
    print(f"[s1_data] wrote splits to {a.out}", flush=True)


if __name__ == "__main__":
    main()
