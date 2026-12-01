"""Build single-field NCM-S1 data from the published s1 decision rows (j-raghavan/s1-decision-data).

Each published row is one question: a context prefix (GPT-2 ids) plus a one-letter answer slot (L=1), and
I carry the teacher soft target per row so the generator can be trained with the proper-scoring decision
loss. The three published shapes are normalised to a common option form first: choice is already a
key->description map; noul is a yes/no pair with a boolean gold; score is an ordered list of levels with
an integer gold (its order is preserved so the ranked probability score sees the right ordinal order).
Train is subsampled to a budget balanced across task types; dev and test are the shipped custom splits,
used whole (dev to select and calibrate, test once).

    python -m ncm.s1_single_data --data-dir data/s1-decision-data/data --out outputs/s1-single
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

import torch

import ncm.decisions as D
from ncm.s1_tokenize import encode_answer, encode_context


def _as_obj(v):
    return json.loads(v) if isinstance(v, str) else v


def _normalize(row):
    """Return a row render_single accepts: criteria a key->text dict, gold one of its keys, target a dict
    over those keys. Handles choice / noul / score. Raises on anything malformed (caller skips it)."""
    q = _as_obj(row["question"])
    typ = q.get("type")
    crit = q.get("criteria")
    gold = row["gold"]
    target = _as_obj(row.get("target"))
    if typ == "score":
        if not isinstance(crit, list):
            raise ValueError("score criteria is not a list")
        criteria = {str(i): str(text) for i, text in enumerate(crit)}   # ordinal order preserved
        gold_key = str(int(gold))
    elif typ == "noul":
        if isinstance(crit, dict):
            criteria = {str(k): str(v) for k, v in crit.items()}
        else:
            criteria = {"true": "Yes.", "false": "No."}
        gold_key = ("true" if gold else "false") if isinstance(gold, bool) else str(gold)
    else:  # choice
        if not isinstance(crit, dict):
            raise ValueError("choice criteria is not a dict")
        criteria = {str(k): str(v) for k, v in crit.items()}
        gold_key = str(gold)
    if gold_key not in criteria:
        raise KeyError(f"gold {gold_key!r} not in criteria {list(criteria)}")
    tgt = {str(k): float(v) for k, v in target.items()} if isinstance(target, dict) else None
    return {"state": row["state"],
            "question": {"type": typ, "instructions": q.get("instructions", "decision"), "criteria": criteria},
            "gold": gold_key, "target": tgt, "row_id": row.get("row_id"),
            "family": row.get("family"), "task_type": typ}


def _rows(path):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _subsample(rows, caps, seed):
    by_type = collections.defaultdict(list)
    for r in rows:
        by_type[r.get("task_type")].append(r)
    rng = random.Random(seed)
    out = []
    for typ, rs in by_type.items():
        cap = caps.get(typ, len(rs))
        if cap < len(rs):
            rs = rng.sample(rs, cap)
        out.extend(rs)
    rng.shuffle(out)
    return out


def build_split(rows, prefix_len):
    ctx, ans, meta = [], [], []
    skipped = 0
    for r in rows:
        try:
            ex = D.render_single(_normalize(r))
            f = ex.fields[0]
            c = encode_context(ex.context, prefix_len)
            a = encode_answer([f.gold_letter], max_fields=1)
        except Exception:
            skipped += 1
            continue
        ctx.append(c)
        ans.append(a)
        meta.append({"letters": f.labels, "gold": f.gold_letter, "task_type": r.get("task_type"),
                     "target": [float(x) for x in f.target], "option_keys": f.option_keys,
                     "family": r.get("family"), "row_id": r.get("row_id")})
    return (torch.tensor(ctx, dtype=torch.long), torch.tensor(ans, dtype=torch.long), meta, skipped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/s1-decision-data/data")
    ap.add_argument("--out", default="outputs/s1-single")
    ap.add_argument("--prefix-len", type=int, default=256)
    ap.add_argument("--cap-choice", type=int, default=12000)
    ap.add_argument("--cap-noul", type=int, default=12000)
    ap.add_argument("--cap-score", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    caps = {"choice": a.cap_choice, "noul": a.cap_noul, "score": a.cap_score}

    train_rows = _subsample(list(_rows(os.path.join(a.data_dir, "train.jsonl"))), caps, a.seed)
    splits = {"train": train_rows,
              "dev": list(_rows(os.path.join(a.data_dir, "custom_dev.jsonl"))),
              "test": list(_rows(os.path.join(a.data_dir, "custom_test.jsonl")))}
    for name, rows in splits.items():
        ctx, ans, meta, skipped = build_split(rows, a.prefix_len)
        torch.save({"context": ctx, "answer": ans}, os.path.join(a.out, f"{name}.pt"))
        with open(os.path.join(a.out, f"{name}.meta.json"), "w") as fh:
            json.dump(meta, fh)
        tt = collections.Counter(m["task_type"] for m in meta)
        nopt = sorted({len(m["letters"]) for m in meta})
        print(f"[single] {name}: context={tuple(ctx.shape)} answer={tuple(ans.shape)} rows={len(meta)} "
              f"skipped={skipped} task_type={dict(tt)} n_options={nopt}", flush=True)
    print(f"[single] wrote splits to {a.out}", flush=True)


if __name__ == "__main__":
    main()
