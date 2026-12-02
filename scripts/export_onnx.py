"""Export the NCM-S1 inference path to ONNX, then verify the exported graph reproduces the model.

The browser demo runs the real trained model, so the whole decision path has to live in one ONNX graph:
context GPT-2 ids -> coarse-to-fine generate -> codec.decoder -> per-slot logits over the GPT-2 vocab.
The generate loop is export-friendly only on a specific path, so the wrapper pins it there:

  - use_kv_cache=False     the KV cache stashes state on modules; the no-cache path is pure functional
  - temperature=0          _sample_level_raw returns a plain argmax, no multinomial (same pick as top_k=1)
  - cfg_scale=0            no classifier-free-guidance branch
  - block_mask=None        attention is scaled_dot_product_attention with an explicit mask, not flex

The level ladder is fixed ([1,2,4,8] for NCM-S1), so the Python loops unroll during tracing into a
static graph. After export the script runs the ONNX graph and the fp32 CPU model over the held-out
test contexts and checks they agree, and that the ONNX graph reproduces the model's full-form
exact-match. If they do not agree the export is not faithful and the demo must not use it.

    python scripts/export_onnx.py --config ncm/configs/decisions.yaml --ckpt-dir outputs/s1-ncm-long \
        --out outputs/onnx/ncm-s1.onnx --data outputs/s1-data --split test --n 300
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from omegaconf import OmegaConf

import ncm.ncm_build as ncm_build
from ncm.s1_tokenize import letter_ids


class NCMInfer(torch.nn.Module):
    """context prefix ids [B, prefix_len] -> final-level logits [B, L, vocab], the exact decision readout."""

    def __init__(self, codec, gen):
        super().__init__()
        self.codec = codec
        self.gen = gen

    def forward(self, prefix_ids: torch.Tensor) -> torch.Tensor:
        _, z_hat = self.gen.generate(None, prefix_ids, temperature=0.0, top_k=1, top_p=1.0,
                                     use_kv_cache=False, cfg_scale=0.0, return_latent=True)
        return self.codec.decoder(z_hat)


def load_cpu_fp32(config_path: str, ckpt_dir: str):
    cfg = OmegaConf.load(config_path)
    codec = ncm_build.build_vqvae(cfg)
    codec.load_state_dict(torch.load(f"{ckpt_dir}/tokenizer.pt", map_location="cpu")["model"], strict=True)
    gen = ncm_build.build_generator(cfg, codec)
    gen.load_state_dict(torch.load(f"{ckpt_dir}/generator.pt", map_location="cpu")["model"], strict=True)
    return cfg, codec.float().eval(), gen.float().eval()


def letters_from_logits(logits, meta_fields, lid):
    """Pick each field's option letter from the slot logits (argmax over the field's option-letter ids)."""
    out = []
    for j, f in enumerate(meta_fields):
        opt_ids = [lid[L] for L in f["letters"]]
        slot = logits[j]
        best = max(range(len(opt_ids)), key=lambda k: float(slot[opt_ids[k]]))
        out.append(f["letters"][best])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="outputs/s1-data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=300, help="how many held-out contexts to check parity on")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--skip-export", action="store_true", help="reuse an existing ONNX file and only run parity")
    args = ap.parse_args()

    cfg, codec, gen = load_cpu_fp32(args.config, args.ckpt_dir)
    model = NCMInfer(codec, gen).eval()
    prefix_len = int(cfg.model.prefix_len)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.skip_export and os.path.exists(args.out):
        print(f"[export] reusing existing {args.out}")
    else:
        dummy = torch.zeros(1, prefix_len, dtype=torch.long)
        with torch.no_grad():
            ref = model(dummy)
        print(f"[export] traced forward ok, output shape {tuple(ref.shape)}")
        with torch.no_grad():
            torch.onnx.export(
                model, (dummy,), args.out, opset_version=args.opset,
                input_names=["prefix_ids"], output_names=["logits"],
                dynamic_axes={"prefix_ids": {0: "batch"}, "logits": {0: "batch"}},
                dynamo=True,
            )
        size_mb = os.path.getsize(args.out) / 1e6
        print(f"[export] wrote {args.out} ({size_mb:.1f} MB)")

    # Parity: ONNX vs the fp32 CPU model, and the ONNX graph's own full-form exact-match, on held data.
    import onnxruntime as ort

    ctx = torch.load(f"{args.data}/{args.split}.pt")["context"][: args.n]
    meta = json.load(open(f"{args.data}/{args.split}.meta.json"))[: args.n]
    lid = letter_ids()
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])

    agree = onnx_exact = torch_exact = 0
    for i in range(ctx.size(0)):
        row = ctx[i: i + 1]
        onnx_logits = sess.run(["logits"], {"prefix_ids": row.numpy()})[0][0]
        with torch.no_grad():
            torch_logits = model(row)[0]
        fields = meta[i]["fields"]
        onnx_letters = letters_from_logits(onnx_logits, fields, lid)
        torch_letters = letters_from_logits(torch_logits, fields, lid)
        gold = [f["gold"] for f in fields]
        agree += int(onnx_letters == torch_letters)
        onnx_exact += int(onnx_letters == gold)
        torch_exact += int(torch_letters == gold)

    n = ctx.size(0)
    print(f"[parity] n={n}")
    print(f"[parity] ONNX vs torch-fp32 full-form agreement: {agree / n:.4f}")
    print(f"[parity] ONNX full-form exact-match vs gold:      {onnx_exact / n:.4f}")
    print(f"[parity] torch full-form exact-match vs gold:     {torch_exact / n:.4f}")
    if agree / n < 0.99:
        print("[parity] WARNING: ONNX and torch disagree; the export is not faithful, do not ship it.")
        return 1
    print("[parity] ok: the ONNX graph reproduces the model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
