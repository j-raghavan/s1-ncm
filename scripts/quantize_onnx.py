"""Dynamic int8 quantization of the exported NCM-S1 ONNX graph, to shrink the browser download.

Dynamic quantization stores the matmul weights as int8 and dequantizes at run time, roughly a 4x size cut
(about 220 MB fp32 to about 55 MB) with no calibration data needed. Whether it changes any decision is an
empirical question, so the shipped artifact is always re-checked with scripts/export_onnx.py --skip-export.

    python scripts/quantize_onnx.py --inp outputs/onnx/ncm-s1.onnx --out outputs/onnx/ncm-s1-int8.onnx
"""
from __future__ import annotations

import argparse
import os


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from onnxruntime.quantization import QuantType, quantize_dynamic

    # MatMul only. Quantizing Conv emits ConvInteger, which ONNX Runtime Web's wasm backend does not
    # implement, so the browser would fail to run it; the Conv weights here are tiny, so leaving them in
    # float costs almost nothing in size and keeps the graph to ops the web runtime supports.
    quantize_dynamic(args.inp, args.out, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    print(f"[quantize] wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
