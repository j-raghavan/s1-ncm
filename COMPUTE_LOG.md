# Compute log

Every run that produced a number in this repo, on the machine I call **EVO**: an AMD Ryzen AI Max+ 395
with a Radeon 8060S (Strix Halo, gfx1151), 124 GiB unified memory, Ubuntu 24.04, ROCm 7. All compute is
local, so the cost here is wall-clock and electricity, not cloud credits. PyTorch is
`torch 2.10.0+rocm7.13` from AMD's gfx1151 wheel index; BF16 throughout.

## Track A, reproducing the released NCM Sudoku checkpoints on AMD (2026-11-30)

I ran the authors' released checkpoints (`hazyresearch/ncm-checkpoints`) through the official
`evaluate.py` and `benchmark.py` on the Radeon 8060S, to confirm NCM runs on commodity AMD hardware
and that my reading of the architecture is right before I reuse it.

| Run | Command | Result | Wall-clock |
| --- | --- | --- | --- |
| Sudoku easy, eval | `evaluate.py --config config/eval/sudoku-easy.yaml` | 99.60% solved (1992/2000), 99.97% cells | a few minutes |
| Sudoku medium, eval | `evaluate.py --config config/eval/sudoku-medium.yaml` | 97.70% solved (1954/2000), 99.83% cells | a few minutes |
| Sudoku hard, eval | `evaluate.py --config config/eval/sudoku-hard.yaml` | 89.70% solved (1794/2000), 98.67% cells | a few minutes |
| Sudoku hard, benchmark | `benchmark.py ... --batch-size 16 --samples 256 --repeats 3` | 309 samples/s, 51.7 ms/batch, 12 levels (12 NFE) | under a minute after warmup |

Parameter counts reported at load matched the paper exactly: VQ-VAE 14.90M, Next-Concept Transformer
25.46M. The hierarchy is 12 levels, so generation is 12 function evaluations, against the 128 the
diffusion baselines use in the paper.

The solved percentages land at or above the paper's Table 3 (99.5 / 96.5 / 86.1) and match the
slightly stronger released checkpoints (the repo README reports 90.05 on hard). The small spread from
the README is within seed and numerics variance, and this is ROCm rather than the paper's CUDA.

### Environment setup (one time)

- `torch` installed from `https://rocm.nightlies.amd.com/v2/gfx1151/` (torch 2.10.0+rocm7.13, triton
  3.6.0+rocm, the gfx1151 ROCm runtime). A BF16 matmul on the GPU verified before anything else.
- Remaining deps (numpy, omegaconf, hydra-core, transformers, huggingface_hub, rouge_score, sacrebleu)
  from PyPI, leaving the ROCm torch untouched.

## Track B, training NCM-S1 from scratch

Pending. Every tokenizer, generator and baseline training run, with its settings and wall-clock, goes
here as it happens.
