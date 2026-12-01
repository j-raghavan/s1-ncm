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

## Track B0, validating the reimplemented training loop on Sudoku (2026-11-30)

The official repo ships no training code, so before trusting my loop on decisions I reimplemented it and
checked it against the released Sudoku checkpoints.

**Oracle probe (training contract).** Loading the released hard tokenizer and generator and feeding them
the exact teacher-forcing layout my trainer uses, the frozen generator predicts its own codes at **94.6%
top-1 (cross-entropy 0.136 against a random 2.773)**, and the tokenizer round-trips held-out boards at
**100%** exact token accuracy. This confirms the input/target layout (full-idx target; input of
`[l0 queries; idx_to_ncm_input(idx)]`; prefix from `encoder.wte(puzzle)`) is correct.

**Tokenizer from scratch (easy).** `train_tokenizer.py`, batch 512, LR 5e-4 cosine to 5e-5, warmup 500,
AdamW(0.9, 0.99), weight decay 0.01, grad clip 1.0, codebook EMA 0.99, nested dropout 0.5, seed 42, BF16,
on 100k generated boards with a 2,000-board held-out split. Held-out reconstruction reached **100% token
and 100% board accuracy by step 500** and held there (matching the paper's Table 1 Sudoku 100%). I stopped
the run at that point rather than spend the full budget. About 0.5 s/step on the Radeon 8060S.

**Generator from scratch (easy).** `train_generator.py` on the frozen tokenizer, LR 3e-4 cosine to 3e-5,
warmup 1000, equal-per-code weighting (gamma 0). I first profiled the per-step cost: the generator forward
and backward dominate (about 5.9 s at batch 512, 2.9 s at batch 256 on the Radeon 8060S), while the frozen
tokenizer codes are cheap (encode 540 ms, idx_to_ncm_input 446 ms per batch of 512). So I precompute the
tokenizer codes once for the fixed board set rather than re-encoding every step, which leaves the per-step
work as just the generator forward and backward: about 2.9 s per step at batch 256.

With no conditioning corruption the training loss fell fast (weighted loss 2.86 to 0.25 by step 1200) but
the held exact-board solve rate stayed at 0 at steps 500 and 1000. Two diagnostics settled why:

- `diag_gen.py` on the step-1000 checkpoint: teacher-forced code accuracy 90%, but free-running generation
  reaches 77% per-cell (75% on digit cells), far above the 11% chance. Generation works; the gap from
  teacher forcing is error accumulation across the autoregressive levels, so a board almost never comes out
  exactly right (0.75^81 is effectively zero). This is the exposure bias that conditioning corruption exists
  to fix.
- Wrapper check: running my own `solve_rate()` on the released easy checkpoint returns 0.9940, matching
  Track A's evaluate.py (0.9960) within 0.2%. So the solve-rate wrapper drives generation the same way the
  released evaluator does; the 0 was a recipe issue, not a wrapper bug.

I then retrained easy with the paper's conditioning corruption (mean rate 0.5, linearly decreasing per
level) and the released soft-decision decode in the eval. The solve-rate curve from that run is recorded
below as its evals land.
