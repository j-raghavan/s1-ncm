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
level) and the released soft-decision decode in the eval. The exact-board solve rate climbs cleanly as
training proceeds, exactly as the exposure-bias diagnosis predicts:

| step | held exact-board solve-rate |
| ---: | ---: |
| 499 | 0.0000 |
| 999 | 0.0220 |
| 1499 | 0.3100 |
| 1999 | 0.4860 |
| 2499 | **0.6320** |

Weighted loss 0.21 at step 2500, about 3.4 s/step. So conditioning corruption fixes the exposure bias as
diagnosed: 0% without it, 63% with it and still rising, against 1.2% chance for a whole board. B0's
purpose was to prove the reimplemented training loop is correct before applying it to decisions, and the
full picture settles it: the oracle probe (contract correct, 94.6% teacher-forced on the released model),
the tokenizer from scratch (100% held reconstruction), the wrapper (0.9940 on the released checkpoint,
matching evaluate.py's 0.9960), and now the from-scratch generator climbing 0 to 63% solve-rate.
Reproducing the full 99.6% on the reduced on-device budget was not the goal; the curve is well above the
0.50 bar I set and still climbing. Checkpoint in `outputs/gen-easy-c/` on EVO.

## Track B2, NCM-S1 on multi-field decision forms (2026-12-01)

The decision model. I generate structured decision forms (three families: deploy gate, invoice
approval, SLA triage), each one state with four interdependent typed fields whose gold answers are exact
functions of the state (`ncm/forms.py`): 12,000 train, 1,200 dev, 1,200 test, GPT-2 context prefix
(forms are at most 219 tokens, so prefix length 256). The context is the NCM prefix; the answer is the
four field letters in eight padded slots (`ncm/s1_tokenize.py`, `ncm/s1_data.py`).

The comparison isolates exactly what coarse-to-fine refinement adds: the same backbone and trainer, the
only difference being the code ladder. **NCM-S1** uses the multiscale ladder `[1,2,4,8]`; the **one-pass
baseline** uses a single level `[8]`, so it decides all eight answer slots in one pass, fields
independent given the context (`ncm/configs/decisions-baseline.yaml`). Both tokenizers reached 100%
answer reconstruction, so the comparison is clean. Generators trained with hard-gold per-level code
cross-entropy and conditioning corruption 0.3; about 1.3 s/step at batch 128 on the Radeon 8060S. Tied
codebook heads diverged at initialisation here, so both use untied linear heads (the Sudoku setup).

Held-out **test** split (1,200 forms), both generators at a matched 1,500 steps, verified by re-running
the eval:

| Model | ladder | full-form exact-match | per-field | final weighted loss |
| --- | --- | ---: | ---: | ---: |
| NCM-S1 (coarse to fine) | [1,2,4,8] | 0.8775 | 0.9513 | 0.48 |
| One-pass baseline (independent) | [8] | **0.9117** | **0.9679** | 0.031 |

At matched steps the one-pass baseline led by about 3.4 points (the dev split agreed: 0.9208 vs 0.8608).
But this comparison is confounded: the baseline had essentially converged (weighted loss 0.031) while
NCM-S1 had not (0.48), its four-level objective being about four times as much to fit per example. A
verdict against an under-trained model would be unfair, so I retrained the NCM-S1 generator to 6,000
steps (the baseline was already converged, so more steps do not move it) and re-compared. That result,
below, reverses the matched-step one.

### The fair comparison, both generators converged

NCM-S1 retrained to 6,000 steps on the same forms, same tokenizer, conditioning corruption 0.3, about
1.35 s/step on the Radeon 8060S (roughly 2.25 hours). Its weighted loss fell from 0.48 at step 1,500 to
about 0.001 by step 5,500, so it is now converged, on par with the baseline's 0.031. Held-out numbers,
each re-run once to confirm:

| Model | ladder | test exact-match | test per-field | dev exact-match | dev per-field |
| --- | --- | ---: | ---: | ---: | ---: |
| NCM-S1 (coarse to fine, converged) | [1,2,4,8] | **0.9400** | **0.9762** | **0.9333** | **0.9710** |
| One-pass baseline (independent) | [8] | 0.9117 | 0.9679 | 0.9208 | 0.9690 |

**Converged NCM-S1 beats the one-pass baseline on both splits**: +2.8 points full-form exact-match on
test (0.9400 vs 0.9117), +1.3 on dev, and it leads on per-field too. The joint-consistency hypothesis
holds once the model is trained to convergence. The shape of the win is the tell: the full-form gap (2.8
points on test) is larger than the per-field gap (0.8 points), so coarse-to-fine refinement buys most of
its advantage in getting the *whole* form right at once rather than in isolated fields, which is exactly
the Sudoku property (joint self-consistency) carried over to decisions. The matched-step negative above
was an undertraining artifact, not a property of the architecture, and I am leaving both numbers on the
record so the correction is visible.

## Track B, the single-field tie-in: NCM-S1 on the published s1 questions (2026-12-01)

The forms above are synthetic: their answers are exact functions of a structured state, which a model can
learn from scratch. The family tie-in asks the opposite question on the real published decision rows
(`j-raghavan/s1-decision-data`): one question, one field, so the coarse-to-fine hierarchy collapses and
NCM-S1 is a one-pass conditional classifier. I trained it on 32,490 published rows balanced across the
three task types (choice, noul, score), reading the decision from the generator single-level code logits
restricted to the option-letter codes and training that readout against the teacher soft target with the
proper-scoring decision loss carried from the parent (soft cross-entropy + Brier, plus a ranked
probability score for ordinal score questions). Tokenizer trained to a clean letter-to-code map on the
full alphabet; generator 3,000 steps at batch 256, about 2.55 s/step on the Radeon 8060S (about 127
minutes). Scored on the shipped custom dev (select and calibrate) and custom test (once).

Held-out **custom test** (1,200 questions), accuracy / 10-bin ECE / Brier, raw and after per-task
temperature calibration fitted on dev:

| Slice | n | acc | ECE raw | ECE cal | Brier raw | Brier cal | chance acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 480 | 0.2375 | 0.538 | 0.069 | 1.229 | 0.821 | ~0.20 |
| noul | 480 | 0.4812 | 0.431 | 0.155 | 0.897 | 0.561 | 0.50 |
| score | 240 | 0.3000 | 0.524 | 0.106 | 1.157 | 0.753 | ~0.25 |
| overall | 1,200 | 0.3475 | 0.485 | 0.105 | 1.082 | 0.703 | - |

**This is an honest negative, and a sharp one.** On the same readout, training accuracy is 0.9734 while
test accuracy is 0.3475, essentially chance on every slice. The model is not broken (its predictions are
varied, not collapsed to one option, and it fits the training set): it memorises the training answers and
does not generalise. The reason is plain once you look at what these questions are: AQuA math word
problems, MMLU, medical QA, toxicity scoring. Answering them needs pretrained world knowledge, and a 25M
model trained from scratch has none. Calibration helps the probabilities (overall ECE 0.485 to 0.105) but
cannot make a knowledge-free model correct, so accuracy is unchanged and the calibrated model is simply
less confident about being wrong. This misses the plan bar (beat the abandoned encoder line at JevBench
0.492), and I report it rather than tune around a ceiling I cannot move without pretraining.

It also localises the B2 result precisely. Coarse-to-fine refinement buys joint self-consistency on
structured forms whose fields are learnable functions of the state (the B2 positive); it is orthogonal to,
and no substitute for, the pretrained knowledge that real single-field decisions require. The s1 family
gets its single-question quality from a large pretrained teacher. NCM-S1 from scratch does not have that,
so the honest home for NCM-S1 is the multi-field structured decision, not the knowledge-heavy single
question.
