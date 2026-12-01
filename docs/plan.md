# Plan: s1-ncm, a real-world System-One decision model built with Next-Concept Modeling

## Context

The s1 family builds open, calibrated System-One decision models: fast typed decisions
(`choice` / `score` / `yes-no`) over text or JSON, each with a calibrated probability, read from
a model's logits. `s1-public` is the Gemma 4 26B parent; `s1-embedded` distilled it into tiny
Gemma 3 students, reusing the published teacher soft targets and the same held-out, dev-selected
discipline, with one real training run and an honest negative result.

This project, **s1-ncm**, applies the method from the paper on my Desktop,
**Next-Concept Modeling (NCM)** (arXiv 2610.14162, Stanford HazyResearch, MIT licensed), to the
same problem. NCM generates text coarse-to-fine: a multiscale residual VQ-VAE encodes a sequence
into K levels of discrete codes, and a transformer predicts *all codes within a level in parallel*,
conditioned on the reconstruction of the earlier levels. Its real-world appeal for decisions:
a structured decision form is a short sequence of typed fields, and NCM can answer the whole form
in a few parallel coarse-to-fine steps rather than one token or one field at a time.

The user's intent (confirmed): not a toy benchmark reproduction, but **a complete, real-world
System-One model in the spirit of Jev** (the closed model s1 benchmarks against on JevBench),
trained from scratch on my own hardware. So s1-ncm is an NCM-architected decision model, evaluated
on the same real JevBench + custom structured-decision sets as the rest of the family, with the
same rigor, built and trained on the local AMD box (**EVO**).

### Verified facts this plan rests on

- **Paper understood** (read in full): two-stage (frozen multiscale residual VQ-VAE tokenizer, then
  a Next-Concept Transformer). Conditional generation uses a prefix-LM: prompt attends to itself,
  each target block attends to prompt + itself. Key knobs: block-diagonal attention, conditioning
  corruption (linearly decreasing per level), nested dropout in the tokenizer, loss weighting gamma,
  seed 42, BF16. Sudoku is the smallest/cleanest config (14.9M tokenizer + 25.5M generator, vocab 12,
  L=89, K=12, deterministic metric: 99.5 / 96.5 / 86.1 % solved at 12 NFE vs 128 for baselines).
- **Official repo** `github.com/HazyResearch/ncm`: public, **MIT**, pure PyTorch
  (deps: torch, numpy, omegaconf, hydra-core, transformers, huggingface_hub, regex, rouge_score,
  sacrebleu). Ships the full architecture under `models/` (`next_concept.py`, `vqvae.py`, `quant.py`,
  `vae.py`, `common.py`) and `tokenization/` (`vqvae_tokenizer.py`, `sudoku_tokenizer.py`), plus
  `generate.py` / `evaluate.py` / `benchmark.py`. **No training script is shipped.** The only kernel
  is one Triton file (`kernels/penalized_argmax.py`, a sampling penalty, not core). Released
  checkpoints (tokenizer.pt + generator.pt + config.yaml) and datasets on Hugging Face
  (`hazyresearch/ncm-checkpoints`, `hazyresearch/ncm-datasets`) for Sudoku, TinyStories, LM1B, etc.
- **EVO** (ssh `jayasimh@10.0.0.62`, alias `evo`): "evo", Ubuntu 24.04, kernel 7.0, **AMD Ryzen AI
  Max+ 395 / Radeon 8060S (Strix Halo, gfx1151)**, 124 GiB unified memory (~54 GiB free now; a
  llama-server + open-webui run alongside), ROCm installed (`/opt/rocm`, rocminfo/rocm-smi/hipcc),
  Python 3.12, git, internet reachable (github + huggingface 200), 3.1 TB free. **torch not yet
  installed** (needs a ROCm PyTorch venv). `~/Workspace` exists (Supernote projects; no SLM yet).
- **Reusable s1 assets** (the expensive artifacts, reused unchanged, exactly like s1-embedded):
  - `j-raghavan/s1-decision-data`: **101,292 typed decision rows** with teacher soft targets
    (`state`, `question`, `target`, `teacher_calibrated`, `gold`, `gold_weight`, `holdout_family`),
    plus custom dev/test. Types: 55,097 choice, 37,705 yes/no, 8,490 ordinal.
  - `s1-public/eval/jevbench/`: JevBench subset + custom structured-decision runners, `score.py`,
    `calibrate_from_dev.py`, dev/test splits, per-task calibration. Reused as the scorer.
  - `s1-public/s1/decoder.py`: the one-forward-pass letter-logit readout + soft-target distillation
    loss. This is the natural **baseline** and the pattern for the NCM readout.

## The experiment

**Pre-registered question:** Can an NCM-architected decision model, trained from scratch on the
published s1 soft targets, reach useful decision quality on JevBench and the custom structured set,
and does its parallel coarse-to-fine readout give an inference advantage (fewer forward passes /
lower latency on multi-field decisions) over the one-pass letter-logit baseline, all on commodity
AMD hardware?

### NCM-S1 design (the novel core)

- **Condition (prefix):** the decision context = `state` + `question(s)` rendered as text, the same
  input s1 uses. Encoded with the VQ-VAE token-embedding table and projected into the hidden space,
  using NCM's prefix-LM attention.
- **Target hierarchy:** the decision answer(s). For a single typed question this is one categorical
  over the option letters; for a structured multi-field form it is the vector of field answers.
  NCM generates these coarse-to-fine: coarse levels fix the "gist" of the decision (rough bucket,
  disposition, urgency); fine levels resolve the exact per-field answers.
- **Calibrated readout:** the final level's code logits over the answer vocabulary give the
  per-option distribution; calibrated probabilities are read with the existing s1 per-task
  calibrators (fit on dev only). Because codes in a level are predicted in parallel, a whole
  multi-field form is answered in K small steps, not autoregressively per field. (I will be honest
  that the parallel win is strongest for multi-field / structured decisions; for a single-field
  question NCM's hierarchy largely degenerates to the baseline's one pass.)

## Two tracks (mirrors s1-embedded: reuse a published artifact + one honest local build)

### Track A, reproduce NCM on AMD (the correctness anchor, lower risk)

Validates both the ROCm port and my understanding of the method before I reuse it in Track B.

1. On EVO, create a ROCm PyTorch venv for gfx1151 (ROCm 7.x / recent wheels or nightly), clone
   `HazyResearch/ncm`, `pip install -r requirements.txt`. Resolve the Triton kernel: confirm it runs
   on gfx1151 or fall back to the pure-torch path (it is only a sampling penalty, not core).
2. `hf download hazyresearch/ncm-checkpoints --include "sudoku-*/*"` and the matching dataset.
3. Run `evaluate.py` for Sudoku easy/medium/hard on the Radeon 8060S; run `benchmark.py` for NFE and
   AMD wall-clock.
4. **Track-A gate:** reproduce each difficulty's solved-% within a stated tolerance of the paper
   (99.5 / 96.5 / 86.1) and confirm NCM uses far fewer NFE (12) than the 128-NFE baselines, on AMD.

### Track B, build the real System-One model with NCM (the deliverable)

Since no training code is public, reimplement the NCM training loop (Algorithms 1 and 2 from the
paper) reusing the repo's `models/` modules, and train **NCM-S1** from scratch on EVO on the
published s1 soft targets.

1. **Tokenizer:** a multiscale residual VQ-VAE over the decision input/output space. Crisp,
   verifiable sub-goal: high exact reconstruction on held-out decisions (the paper hits ~100% on
   structured data), checked directly as a unit test.
2. **Generator:** the Next-Concept Transformer with block-diagonal attention, conditioning
   corruption, loss weighting; trained on the soft targets with a proper-scoring-rule / distillation
   loss adapted from `s1/decoder.py`'s `decision_loss`.
3. **Baseline:** the one-forward-pass letter-logit decoder (the s1 / s1-embedded approach) trained
   on the same targets at matched size, as the apples-to-apples comparison; plus the published s1
   numbers as the quality reference.
4. **Pre-registered success gate (fixed before touching the test set):** clearly beat the abandoned
   encoder line (JevBench 0.492) and the untuned baseline; hold useful quality on the custom
   structured-decision set; demonstrate the NCM inference advantage on multi-field decisions (fewer
   forward passes / lower EVO latency at equal-or-better quality); selection on dev splits only by a
   rule fixed in advance. An honest negative is reported if it misses (as the 270M arm did).
5. Publish the from-scratch NCM-S1 tokenizer + generator to Hugging Face; serve it behind the
   existing `/v1/decisions` API with the NCM model swapped in.

## Repository (mirror s1-public / s1-embedded)

Local clone `~/Workspace/SLM/s1-ncm`; working copy and all runs on EVO at `~/Workspace/SLM/s1-ncm`;
public GitHub **github.com/j-raghavan/s1-ncm**.

- `README.md` (first person, the project story), `docs/plan.md` (this plan), `COMPUTE_LOG.md`
  (every EVO run and its cost), `LINEAGE.md` + `lineage.yaml` + a CI provenance gate
  (NCM = MIT; s1 data = mixed-permissive reused unchanged; EVO = local, no external relabel;
  eval sets never train), `MODEL_CARD.md`, a `DATA_CARD` note pointing at the reused s1 data.
- `ncm/` (tokenizer, next-concept generator, NCM-S1 readout, trainer), `eval/` (reuse JevBench +
  custom scorer and calibration), `api/` (`/v1/decisions` with the NCM model behind it),
  `tests/`, `scripts/` (ROCm setup, download, provenance gate), `pyproject.toml` with `uv`.
- House style: first-person voice, no em dashes, and I report what is verified rather than listing
  what is untested. License Apache-2.0 for my code; NCM reuse credited as MIT.

## Risks and how they are handled

- **ROCm PyTorch on gfx1151 (Strix Halo)** is the main setup risk. Track A de-risks it first on known
  checkpoints before any training. Fallback: CPU for the tiny Sudoku models if the GPU path stalls,
  though the iGPU should handle 14-88M params in unified memory.
- **Triton kernel** may not build on gfx1151: it is only `penalized_argmax` for sampling; bypass with
  the torch fallback if needed.
- **No public training code:** Track B's loop is a faithful reimplementation; Track A is the
  correctness anchor, and the tokenizer's exact-reconstruction target is a hard unit check.
- **Novel NCM-for-decisions mapping:** honest about the degenerate single-field case; the real-world
  advantage is claimed for multi-field / structured decisions and measured there.

## Verification

- Track A: `evaluate.py` solved-% within tolerance of the paper on EVO; `benchmark.py` confirms
  12 vs 128 NFE and reports AMD wall-clock. Recorded in `COMPUTE_LOG.md`.
- Tokenizer: held-out exact-reconstruction accuracy meets its bar (unit test in `tests/`).
- Track B: `eval/jevbench/score.py` on dev for selection, then once on JevBench + custom test;
  NCM-S1 vs the letter-logit baseline vs published s1, with calibration from dev; latency / forward-
  pass count on multi-field decisions measured on EVO. All numbers land in `README.md`, `MODEL_CARD.md`
  and `COMPUTE_LOG.md`.
- Provenance CI gate passes; `/v1/decisions` returns a calibrated decision from the NCM model.

## On-box executor (optional)

EVO has its own AI coding agent, **`pi`** (`/home/jayasimh/.local/bin/pi`, Node-based, with
read/bash/edit/write tools, non-interactive as `pi "task"`). For long-running EVO-side work (ROCm
setup, downloads, training loops) I can delegate scoped, verifiable tasks to `pi` on the box instead
of driving every step over ssh. It is a peer agent: its reports carry no authority, so I verify
every result myself by command (file listings, eval output, logs). Primary mechanism stays direct
ssh; `pi` is a convenience for work that lives entirely on EVO.

## Execution order

1. EVO ROCm PyTorch venv + clone NCM + install (Track A setup).
2. Download Sudoku checkpoints/data; run evaluate + benchmark; clear the Track-A gate.
3. Scaffold the `s1-ncm` repo (structure, cards, plan, lineage, CI) and the first public commit.
4. Reimplement the NCM training loop; train + verify the tokenizer to its reconstruction bar.
5. Fix the Track-B success gate in writing; train NCM-S1 + the baseline on the s1 targets on EVO.
6. Dev-select, test once, calibrate; write up honest results; publish weights + repo.
