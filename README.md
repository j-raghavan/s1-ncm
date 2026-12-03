# s1-ncm: a System One decision model built with Next-Concept Modeling

[![CI](https://img.shields.io/github/actions/workflow/status/j-raghavan/s1-ncm/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/j-raghavan/s1-ncm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E)](https://huggingface.co/j-raghavan/s1-ncm)
[![HF downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fj-raghavan%2Fs1-ncm&query=%24.downloads&label=downloads&logo=huggingface&logoColor=white&color=FFD21E)](https://huggingface.co/j-raghavan/s1-ncm)
[![HF likes](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fj-raghavan%2Fs1-ncm&query=%24.likes&label=likes&logo=huggingface&logoColor=white&color=FFD21E)](https://huggingface.co/j-raghavan/s1-ncm)
[![Live demo](https://img.shields.io/badge/demo-run%20it%20live-brightgreen?logo=onnx&logoColor=white)](https://j-raghavan.github.io/s1-ncm/)

*Typed, calibrated decisions answered as a whole form at once, coarse to fine, trained from scratch on a single AMD iGPU.*

<p align="center">
  <a href="https://j-raghavan.github.io/s1-ncm/">
    <img src="docs/ncm-s1-demo.gif" alt="NCM-S1 filling a deploy-gate form and then an invoice-approval form live in the browser, coarse to fine" width="760">
  </a>
</p>

<p align="center">
  <a href="https://j-raghavan.github.io/s1-ncm/"><img src="https://img.shields.io/badge/%E2%96%B6%20Try%20the%20live%20demo-the%20real%20model%2C%20in%20your%20browser-FFD21E?style=for-the-badge&labelColor=0f1216" alt="Try the live demo: the real model, in your browser"></a>
</p>

**[Weights on Hugging Face](https://huggingface.co/j-raghavan/s1-ncm)** · **[NCM paper](https://arxiv.org/abs/2610.14162)** · **[decision data](https://huggingface.co/datasets/j-raghavan/s1-decision-data)**

I built [s1](https://github.com/j-raghavan/s1-decision-model) as a calibrated System One decision model:
fast typed decisions (`choice`, `score`, `yes/no`) over text or JSON, each with a calibrated
probability, read straight from a model's logits in one forward pass. Then in
[s1-embedded](https://github.com/j-raghavan/s1-embedded) I shrank it into a tiny on-device student,
keeping the teacher's targets and the same held-out, dev-selected discipline.

This repo asks a different question: what if the decision model were built the way the
[Next-Concept Modeling](https://arxiv.org/abs/2610.14162) paper (NCM, from Stanford HazyResearch)
builds a text generator? NCM encodes a sequence into a hierarchy of discrete codes, coarse to fine,
and generates it one level at a time, predicting every code in a level in parallel. A real-world
decision is rarely a single label: it is a form with several typed fields (which team, how urgent,
what sentiment, does this need escalation). NCM's shape fits that exactly. It generates the whole form
coarse to fine: the coarse levels fix the gist of the decision, the finer levels resolve each field
conditioned on that gist, and the last level's logits give the calibrated probabilities. The point is
not speed. A plain classifier answers a form in one pass but decides each field independently, so it can
contradict itself (gate: ship, yet blocker: security); generating coarse to fine lets later fields agree
with the committed ones, so the whole form comes out consistent. That is what I am building here, and I
am training it from scratch on my own AMD hardware.

## Try it yourself

I exported the trained model to ONNX and run it, unchanged, in the browser with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/): no server, nothing precomputed. The
weights download once (about 55 MB, then cached) and every decision is computed on your own device.
Pick one of the three decision families, set the state with the controls or type the JSON in directly,
and the model fills the whole form at once, coarse to fine, with a calibrated probability on each field
and a flag the moment it would contradict itself. A full form comes back in about a second on a laptop.

**[Open the live demo](https://j-raghavan.github.io/s1-ncm/)**, or read how it is wired together in
[LINEAGE.md](LINEAGE.md).

## Where this stands

Two tracks, the same way s1-embedded reused a published artifact and then made one honest local build.

- **Track A, reproduce NCM on AMD.** Done. The authors benchmarked on an NVIDIA H100; nobody in the
  paper ran it on AMD. I stood up a ROCm PyTorch build on a Radeon 8060S iGPU and ran their released
  Sudoku checkpoints through the official evaluator. It reproduces (table below). This is my anchor: it
  proves the architecture runs on commodity AMD hardware and that my reading of it, which Track B
  reuses, is correct.
- **Track B, build NCM-S1.** Done, and it clears the gate. The paper ships inference, evaluation and
  checkpoints but no training code, so I reimplemented the two-stage training loop (multiscale residual
  VQ-VAE, then the Next-Concept Transformer) and trained a decision model from scratch on structured
  decision forms, against the one-forward-pass letter-logit model from s1 as the matched baseline. On
  held-out forms the coarse-to-fine model gets the whole form right more often than the one-pass
  classifier (table below). I fixed the success gate before touching the test set and I report the full
  story, including a matched-step comparison that first came out negative and reversed once I trained the
  coarse-to-fine model to convergence.

## Track A results: NCM Sudoku on a Radeon 8060S

Sudoku is the cleanest task in the paper to reproduce: the metric is exact (a board is solved or it is
not), the models are the smallest (a 14.9M tokenizer and a 25.5M generator), and the efficiency claim
is sharpest (12 function evaluations against the diffusion baselines' 128). All numbers below are from
the released checkpoints run under ROCm on EVO, BF16.

| Difficulty | s1-ncm on AMD (Radeon 8060S) | NCM paper, Table 3 | Baselines in the paper |
| --- | ---: | ---: | --- |
| Easy | **99.60%** solved | 99.5% | MDLM 92.0, DUO 96.3 (128 NFE) |
| Medium | **97.70%** solved | 96.5% | MDLM 77.1, DUO 84.7 (128 NFE) |
| Hard | **89.70%** solved | 86.1% | MDLM 30.2, DUO 58.4 (128 NFE) |

NCM solves these in **12 function evaluations**, against the 128 the diffusion baselines use. On the
iGPU I measured 309 boards per second at batch 16 (51.7 ms per batch) on hard. The parameter counts
reported at load matched the paper exactly (14.90M tokenizer, 25.46M generator). My percentages land at
or above the paper's table and match the slightly stronger released checkpoints; the small spread is
seed and numerics variance, and this is ROCm rather than CUDA. Every run and its wall-clock is in
[COMPUTE_LOG.md](COMPUTE_LOG.md).

## Track B results: NCM-S1 vs a one-pass classifier on decision forms

The test is a clean isolation of what coarse-to-fine refinement adds. I generate structured decision
forms in three families (deploy gate, invoice approval, SLA triage): one state, four interdependent
typed fields whose gold answers are exact functions of that state, the way a Sudoku board's cells are
exact. 12,000 train, 1,200 dev, 1,200 test. Two generators share the same backbone, tokenizer and
trainer, and differ in one thing: the code ladder. **NCM-S1** uses the multiscale ladder `[1,2,4,8]`, so
it decides the form coarse to fine and each field conditions on the committed coarser decision. The
**one-pass baseline** uses a single level `[8]`, so it decides all four fields in one pass, independent
given the context. The metric is full-form exact-match: every field of a form correct at once, the
decision analogue of a solved board.

Held-out numbers, both generators trained to convergence, each re-run once to confirm:

| Model | ladder | test full-form exact | test per-field | dev full-form exact | dev per-field |
| --- | --- | ---: | ---: | ---: | ---: |
| NCM-S1 (coarse to fine) | [1,2,4,8] | **0.9400** | **0.9762** | **0.9333** | **0.9710** |
| One-pass baseline (independent) | [8] | 0.9117 | 0.9679 | 0.9208 | 0.9690 |

Coarse-to-fine wins on both splits: +2.8 points full-form exact-match on test, +1.3 on dev. The shape of
the win is the point. The full-form gap (2.8 points on test) is larger than the per-field gap (0.8
points), so the advantage is concentrated in getting the *whole* form coherent at once, not in isolated
fields. That is the joint self-consistency I set out to test: a one-pass classifier decides each field
independently and can contradict itself across them, while generating coarse to fine lets the later
fields agree with the committed ones. It does not come cheap. NCM-S1's four-level objective needed about
four times the training steps the single-level baseline needed to converge, and a matched-step
comparison came out the other way before NCM-S1 had converged; both numbers and that correction are in
[COMPUTE_LOG.md](COMPUTE_LOG.md). This is a single seed on rule-based synthetic forms, measured at
convergence.

The win is concentrated where it should be. Broken out by family on the held-out test set, deploy-gate
and SLA triage saturate at 100% for both models, and the whole gap comes from invoice approval, the
hardest and most interdependent family, where coarse-to-fine beats one-pass 82.0% to 73.5% (+8.5
points). There is a runnable walkthrough of a single deploy-gate decision, filled coarse to fine and
read field by field, in [examples/](examples/README.md).

### The single-field tie-in: an honest negative

The forms above are synthetic, with answers that are exact functions of a known state. To connect NCM-S1
to the rest of the s1 family I also ran it on the real published decision rows, where each question has
one field. At one field the coarse-to-fine hierarchy collapses and NCM-S1 is a one-pass conditional
classifier, so this slice tests nothing about joint consistency: it tests whether a 25M model trained
from scratch can answer the family's actual questions. It cannot. Trained on 32,490 balanced rows, it
reaches 0.9734 accuracy on the training set and 0.3475 on held-out test, essentially chance on every task
type. The predictions are varied rather than collapsed, so the model fits the data and fails to
generalise: the published questions are AQuA math, MMLU, medical QA and toxicity scoring, which need
pretrained world knowledge a from-scratch model does not have. Per-task calibration pulls the overall ECE
from 0.485 to 0.105 but leaves accuracy untouched, a model that is less confident about being wrong. This
misses the plan's bar and I report it rather than tune around a ceiling I cannot move without pretraining.
It also localises the win above: coarse-to-fine buys joint consistency on learnable structured forms,
which is orthogonal to the pretrained knowledge that real single-field decisions require. Full table in
[COMPUTE_LOG.md](COMPUTE_LOG.md).

All three trained models (NCM-S1, the one-pass baseline, and the single-field model) are on the Hub at
[j-raghavan/s1-ncm](https://huggingface.co/j-raghavan/s1-ncm), about 645 MB in all, each with the config
it was trained with, and load back through `ncm.ncm_build`.

## The idea in one paragraph

The expensive half of the parent project, having a Gemma 4 26B teacher label ~90,000 decision rows with
calibrated probability distributions over the answer options, is already done and
[published](https://huggingface.co/datasets/j-raghavan/s1-decision-data). Those soft targets are the
labels and they do not care what the student is. So NCM-S1 keeps the teacher's targets and the same
JevBench and custom test sets, and changes the model: the decision context becomes an NCM prefix, the
answer becomes the code hierarchy NCM generates coarse to fine, and the calibrated probabilities come
from the final level's logits through the s1 per-task calibrators. Because the form is generated coarse
to fine, each field is decided in the context of the committed coarser ones, so a multi-field decision
comes out mutually consistent rather than a set of independent guesses. I measure that as full-form
exact-match (every field right at once) against a one-pass classifier that decides the fields
independently. I am honest that for a single-field question there is nothing to make consistent and the
hierarchy collapses, so NCM-S1 is just a conditional classifier there; that slice is the family tie-in,
not where I expect it to win.

## What's here

| Path | Purpose |
| --- | --- |
| `docs/plan.md` | the full plan: the experiment, the two tracks, the success gate, the risks |
| `ncm/` | the NCM-S1 model and training loop (tokenizer, Next-Concept generator, decision readout) |
| `eval/` | the JevBench and custom scorer and per-task calibration, carried over from the parent |
| `api/` | the `/v1/decisions` server, with the NCM model behind it |
| `examples/` | a runnable worked example: the CI/CD deploy gate, one whole decision filled coarse to fine |
| `scripts/` | EVO setup, checkpoint download, the provenance gate |
| `MODEL_CARD.md` | NCM-S1: what it is, its size, how it was trained, and the held-out results |
| `COMPUTE_LOG.md` | every run on EVO and its wall-clock |
| `LINEAGE.md`, `lineage.yaml` | every method, dataset and model this builds on, and its licence |

## Relationship to s1

- **Parent project:** [j-raghavan/s1-decision-model](https://github.com/j-raghavan/s1-decision-model)
- **Tiny student sibling:** [j-raghavan/s1-embedded](https://github.com/j-raghavan/s1-embedded)
- **Training data, shared:** [j-raghavan/s1-decision-data](https://huggingface.co/datasets/j-raghavan/s1-decision-data)
- **Method:** Next-Concept Modeling, [paper](https://arxiv.org/abs/2610.14162),
  [code](https://github.com/HazyResearch/ncm) (MIT)

Origin and licence of everything this stands on: [LINEAGE.md](LINEAGE.md).

## Licence

My code is Apache 2.0. Next-Concept Modeling is reused under its MIT licence; the s1 decision data keeps
its own mixed-permissive licensing.
