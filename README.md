# s1-ncm: a System One decision model built with Next-Concept Modeling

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

## Where this stands

Two tracks, the same way s1-embedded reused a published artifact and then made one honest local build.

- **Track A, reproduce NCM on AMD.** Done. The authors benchmarked on an NVIDIA H100; nobody in the
  paper ran it on AMD. I stood up a ROCm PyTorch build on a Radeon 8060S iGPU and ran their released
  Sudoku checkpoints through the official evaluator. It reproduces (table below). This is my anchor: it
  proves the architecture runs on commodity AMD hardware and that my reading of it, which Track B
  reuses, is correct.
- **Track B, build NCM-S1.** In progress. The paper ships inference, evaluation and checkpoints but no
  training code, so I am reimplementing the two-stage training loop (multiscale residual VQ-VAE, then
  the Next-Concept Transformer) and training a decision model from scratch on the published s1 targets,
  against the one-forward-pass letter-logit model from s1 as the baseline. The success gate is fixed
  before I touch the test set, and I will report the result either way.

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
| `scripts/` | EVO setup, checkpoint download, the provenance gate |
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
