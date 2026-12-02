# Lineage

Everything s1-ncm stands on, and the licence that lets me use it. The machine-readable copy is
[lineage.yaml](lineage.yaml); a CI gate (`scripts/check_lineage.py`) keeps the two in sync and checks
that every source is permissively licensed and that nothing I evaluate on ever trains the model.

## The method: Next-Concept Modeling

s1-ncm is built on **Next-Concept Modeling** (NCM), from Stanford HazyResearch
([paper](https://arxiv.org/abs/2610.14162), [code](https://github.com/HazyResearch/ncm), MIT licensed).
NCM encodes a sequence into a hierarchy of discrete codes with a multiscale residual VQ-VAE, then has a
transformer generate those codes coarse to fine, predicting every code in a level in parallel. I reuse
its model modules and configs as the basis for my training loop, and I use its released Sudoku
checkpoints only to reproduce the paper on AMD before I build my own model. I credit NCM under its MIT
licence; my own code is Apache-2.0.

## The data: s1 decision targets, reused unchanged

The training targets are [j-raghavan/s1-decision-data](https://huggingface.co/datasets/j-raghavan/s1-decision-data):
101,292 typed decision rows (`choice`, `yes/no`, `score`), each carrying the Gemma 4 26B teacher's
calibrated probability distribution over the answer options blended with the gold label. This is the
expensive artifact from the parent project, and I reuse it exactly as published, the same way
s1-embedded did. The teacher (Gemma 4 26B-A4B, Apache-2.0) is reused transitively through that data; I
do not re-run it. Every row's own source licence is recorded in the dataset's attribution.

## Evaluation, which never trains

JevBench and the custom structured-decision set are held out. I score on the dev splits to select, and
on the test splits exactly once. The NCM Sudoku boards and checkpoints are evaluation-only too: they
anchor the Track A reproduction and never touch training.

## Hardware

All training and evaluation runs on **EVO**, my local AMD Ryzen AI Max+ 395 / Radeon 8060S box, under
ROCm 7. No external labelling or relabelling service is involved.

## The live demo

The in-browser demo ([docs/](docs/), hosted at https://j-raghavan.github.io/s1-ncm/) runs the real
NCM-S1 model on the viewer's own device. The trained weights are exported to ONNX and executed with
**ONNX Runtime Web** (Microsoft, MIT); the decision context is tokenised in the browser with
**gpt-tokenizer** (MIT), which I verified reproduces the GPT-2 tokenizer the model trained with exactly.
No input or decision ever leaves the page.
