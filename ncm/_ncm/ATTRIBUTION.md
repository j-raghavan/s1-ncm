# Vendored from Next-Concept Modeling (NCM)

The code under `ncm/_ncm/` (models, tokenization, utils, kernels) is vendored verbatim from the
Next-Concept Modeling reference implementation by Stanford HazyResearch, used under its MIT licence
(see `LICENSE.ncm`).

- Upstream: https://github.com/HazyResearch/ncm
- Paper: https://arxiv.org/abs/2610.14162
- Commit vendored: af2cf6f63d4b4a1f8b0906a16388d6753f240992

I reuse these model modules unchanged and build my training loop and the NCM-S1 decision adaptation on
top of them (`ncm/train_tokenizer.py`, `ncm/train_generator.py`, and the decision code). The official
repo ships inference, evaluation and checkpoints but no training code, so the training loop here is my
own, written against these modules interfaces.
