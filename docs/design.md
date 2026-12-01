# NCM-S1 design notes

This records the design decisions behind Track B that are not spelled out in [plan.md](plan.md), so the
execution has a written reference. The plan is the what and why; this is the how.

## The core tension, stated plainly

NCM models a **sequence**: text becomes a hierarchy of codes, and the transformer generates that hierarchy
coarse to fine. The s1 decision task is mostly a **single categorical**: given a context, pick one of a
handful of options. A single categorical has no natural coarse-to-fine hierarchy, so a literal NCM over a
one-token answer collapses to the baseline's single forward pass. NCM earns its keep only when the target
is a short sequence with structure: a **multi-field decision form**. A real System One service in the
spirit of Jev answers exactly that: one call returns a whole structured verdict (route, priority,
sentiment, needs-escalation, ...). That is the shape I build for, and I say so rather than pretending a
single yes/no benefits from a hierarchy.

## Target representation

- **A decision instance's target is a fixed-length token sequence over a compact answer vocabulary.** Each
  position is one field's answer (an option index), padded to a fixed length L. A single-question instance
  is L_effective = 1; a multi-field form is L_effective = number of fields.
- The **context** (state + the field instructions) is the NCM prefix, using the prefix-LM / block-diagonal
  attention the paper describes. The prefix conditions every level.
- **Calibrated probabilities** come from the final level's per-position logits over the answer vocabulary,
  read through the s1 per-task calibrators (fit on dev only), and scored with the reused `decision_loss`
  (soft-target cross-entropy + Brier, plus ranked probability score for ordinal fields).

## Where multi-field forms come from

s1's published data is one question per row, so genuinely multi-field forms are composed, reusing the same
families and skills as the structured generators in the parent project (deploy gates, invoices, SLAs,
payload validation): one structured state, several typed fields, each with an exact rule-computed gold
answer, the way Sudoku's cells are exact. The published single-question targets are still reused directly,
both to pretrain the generator and as the JevBench tie-in to the rest of the family.

## Execution order for Track B

1. **B0, validate the reimplemented training loop on Sudoku.** The official repo ships no training code, so
   before trusting my loop on decisions I reimplement it and retrain a Sudoku tokenizer and generator from
   scratch, then check they approach the released checkpoints' solve rates (Track A: 99.60 / 97.70 / 89.70).
   Sudoku is the right anchor: exact metric, smallest models, and I have the authors' numbers to hit. This
   validates every moving part (VQ-VAE training with nested dropout, the per-level cross-entropy, the level
   weighting, conditioning corruption, coarse-to-fine sampling) against a known target.
2. **B1, decision data.** Define the answer-sequence representation; compose the multi-field forms; wire the
   published single-question s1 targets and the JevBench + custom eval.
3. **B2, train NCM-S1.** Tokenizer to its reconstruction bar, then the generator; a matched-size
   letter-logit decoder as the baseline; score on dev, select, then test once; calibrate on dev.
4. **B3, write up and publish** the weights, with the success gate's verdict reported either way.

## Reuse map

- NCM model modules (`models/next_concept.py`, `quant.py`, `vae.py`, `common.py`), MIT, vendored into
  `ncm/` with attribution; my training loop and decision adaptation sit on top.
- s1 `decision_loss` and the JevBench + custom scorer and calibration, carried from the parent project.
- The published s1 decision data, reused unchanged as the training targets.
