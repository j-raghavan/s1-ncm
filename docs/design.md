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

## NCM-S1 architecture (resolved): conditional NCM, the XSum template

Grounding the design in the real data settled the architecture. The published decision rows are single
questions with small option sets (2 for yes/no, 4 to 5 for choice), each with a soft target. A single
categorical has no coarse-to-fine hierarchy, which confirms two things: the genuine NCM showcase is
multi-field forms, and the right reference architecture is the paper's **conditional** setup (XSum
summarization, WMT translation), not Sudoku.

NCM-S1 is a scaled-down XSum-style conditional NCM:

- **One shared text tokenizer** (GPT-2 style) for both the context and the answer, exactly as XSum uses
  GPT-2 for both article and summary. In sudoku the prefix and target shared a vocab; here the shared
  vocab is text.
- **Prefix = the decision context**: the rendered `state` + `question` instructions + lettered options,
  up to `prefix_len` tokens, entered as `raw_token_prefix` through the VQ-VAE encoder's token embedding,
  with `prefix_pad_token_id` for padding and the classifier-free-guidance null branch (as XSum does).
- **Target = the answer**: the chosen option letter for a single field, or the M field letters for a
  multi-field form. The multiscale VQ-VAE tokenizes this short answer sequence; the Next-Concept
  Transformer generates its code hierarchy coarse to fine, conditioned on the context. A whole
  multi-field form is produced in a few parallel steps, which is the point.
- **Calibrated readout**: the final-level decode gives text-vocab logits at each answer position;
  restrict those to the option-letter tokens of that field and softmax, which is exactly s1's letter
  readout, but read from the NCM decode. Calibrate per task on dev with the parent project's calibrators.

### What NCM-S1 actually buys (a correction I owe myself)

I initially framed the advantage as inference efficiency: answer a form in a few parallel steps. That is
wrong for decisions, and I am recording the correction rather than quietly dropping it. A one-pass
classifier answers a whole multi-field form in a single forward pass by reading one logit position per
field, so NCM's K levels are *more* forward passes, not fewer. Efficiency is at best situational (NCM's
K levels beat prompting each field as its own query when a form has more fields than levels, and lose to
a single multi-readout pass).

NCM-S1's real, defensible edge is **joint self-consistency on interdependent fields**, the Sudoku
property applied to decisions. A one-pass classifier predicts every field independently given the
context, so it can emit incoherent combinations (gate = ship but blocker = security). NCM generates the
answer coarse to fine, so later fields condition on the committed coarse decision and the form comes out
mutually consistent. I measure this with **full-form exact-match** (every field right at once), the
decision analogue of Sudoku's solved-board metric, against a matched one-pass classifier that predicts
the fields independently. Per-field accuracy and calibration are reported alongside, and I expect the
gap to show up in joint exact-match even where per-field accuracy is close. On single-question JevBench
the hierarchy collapses and NCM-S1 is just a conditional classifier; that slice is the family tie-in and
the honest place to show NCM-S1 does not beat a plain one-pass model when there is nothing to make
consistent.

The XSum config is the concrete template (`n_embd` 768, `prefix_len` 512, `query_level0`, block-diagonal
attention, `tie_heads_to_codebook`, a 9-level [4096] codebook, GPT-2 `in_vocab` 50304), scaled to the
much shorter decision answer (target length in the low tens, a handful of levels). Where the teacher's
soft targets shape training: the final decode is trained with the reused `decision_loss` (soft-target
cross-entropy + Brier) against the teacher distribution, so the answer codes carry the calibrated answer,
while the generator is trained to hit those codes from the context. Exact-gold multi-field forms (the
showcase) need no teacher and are scored exactly, the way Sudoku boards are.
