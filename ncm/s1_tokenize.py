"""GPT-2 tokenisation and the calibrated letter readout for NCM-S1.

The context (a rendered decision) becomes the prefix token ids; the answer (one option letter per field,
padded to L slots) becomes the short target the VQ-VAE tokenises. At read time the final-level decode
gives GPT-2-vocab logits at each answer slot, and `read_field` restricts slot j to field j's option
letters and softmaxes, recovering the option distribution exactly as the parent project reads option
logits, but from the NCM decode. Letters A..Z are single GPT-2 tokens (verified: A=32, B=33, ...), so
one answer slot is one token.
"""

from __future__ import annotations

import functools
import string

PAD_ID = 50257  # GPT-2 <|pad|>, added at this id (in_vocab padded to 50304 in the config)
EOS_ID = 50256
LETTERS = string.ascii_uppercase


@functools.lru_cache(maxsize=1)
def gpt2():
    """The GPT-2 tokenizer with a pad token added at id 50257. Loaded lazily so imports stay cheap."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "<|pad|>"})
    assert tok.convert_tokens_to_ids("<|pad|>") == PAD_ID, tok.convert_tokens_to_ids("<|pad|>")
    return tok


@functools.lru_cache(maxsize=1)
def letter_ids() -> dict[str, int]:
    """Map each letter A..Z to its single GPT-2 token id (bare, no leading space)."""
    tok = gpt2()
    ids = {}
    for let in LETTERS:
        enc = tok.encode(let)
        assert len(enc) == 1, f"{let!r} is not a single GPT-2 token: {enc}"
        ids[let] = enc[0]
    return ids


def encode_context(text: str, prefix_len: int) -> list[int]:
    """Context to exactly prefix_len ids. Keep the tail (instructions and options) when truncating; pad
    the end with PAD_ID when short. The generator masks PAD_ID positions in the prefix."""
    tok = gpt2()
    ids = tok.encode(text)
    if len(ids) > prefix_len:
        ids = ids[-prefix_len:]            # keep the decision-relevant tail
    else:
        ids = ids + [PAD_ID] * (prefix_len - len(ids))
    return ids


def encode_answer(gold_letters: list[str], max_fields: int) -> list[int]:
    """Field gold letters to L answer-slot token ids, padded with PAD_ID."""
    lid = letter_ids()
    ids = [lid[g] for g in gold_letters]
    if len(ids) > max_fields:
        raise ValueError(f"{len(ids)} fields exceeds max_fields={max_fields}")
    return ids + [PAD_ID] * (max_fields - len(ids))


def read_field(slot_logits, option_letters: list[str]):
    """slot_logits: a 1-D tensor over the GPT-2 vocab for one answer slot. Return the probability
    distribution over this field's option letters (a torch tensor, summing to 1)."""
    import torch

    lid = letter_ids()
    idx = torch.tensor([lid[L] for L in option_letters], device=slot_logits.device)
    return torch.log_softmax(slot_logits[idx].float(), -1).exp()


def _selfcheck() -> None:
    """Needs transformers; run on a machine with GPT-2 available (EVO). Checks the round-trip shapes."""
    import ncm.decisions as D
    import ncm.forms as F

    cfg_fields = 8
    ex = D.render_form(F.generate(1, seed=5)[0])
    ctx = encode_context(ex.context, prefix_len=512)
    ans = encode_answer([f.gold_letter for f in ex.fields], max_fields=cfg_fields)
    assert len(ctx) == 512
    assert len(ans) == cfg_fields
    lid = letter_ids()
    for f in ex.fields:
        assert ans[ex.fields.index(f)] == lid[f.gold_letter]
    n_real = sum(1 for t in ans if t != PAD_ID)
    print(f"[s1_tokenize] selfcheck ok: prefix={len(ctx)} answer={ans[:len(ex.fields)]}+pad "
          f"({n_real} real fields), letters A={lid['A']} B={lid['B']}")


if __name__ == "__main__":
    _selfcheck()
