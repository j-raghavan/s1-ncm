"""Turn decisions into NCM-S1 training examples: a text context prefix and a short answer target.

NCM-S1 is a conditional Next-Concept model in the shape of the paper's XSum setup. The decision context
(the state plus each field's instructions and lettered options) is the prefix. The answer (one option
letter per field) is the short target the VQ-VAE tokenises and the transformer generates coarse to fine.
At read time, the final-level decode gives text-vocab logits at each answer position, and I restrict
those to the field's option-letter tokens to recover a calibrated distribution, exactly as the parent
project reads option-letter logits, but from the NCM decode.

This module builds the examples as plain text and option metadata. The GPT-2 tokenisation and the
letter-token-id readout are a thin wrapper added where the model runs; everything here is pure Python and
self-checkable. Two sources feed it: the published single-question rows
(`j-raghavan/s1-decision-data`, with teacher soft targets) and the multi-field forms from `ncm.forms`
(exact one-hot gold).
"""

from __future__ import annotations

import json
import string
from dataclasses import dataclass

LETTERS = list(string.ascii_uppercase)


def letter_labels(n: int) -> list[str]:
    """A, B, C, ... for n options. n is at most 17 in this data, so single letters always suffice."""
    if n > len(LETTERS):
        raise ValueError(f"{n} options exceeds the single-letter readout; this data tops out at 17")
    return LETTERS[:n]


@dataclass
class Field:
    name: str
    instructions: str
    option_keys: list[str]      # the decision's own keys, e.g. ["ship", "hold", "rollback"]
    option_texts: list[str]     # human-readable option descriptions
    labels: list[str]           # the letters A, B, ... shown for the options
    gold_letter: str            # the correct letter
    target: list[float]         # soft distribution over the options (one-hot for exact-gold forms)


@dataclass
class Example:
    context: str                # the rendered prefix text
    fields: list[Field]
    answer: str                 # the concatenated gold letters, the generation target text
    source: str                 # "published" or "forms"
    meta: dict


def _state_text(state) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False)


def _render_field(name: str, question: dict, gold, target: dict | None) -> Field:
    keys = list(question["criteria"].keys())
    texts = [str(question["criteria"][k]) for k in keys]
    labels = letter_labels(len(keys))
    key_to_letter = dict(zip(keys, labels))
    gold_letter = key_to_letter[gold]
    if target:
        tgt = [float(target.get(k, 0.0)) for k in keys]
        s = sum(tgt)
        tgt = [v / s for v in tgt] if s > 0 else [1.0 / len(keys)] * len(keys)
    else:
        tgt = [1.0 if k == gold else 0.0 for k in keys]
    return Field(name=name, instructions=str(question["instructions"]), option_keys=keys,
                 option_texts=texts, labels=labels, gold_letter=gold_letter, target=tgt)


def _field_block(field: Field, index: int | None = None) -> str:
    head = field.instructions if index is None else f"({index}) {field.instructions}"
    lines = [head] + [f" {lab}) {txt}" for lab, txt in zip(field.labels, field.option_texts)]
    return "\n".join(lines)


def render_single(row: dict) -> Example:
    """A published single-question row: context + one answer letter, with the teacher's soft target."""
    state = json.loads(row["state"]) if isinstance(row.get("state"), str) else row.get("state")
    question = json.loads(row["question"]) if isinstance(row.get("question"), str) else row["question"]
    target = row.get("target")
    if isinstance(target, str):
        target = json.loads(target) if target else None
    field = _render_field(question.get("instructions", "decision"), question, row["gold"], target)
    context = f"State:\n{_state_text(state)}\n\n{_field_block(field)}\nAnswer:"
    return Example(context=context, fields=[field], answer=field.gold_letter, source="published",
                   meta={"row_id": row.get("row_id"), "family": row.get("family"),
                         "task_type": row.get("task_type")})


def render_form(form: dict) -> Example:
    """A multi-field form from ncm.forms: context with every field, answer is one letter per field."""
    fields: list[Field] = []
    for q in form["fields"]:
        question = {"instructions": q["instructions"], "criteria": q["criteria"]}
        fields.append(_render_field(q["name"], question, q["gold"], None))
    blocks = "\n\n".join(_field_block(f, i + 1) for i, f in enumerate(fields))
    context = f"State:\n{_state_text(form['state'])}\n\n{blocks}\nAnswers:"
    answer = "".join(f.gold_letter for f in fields)
    return Example(context=context, fields=fields, answer=answer, source="forms",
                   meta={"family": form.get("family"), "n_fields": len(fields)})


def iter_published(path: str):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield render_single(json.loads(line))


def iter_forms(path: str):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield render_form(json.loads(line))


def _selfcheck() -> None:
    import ncm.forms as F

    forms = F.generate(50, seed=11)
    for form in forms:
        ex = render_form(form)
        assert len(ex.answer) == len(ex.fields)
        for f in ex.fields:
            assert f.gold_letter in f.labels
            assert abs(sum(f.target) - 1.0) < 1e-6
            assert len(f.target) == len(f.option_keys) == len(f.labels)
    # A synthetic published row with a soft target.
    row = {"state": json.dumps({"x": 1}), "question": json.dumps(
        {"type": "choice", "instructions": "Pick one.", "criteria": {"a": "first", "b": "second", "c": "third"}}),
        "gold": "b", "target": json.dumps({"a": 0.1, "b": 0.7, "c": 0.2}), "row_id": "t-1",
        "family": "t", "task_type": "choice"}
    ex = render_single(row)
    assert ex.answer == "B", ex.answer
    assert ex.fields[0].target == [0.1, 0.7, 0.2], ex.fields[0].target
    sample = render_form(forms[0])
    print("[decisions] selfcheck ok")
    print("  form answer:", sample.answer)
    print("  context preview:\n   " + sample.context.replace("\n", "\n   ")[:600])


if __name__ == "__main__":
    _selfcheck()
