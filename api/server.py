"""The /v1/decisions API, with NCM-S1 behind it.

This serves my from-scratch NCM-S1 decision model through the same typed-decision endpoint the parent s1
project uses, so a caller cannot tell from the contract which model answers. A request carries a `state`
and one or more typed `questions` (`choice`, `noul`, `score`); each question is rendered into an NCM
prefix, the generator runs its single level, and the final-level code logits gathered at the question's
option-letter codes give a calibrated distribution over the options, the same readout the trainer and the
eval use. For a single question the hierarchy collapses to one pass, which is the honest single-field
case: the API is a conditional classifier here, and that is all a per-question decision needs.

The request and answer shapes, the per-type calibration (temperature for choice and score, Platt for
noul) and the `answer()` formatting follow the parent project's `api/server.py`; I reuse that contract so
NCM-S1 is a drop-in. The model loads once at startup from S1_NCM_CKPT (a directory with tokenizer.pt and
generator.pt) using S1_NCM_CONFIG; S1_NCM_CALIBRATION overrides the calibration file.

    S1_NCM_CKPT=outputs/s1-ncm-single uvicorn api.server:app --port 8000
    curl -s localhost:8000/v1/decisions -H 'content-type: application/json' -d '{
      "state": {"ticket": "I was charged twice for order 4471."},
      "questions": {"team": {"type": "choice", "instructions": "Which team should handle this?",
                             "criteria": {"billing": "Payments and refunds", "shipping": "Deliveries",
                                          "tech": "Bugs"}}}}'
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = Path(os.environ.get("S1_NCM_CKPT", ROOT / "outputs" / "s1-single"))
CONFIG = Path(os.environ.get("S1_NCM_CONFIG", ROOT / "ncm" / "configs" / "decisions-single.yaml"))
CALIBRATION = Path(os.environ.get("S1_NCM_CALIBRATION", ROOT / "api" / "calibration_ncm.json"))
DEVICE = os.environ.get("S1_NCM_DEVICE", "cuda")
VERSION = "ncm-s1-v1"


class Question(BaseModel):
    type: Literal["choice", "noul", "score"]
    instructions: str
    criteria: dict[str, str | None] | list[str] | None = None


class DecisionRequest(BaseModel):
    state: Any
    questions: dict[str, Question] = Field(min_length=1)


class CalibrationError(ValueError):
    pass


def load_calibration() -> dict:
    """Per-type calibration: a temperature for choice and score, Platt (a, b) for noul. Identity when the
    file is absent. Raises CalibrationError for a file that would make answers meaningless."""
    if not CALIBRATION.exists():
        return {"choice": {"temperature": 1.0}, "score": {"temperature": 1.0}, "noul": {"a": 1.0, "b": 0.0}}
    try:
        cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
        temps = [float(cal[t]["temperature"]) for t in ("choice", "score")]
        platt = [float(cal["noul"]["a"]), float(cal["noul"]["b"])]
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"{CALIBRATION}: missing or malformed field ({exc!r})") from exc
    if not all(math.isfinite(t) and t > 0 for t in temps) or not all(math.isfinite(x) for x in platt):
        raise CalibrationError(f"{CALIBRATION}: temperatures must be finite and positive, Platt parameters finite")
    return cal


def softmax_t(probs: dict[str, float], t: float) -> dict[str, float]:
    logits = {k: math.log(max(p, 1e-15)) / t for k, p in probs.items()}
    m = max(logits.values())
    exp = {k: math.exp(v - m) for k, v in logits.items()}
    z = sum(exp.values())
    return {k: v / z for k, v in exp.items()}


def answer(question: Question, by_key: dict[str, float], cal: dict) -> dict:
    """Format one calibrated typed answer from the per-option probabilities, following the parent contract."""
    if not by_key or sum(by_key.values()) <= 0:
        raise HTTPException(502, "the model returned no probability for any option")
    if question.type == "noul":
        yes, no = by_key.get("true", 0.0), by_key.get("false", 0.0)
        if yes + no <= 0:
            raise HTTPException(502, "the model returned no probability for yes or no")
        p = yes / (yes + no)
        logit = math.log(max(p, 1e-15)) - math.log(max(1 - p, 1e-15))
        z = cal["noul"]["a"] * logit + cal["noul"]["b"]
        p_cal = 1 / (1 + math.exp(-max(min(z, 50), -50)))
        return {"type": "noul", "noul": p_cal, "noul_raw": p}
    probs = softmax_t(by_key, cal[question.type]["temperature"])
    best = max(probs, key=probs.get)
    if question.type == "choice":
        return {"type": "choice", "choice": best, "confidence": probs[best], "probabilities": probs}
    levels = question.criteria
    return {"type": "score", "score": sum(int(k) * p for k, p in probs.items()), "confidence": probs[best],
            "legend": {str(i): text for i, text in enumerate(levels)}, "probabilities": probs}


def normalise(q: Question) -> tuple[dict, list[str]]:
    """The case-shaped question for rendering, plus the ordered option keys. noul gets default criteria;
    score's ordered levels become integer-string keys so the expected level reads straight off them."""
    if q.type == "noul":
        criteria = q.criteria if isinstance(q.criteria, dict) and q.criteria else {}
        crit = {"true": criteria.get("true") or "Yes, the condition holds.",
                "false": criteria.get("false") or "No, the condition does not hold."}
        return {"instructions": q.instructions, "criteria": crit}, list(crit)
    if q.type == "choice":
        if not (isinstance(q.criteria, dict) and len(q.criteria) >= 2):
            raise HTTPException(422, "choice questions need criteria: a mapping of at least two option keys to descriptions")
        return {"instructions": q.instructions, "criteria": {k: str(v) for k, v in q.criteria.items()}}, list(q.criteria)
    if not (isinstance(q.criteria, list) and len(q.criteria) >= 2):
        raise HTTPException(422, "score questions need criteria: an ordered list of at least two levels")
    crit = {str(i): str(level) for i, level in enumerate(q.criteria)}
    return {"instructions": q.instructions, "criteria": crit}, list(crit)


@functools.lru_cache(maxsize=1)
def _model():
    """Load the NCM-S1 tokenizer and generator once, with the letter-to-code map the readout needs. Heavy,
    so it is cached and loaded lazily."""
    import torch
    from omegaconf import OmegaConf

    import ncm.ncm_build as ncm_build
    from ncm.single_common import build_code_map

    if not (CKPT_DIR / "generator.pt").exists():
        raise RuntimeError(f"no generator.pt under S1_NCM_CKPT={CKPT_DIR}")
    cfg = OmegaConf.load(CONFIG)
    codec = ncm_build.build_vqvae(cfg).to(DEVICE)
    codec.load_state_dict(torch.load(CKPT_DIR / "tokenizer.pt", map_location="cpu")["model"], strict=True)
    codec.eval()
    gen = ncm_build.build_generator(cfg, codec).to(DEVICE)
    gen.load_state_dict(torch.load(CKPT_DIR / "generator.pt", map_location="cpu")["model"], strict=True)
    gen.eval()
    prefix_len = int(cfg.model.prefix_len)
    code_of = build_code_map(codec, DEVICE)      # letter A..Z -> its level-0 code under the frozen tokenizer
    return codec, gen, prefix_len, code_of


def decide(state: Any, question: dict, option_keys: list[str]) -> dict[str, float]:
    """Render one question and read a probability per option key, the same single-level readout train and
    eval use: the generator final-level code logits gathered at each option letter's code. At one field the
    coarse-to-fine hierarchy is degenerate, so this one pass is the whole decision."""
    import torch

    from ncm.decisions import _field_block, _render_field, _state_text
    from ncm.s1_tokenize import PAD_ID, encode_context
    from ncm.single_common import option_logits

    codec, gen, prefix_len, code_of = _model()
    # _render_field needs a gold key; at serve time there is none, so pass the first key and ignore gold_letter.
    field = _render_field(question["instructions"], question, option_keys[0], None)
    context = f"State:\n{_state_text(state)}\n\n{_field_block(field)}\nAnswer:"
    ctx = torch.tensor([encode_context(context, prefix_len)], dtype=torch.long, device=DEVICE)
    opt_codes = torch.tensor([[code_of[lab] for lab in field.labels]], dtype=torch.long, device=DEVICE)
    pad = ctx == PAD_ID
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        ol = option_logits(gen, codec, ctx, prefix_len, opt_codes, pad)   # [1, M] over this question's options
    dist = torch.softmax(ol[0].float(), dim=-1)                           # in option-key order
    return {key: float(p) for key, p in zip(option_keys, dist.tolist())}


app = FastAPI(title="ncm-s1", version="1.0.0")


@app.get("/healthz")
def healthz(response: Response) -> dict:
    """Ready only when the checkpoint loads and the calibration is valid; 503 otherwise."""
    ok, detail = True, "ok"
    try:
        _model()
    except Exception as exc:  # noqa: BLE001  the health check reports any load failure as not-ready
        ok, detail = False, f"model load failed: {exc}"
    try:
        load_calibration()
        cal_msg = str(CALIBRATION) if CALIBRATION.exists() else "identity"
    except CalibrationError as exc:
        ok, cal_msg = False, str(exc)
    if not ok:
        response.status_code = 503
    return {"ok": ok, "version": VERSION, "checkpoint": str(CKPT_DIR), "detail": detail, "calibration": cal_msg}


@app.post("/v1/decisions")
def decisions(req: DecisionRequest) -> dict:
    try:
        cal = load_calibration()
    except CalibrationError as exc:
        raise HTTPException(500, f"server calibration is invalid: {exc}") from exc
    t0 = time.perf_counter()
    answers = {}
    for key, q in req.questions.items():
        question, option_keys = normalise(q)
        by_key = decide(req.state, question, option_keys)
        answers[key] = answer(q, by_key, cal)
    return {"model": VERSION, "answers": answers,
            "usage": {"latency_ms": round((time.perf_counter() - t0) * 1000, 1)}}
