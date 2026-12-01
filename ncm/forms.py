"""Generate multi-field structured decision forms with exact, rule-computed gold answers.

A real System One service answers a whole form at once: given one structured state, it fills several
typed fields (route, severity, blocker, whether review is needed, ...). That is the shape Next-Concept
Modeling is built for, so this is where s1-ncm earns its keep: the generator fills every field of a form
in a few parallel coarse-to-fine steps rather than one field at a time.

Each form is one structured `state` plus an ordered list of typed fields. Every field's gold answer is
computed from the state by a fixed rule, so the whole form is exact the way a Sudoku solution is exact,
and needs no teacher. The families here are deliberately distinct from the held-out custom eval families
in the parent project, so the evaluation stays held out. I vary surface form (key style, distractor
fields, where a policy lives) so the model reads the state rather than memorising a layout.

    python -m ncm.forms --per-family 3000 --out data/forms/train.jsonl

Field answers are keyed options; the decision renderer turns each field into lettered options and reads
the chosen letter from the model, exactly as the single-question path does.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(w.capitalize() for w in rest)


def restyle(obj, style: str):
    if style == "snake" or not isinstance(obj, (dict, list)):
        return obj
    if isinstance(obj, dict):
        return {camel(k): restyle(v, style) for k, v in obj.items()}
    return [restyle(v, style) for v in obj]


def distractors(rng: random.Random) -> dict:
    pool = {
        "request_id": f"req_{rng.getrandbits(32):08x}",
        "region": rng.choice(["us-east-1", "eu-west-1", "ap-south-1"]),
        "schema_version": rng.choice(["1.2", "2.0", "2.1"]),
        "trace_id": f"{rng.getrandbits(48):012x}",
    }
    keys = rng.sample(list(pool), rng.randint(0, 2))
    return {k: pool[k] for k in keys}


def choice(name: str, instructions: str, criteria: dict[str, str], gold: str) -> dict:
    return {"name": name, "type": "choice", "instructions": instructions, "criteria": criteria, "gold": gold}


def noul(name: str, instructions: str, true: str, false: str, gold: bool) -> dict:
    return {"name": name, "type": "noul", "instructions": instructions,
            "criteria": {"true": true, "false": false}, "gold": "true" if gold else "false"}


def score(name: str, instructions: str, levels: list[str], gold_idx: int) -> dict:
    return {"name": name, "type": "score", "instructions": instructions,
            "criteria": {str(i): lv for i, lv in enumerate(levels)}, "gold": str(gold_idx)}


# --------------------------------------------------------------------------
# Families: each returns (state, fields). Gold is computed from the state.
# --------------------------------------------------------------------------

def deploy_gate(rng: random.Random):
    tests = rng.choice(["passed", "passed", "failed", "flaky"])
    scan = rng.choice(["clean", "clean", "low", "high", "critical"])
    coverage = rng.randint(55, 98)
    approvals = rng.randint(0, 3)
    change = rng.choice(["small", "medium", "large"])
    state = {"tests": tests, "security_scan": scan, "coverage_pct": coverage,
             "approvals": approvals, "change_size": change}

    blocked = tests != "passed" or scan in ("high", "critical") or coverage < 70 or approvals < 1
    gate = "hold" if blocked else "ship"
    if tests == "failed" or scan == "critical":
        gate = "rollback"
    # severity 0..3
    sev = 0
    sev += {"passed": 0, "flaky": 1, "failed": 3}[tests]
    sev += {"clean": 0, "low": 1, "high": 2, "critical": 3}[scan]
    sev = min(3, sev)
    if tests == "failed" or scan in ("high", "critical"):
        blocker = "tests" if tests == "failed" else "security"
    elif coverage < 70:
        blocker = "coverage"
    elif approvals < 1:
        blocker = "approvals"
    else:
        blocker = "none"
    needs_review = blocked or change == "large"

    fields = [
        choice("gate", "Decide the deploy gate for this change.",
               {"ship": "All gates pass, deploy", "hold": "Block until issues are fixed",
                "rollback": "Revert, the change is unsafe"}, gate),
        score("severity", "Rate the overall risk of shipping now.",
               ["none", "low", "elevated", "severe"], sev),
        choice("blocker", "Which gate is the primary blocker?",
               {"tests": "Test results", "security": "Security scan", "coverage": "Code coverage",
                "approvals": "Missing approvals", "none": "Nothing is blocking"}, blocker),
        noul("needs_review", "Does this change require a human review before merge?",
             "A human must review it", "It can proceed without review", needs_review),
    ]
    return state, fields


def invoice_approval(rng: random.Random):
    amount = rng.randint(50, 50000)
    budget = rng.randint(1000, 40000)
    vendor = rng.choice(["approved", "approved", "new", "flagged"])
    po = rng.choice([True, True, False])
    dup = rng.choice([False, False, False, True])
    state = {"amount_usd": amount, "remaining_budget_usd": budget, "vendor_status": vendor,
             "purchase_order": po, "possible_duplicate": dup}

    if dup or vendor == "flagged":
        decision = "reject"
    elif amount > budget or not po or vendor == "new" or amount > 10000:
        decision = "escalate"
    else:
        decision = "approve"
    over_budget = amount > budget
    tier = 0 if amount < 1000 else 1 if amount < 10000 else 2 if amount < 25000 else 3
    reason = ("duplicate" if dup else "vendor" if vendor in ("new", "flagged")
              else "over_budget" if over_budget else "no_po" if not po else "none")

    fields = [
        choice("decision", "Decide how to handle this invoice.",
               {"approve": "Pay it", "escalate": "Send for manager approval", "reject": "Do not pay"},
               decision),
        noul("over_budget", "Does the amount exceed the remaining budget?",
             "It is over budget", "It is within budget", over_budget),
        score("amount_tier", "Place the amount on the spend tier.",
              ["petty", "standard", "large", "major"], tier),
        choice("reason", "What is the main reason for the decision?",
               {"duplicate": "Looks like a duplicate", "vendor": "Vendor status",
                "over_budget": "Exceeds budget", "no_po": "Missing purchase order",
                "none": "Nothing of concern"}, reason),
    ]
    return state, fields


def sla_triage(rng: random.Random):
    plan = rng.choice(["free", "standard", "premium", "enterprise"])
    impact = rng.choice(["one_user", "team", "org", "all_customers"])
    workaround = rng.choice([True, False, False])
    elapsed = rng.randint(0, 48)
    state = {"plan": plan, "impact": impact, "has_workaround": workaround, "hours_open": elapsed}

    sev = {"one_user": 0, "team": 1, "org": 2, "all_customers": 3}[impact]
    if not workaround:
        sev = min(3, sev + 1)
    priority = "p1" if sev >= 3 else "p2" if sev == 2 else "p3" if sev == 1 else "p4"
    if plan in ("premium", "enterprise") and sev >= 2:
        priority = "p1"
    breach_risk = (plan == "enterprise" and elapsed > 4) or (sev >= 2 and elapsed > 12)
    route = "oncall" if priority == "p1" else "support" if priority in ("p2", "p3") else "queue"

    fields = [
        choice("priority", "Assign a support priority.",
               {"p1": "Critical, page oncall", "p2": "High", "p3": "Normal", "p4": "Low"}, priority),
        score("impact_level", "Rate the customer impact.",
              ["single user", "team", "organisation", "all customers"], sev),
        noul("breach_risk", "Is this at risk of breaching its SLA?",
             "At risk of breach", "Within SLA", breach_risk),
        choice("route", "Where should this be routed?",
               {"oncall": "Oncall engineer", "support": "Support team", "queue": "Backlog queue"}, route),
    ]
    return state, fields


FAMILIES = {"deploy_gate": deploy_gate, "invoice_approval": invoice_approval, "sla_triage": sla_triage}


def make_form(family: str, rng: random.Random) -> dict:
    builder = FAMILIES[family]
    state, fields = builder(rng)
    state = {**state, **distractors(rng)}
    state = restyle(state, rng.choice(["snake", "camel"]))
    return {"family": family, "state": state, "fields": fields}


def generate(per_family: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for family in FAMILIES:
        for _ in range(per_family):
            rows.append(make_form(family, rng))
    rng.shuffle(rows)
    return rows


def _selfcheck() -> None:
    """Every gold key must be a real option in its field, and the generator must be deterministic."""
    rows = generate(200, seed=7)
    rows2 = generate(200, seed=7)
    assert rows == rows2, "generation is not deterministic for a fixed seed"
    for r in rows:
        assert r["fields"], r["family"]
        for f in r["fields"]:
            assert f["gold"] in f["criteria"], f"{r['family']}.{f['name']} gold {f['gold']} not in options"
    counts = {fam: sum(r["family"] == fam for r in rows) for fam in FAMILIES}
    print(f"[forms] selfcheck ok: {len(rows)} rows, {counts}, "
          f"fields/form={sorted({len(r['fields']) for r in rows})}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/forms/train.jsonl")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        _selfcheck()
        return
    rows = generate(a.per_family, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[forms] wrote {len(rows)} forms to {out}")


if __name__ == "__main__":
    main()
