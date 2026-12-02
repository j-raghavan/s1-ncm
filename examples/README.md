# A worked example: the CI/CD deploy gate

This is the clearest way I can show what NCM-S1 is actually for. It is not a text generator and not a
chatbot. It is a tiny, train-from-scratch model that answers a **structured decision**: a form of
several interdependent typed fields, filled as a whole, coarse to fine, so the fields stay mutually
consistent.

A deploy gate is the perfect fit. Given one build state, a release reviewer has to fill a four-field
form at once:

| field | type | options |
| --- | --- | --- |
| `gate` | choice | ship / hold / rollback |
| `severity` | score | none / low / elevated / severe |
| `blocker` | choice | tests / security / coverage / approvals / none |
| `needs_review` | yes-no | human review required before merge? |

These fields are not independent. The sharpest tie is between `gate` and `blocker`: if the gate is
`ship`, the blocker has to be `none`. Naming a blocker while shipping is a self-contradiction. A
one-pass classifier decides each field on its own and can contradict itself. NCM-S1 commits the coarse
decision first and conditions the finer fields on it, so the whole form comes out coherent.

## Run it

The script is `examples/deploy_gate_demo.py`. The weights are on the Hub at
[j-raghavan/s1-ncm](https://huggingface.co/j-raghavan/s1-ncm); `snapshot_download` them and point
`--ncm-s1` and `--baseline` at the `ncm-s1/` and `baseline/` folders. On EVO, where I trained them:

```bash
python -m examples.deploy_gate_demo \
    --ncm-s1 outputs/s1-ncm-long --baseline outputs/s1-base --data outputs/s1-data
```

It runs on the Radeon 8060S iGPU in BF16.

## One decision, in full

I feed it a build with a critical security finding, where shipping would be flatly wrong. NCM-S1 fills
the entire form in one coarse-to-fine pass:

```
State:
    tests: passed
    security_scan: critical
    coverage_pct: 69
    approvals: 1
    change_size: large

NCM-S1 fills the whole form at once (coarse to fine):

    field        decision                                    conf   gold
    gate         rollback (Revert, the change is unsafe)   100.0%   rollback  ok
    severity     3 (severe)                                 99.8%   3         ok
    blocker      security (Security scan)                  100.0%   security  ok
    needs_review true (A human must review it)             100.0%   true      ok

    internally consistent: yes
```

Every field is right, each carries a calibrated confidence, and the form is self-consistent: it rolls
back, calls the risk severe, names security as the blocker, and asks for a human. The gate and the
blocker agree because the blocker was decided in the context of the committed gate.

## Where the advantage shows up

On the held-out test set (1,200 forms across three families), full-form exact-match, every field of a
form correct at once:

| model | deploy_gate | invoice_approval | sla_triage | overall |
| --- | ---: | ---: | ---: | ---: |
| NCM-S1 (coarse to fine) | 100.0% | **82.0%** | 100.0% | **94.0%** |
| one-pass baseline | 100.0% | 73.5% | 100.0% | 91.2% |

The overall gap is +2.8 points, but the per-family split tells the real story. Deploy-gate and SLA
triage saturate for both models, so they are easy. The whole advantage is concentrated in **invoice
approval, the hardest family: +8.5 points (82.0% vs 73.5%)**. That is the family with the most
interdependence between fields (the decision, whether it is over budget, the spend tier, and the single
reason for the decision all have to line up), and it is exactly where answering the form coarse to fine,
rather than field by field independently, pays off.

This is the honest shape of the result: coarse-to-fine refinement buys joint consistency on structured
forms whose fields genuinely have to agree, and the harder and more interdependent the form, the more it
helps. For a single-field question there is nothing to make consistent and the model has no advantage;
that case is covered in the main [README](../README.md).
