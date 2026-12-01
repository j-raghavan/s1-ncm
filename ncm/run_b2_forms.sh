#!/usr/bin/env bash
# Train and evaluate NCM-S1 and the one-pass baseline on decision forms, then print the full-form
# exact-match comparison. The NCM-S1 tokenizer is trained separately beforehand; this trains the
# baseline's tokenizer, both generators, and evaluates both on the dev split.
set -e
cd ~/Workspace/SLM/s1-ncm
# shellcheck disable=SC1091
. ~/Workspace/SLM/.venv-rocm/bin/activate

STEPS=${STEPS:-1500}
BATCH=${BATCH:-128}
DATA=outputs/s1-data

echo "=== NCM-S1 generator (multi-level [1,2,4,8]) ==="
python -m ncm.train_s1 --stage generator --config ncm/configs/decisions.yaml --data $DATA --out outputs/s1-ncm --steps "$STEPS" --batch "$BATCH" --corrupt 0.3 --eval-every 1000000
python -m ncm.eval_s1 --config ncm/configs/decisions.yaml --ckpt-dir outputs/s1-ncm --data $DATA --split dev

echo "=== baseline tokenizer (single level [8]) ==="
python -m ncm.train_s1 --stage tokenizer --config ncm/configs/decisions-baseline.yaml --data $DATA --out outputs/s1-base --steps 1200 --eval-every 400
echo "=== baseline generator (one pass) ==="
python -m ncm.train_s1 --stage generator --config ncm/configs/decisions-baseline.yaml --data $DATA --out outputs/s1-base --steps "$STEPS" --batch "$BATCH" --corrupt 0.3 --eval-every 1000000
python -m ncm.eval_s1 --config ncm/configs/decisions-baseline.yaml --ckpt-dir outputs/s1-base --data $DATA --split dev
echo "B2_FORMS_DONE"
