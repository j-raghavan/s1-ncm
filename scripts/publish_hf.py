"""Publish the from-scratch NCM-S1 weights to the Hugging Face Hub.

I run this on EVO, where the trained checkpoints live. It uploads each model as its own folder under one
model repo (default j-raghavan/s1-ncm): the tokenizer, the generator and the exact config each was trained
with, so the repo is self-describing and loads back through `ncm.ncm_build`. The repo README is built from
MODEL_CARD.md. Nothing here reads a decision or any private data; it moves model weights and text only.

Auth: pass --token, or set HF_TOKEN, or `hf auth login` first. A write token is required.

    # on EVO, checkpoints under outputs/
    HF_TOKEN=hf_xxx python scripts/publish_hf.py \
        --ncm-s1 outputs/s1-ncm-long --baseline outputs/s1-base --single outputs/s1-ncm-single

Each --<name> DIR is uploaded to <repo>/<name>/ with its tokenizer.pt, generator.pt and config.yaml.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Which repo subfolder each model goes to, and the config it was trained with (copied in as config.yaml).
CONFIGS = {
    "ncm-s1": ROOT / "ncm" / "configs" / "decisions.yaml",
    "baseline": ROOT / "ncm" / "configs" / "decisions-baseline.yaml",
    "single": ROOT / "ncm" / "configs" / "decisions-single.yaml",
}
SUBFOLDER = {"ncm-s1": "ncm-s1", "baseline": "baseline", "single": "ncm-s1-single"}

# The model-card metadata block. The Hub reads this to render the license, tags and dataset link; without
# it the card shows no metadata and the Hub warns. My code is Apache-2.0 (NCM credited MIT in the card).
FRONTMATTER = """---
license: apache-2.0
tags:
- next-concept-modeling
- decision-model
- system-one
- s1
datasets:
- j-raghavan/s1-decision-data
---

"""

# A short landing note at the very top of the card: what it is and a link to the live in-browser demo,
# with the recorded GIF (served from the Pages site). This sits above the load snippet and the model card.
LANDING = """# NCM-S1

A System One decision model built with Next-Concept Modeling, trained from scratch on a single AMD iGPU.
It reads a decision context and fills a whole structured form at once, coarse to fine, so the fields come
out mutually consistent, each with its own calibrated probability.

**[Run it live in your browser](https://j-raghavan.github.io/s1-ncm/)** (the real model, exported to ONNX
and computed on your device, nothing precomputed), alongside the full
**[code and training repo](https://github.com/j-raghavan/s1-ncm)**.

[![NCM-S1 filling a deploy-gate form and then an invoice-approval form live in the browser, coarse to fine](https://j-raghavan.github.io/s1-ncm/ncm-s1-demo.gif)](https://j-raghavan.github.io/s1-ncm/)

"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="j-raghavan/s1-ncm", help="Hub model repo id")
    ap.add_argument("--ncm-s1", type=Path, help="checkpoint dir for the multi-field NCM-S1 model")
    ap.add_argument("--baseline", type=Path, help="checkpoint dir for the one-pass baseline")
    ap.add_argument("--single", type=Path, help="checkpoint dir for the single-field NCM-S1 model")
    ap.add_argument("--token", default=None, help="HF write token (else HF_TOKEN env or a prior login)")
    ap.add_argument("--private", action="store_true", help="create the repo private (default public)")
    ap.add_argument("--dry-run", action="store_true", help="stage the upload layout locally and stop")
    ap.add_argument("--readme-only", action="store_true", help="rebuild and upload only the README (model card), leaving the weights untouched")
    args = ap.parse_args()

    models = {k: v for k, v in (("ncm-s1", args.ncm_s1), ("baseline", args.baseline), ("single", args.single)) if v}
    if not models and not args.readme_only:
        ap.error("give at least one of --ncm-s1 / --baseline / --single (or --readme-only)")
    for name, ckpt in models.items():
        for f in ("tokenizer.pt", "generator.pt"):
            if not (ckpt / f).exists():
                ap.error(f"{name}: missing {ckpt / f}")
        if not CONFIGS[name].exists():
            ap.error(f"{name}: missing config {CONFIGS[name]}")

    # Build the README from the model card, with a short Hub-local load note on top.
    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    load_note = (
        "<!-- This README is the model card. The weights load through the training repo's `ncm.ncm_build`; "
        "see https://github.com/j-raghavan/s1-ncm -->\n\n"
        "## Loading\n\n"
        "```python\n"
        "from huggingface_hub import snapshot_download\n"
        "from omegaconf import OmegaConf\n"
        "import torch, ncm.ncm_build as ncm_build  # from github.com/j-raghavan/s1-ncm\n\n"
        "d = snapshot_download('" + args.repo + "', allow_patterns='ncm-s1/*')\n"
        "cfg = OmegaConf.load(f'{d}/ncm-s1/config.yaml')\n"
        "codec = ncm_build.build_vqvae(cfg); codec.load_state_dict(torch.load(f'{d}/ncm-s1/tokenizer.pt')['model'])\n"
        "gen = ncm_build.build_generator(cfg, codec); gen.load_state_dict(torch.load(f'{d}/ncm-s1/generator.pt')['model'])\n"
        "```\n\n"
    )
    readme = FRONTMATTER + LANDING + load_note + card

    if args.dry_run:
        stage = ROOT / "outputs" / "_hf_stage"
        if stage.exists():
            shutil.rmtree(stage)
        for name, ckpt in models.items():
            sub = stage / SUBFOLDER[name]
            sub.mkdir(parents=True)
            for f in ("tokenizer.pt", "generator.pt"):
                (sub / f).symlink_to((ckpt / f).resolve())
            shutil.copy(CONFIGS[name], sub / "config.yaml")
        (stage / "README.md").write_text(readme, encoding="utf-8")
        print(f"[publish] dry run staged at {stage}")
        for p in sorted(stage.rglob("*")):
            print("  ", p.relative_to(stage))
        return 0

    from huggingface_hub import HfApi

    api = HfApi(token=args.token)
    who = api.whoami()
    print(f"[publish] authenticated as {who.get('name')}")
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_file(path_or_fileobj=readme.encode("utf-8"), path_in_repo="README.md",
                    repo_id=args.repo, repo_type="model")
    if args.readme_only:
        print(f"[publish] README (model card) updated: https://huggingface.co/{args.repo}")
        return 0
    for name, ckpt in models.items():
        sub = SUBFOLDER[name]
        for f in ("tokenizer.pt", "generator.pt"):
            print(f"[publish] uploading {name}/{f}")
            api.upload_file(path_or_fileobj=str(ckpt / f), path_in_repo=f"{sub}/{f}",
                            repo_id=args.repo, repo_type="model")
        api.upload_file(path_or_fileobj=str(CONFIGS[name]), path_in_repo=f"{sub}/config.yaml",
                        repo_id=args.repo, repo_type="model")
    print(f"[publish] done: https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
