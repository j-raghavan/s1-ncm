"""Shared helpers: put the vendored NCM modules on the path and build the models from a config."""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_NCM = os.path.join(_HERE, "_ncm")
if _NCM not in sys.path:
    sys.path.insert(0, _NCM)

from models.next_concept import NextConceptTransformer  # noqa: E402
from models.vqvae import VQVAE  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402


def load_cfg(difficulty: str):
    return OmegaConf.load(os.path.join(_HERE, "configs", f"sudoku-{difficulty}.yaml"))


def build_vqvae(cfg):
    """Construct the multiscale residual VQ-VAE from config, with random weights (no checkpoint)."""
    return VQVAE(**cfg.tokenizer.vqvae)


def build_generator(cfg, codec):
    """Construct the Next-Concept Transformer around a (frozen) VQ-VAE codec."""
    return NextConceptTransformer(vqvae_local=codec, config=cfg.model)
