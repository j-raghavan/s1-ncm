import pickle

import torch
from omegaconf import OmegaConf
from tokenization.vqvae_tokenizer import VQVAETokenizer

import ncm_build
from train_generator import solve_rate

dev = "cuda"
art = "/home/jayasimh/Workspace/SLM/_vendor/ncm/artifacts/sudoku/easy"
dat = "/home/jayasimh/Workspace/SLM/_vendor/ncm/data/sudoku/easy"
cfg = OmegaConf.load(art + "/config.yaml")
cfg.tokenizer.vqvae.checkpoint_path = art + "/tokenizer.pt"
codec = VQVAETokenizer.from_config(cfg.tokenizer).vqvae.to(dev).eval()
for p in codec.parameters():
    p.requires_grad_(False)
gen = ncm_build.build_generator(cfg, codec).to(dev).eval()
gen.load_state_dict(torch.load(art + "/generator.pt", map_location="cpu", weights_only=True)["model"], strict=True)
puz = pickle.load(open(dat + "/puzzles.pickle", "rb"))
sol = pickle.load(open(dat + "/solutions.pickle", "rb"))
N = 500
pz = torch.tensor(puz[:N])
so = torch.tensor(sol[:N])
sr = solve_rate(gen, codec, pz, so, dev)
print(f"RELEASED easy via my solve_rate(): {sr:.4f}   (Track A evaluate.py gave 0.9960)")
