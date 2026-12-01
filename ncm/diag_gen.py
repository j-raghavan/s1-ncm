import torch

import ncm_build
from sudoku_data import make_dataset

dev="cuda"
cfg=ncm_build.load_cfg("easy")
codec=ncm_build.build_vqvae(cfg).to(dev).eval()
codec.load_state_dict(torch.load("/home/jayasimh/Workspace/SLM/s1-ncm/outputs/tok-easy/tokenizer.pt",map_location="cpu")["model"],strict=True)
for p in codec.parameters(): p.requires_grad_(False)
gen=ncm_build.build_generator(cfg,codec).to(dev).eval()
ck=torch.load("/home/jayasimh/Workspace/SLM/s1-ncm/outputs/gen-easy/generator.pt",map_location="cpu")
gen.load_state_dict(ck["model"],strict=True)
print("checkpoint step",ck["step"],"saved solve_rate",ck["solve_rate"])
P=int(cfg.model.prefix_len)
pz,so=make_dataset(500,"easy",seed=42+10000)
pz=torch.tensor(pz,device=dev); so=torch.tensor(so,device=dev)
with torch.no_grad():
    # teacher-forced top1 (should be high if training learned the codes)
    idx=codec.encode(so); ncm=codec.vq.idx_to_ncm_input(idx)
    q0=gen.build_l0_query_input(so.size(0),ncm.dtype)
    x=torch.cat([codec.encoder.wte(pz)[:,:P,:],torch.cat([q0,ncm],1)],1)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        lo=gen(x)
    tf_top1=(lo.argmax(-1)==idx).float().mean().item()
    # free-running generation (greedy)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        _,lat=gen.generate(None,pz,temperature=1.0,top_k=1,top_p=1.0,use_kv_cache=True,return_latent=True)
        pred=codec.decoder(lat).argmax(-1)
    cell_acc=(pred==so).float().mean().item()
    board_acc=(pred==so).all(1).float().mean().item()
    # digit-only cell accuracy (ignore separators)
    digit=(so!=10)
    digit_acc=((pred==so)&digit).float().sum().item()/digit.float().sum().item()
print(f"teacher-forced code top1 : {tf_top1:.4f}")
print(f"generated per-cell acc   : {cell_acc:.4f}")
print(f"generated digit-cell acc : {digit_acc:.4f}")
print(f"generated exact-board    : {board_acc:.4f}")
