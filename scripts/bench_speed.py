"""Benchmark MAMQ train-step memory/speed on random data (random weights).

Usage (repo root): python scripts/bench_speed.py --size 512 --bs 4 --amp bf16
"""
import sys, os, time, argparse, torch, warnings
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="third_party/MAMQ-Net/MAMQ-Net"); ap.add_argument("--size", type=int, default=512)
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--amp", default="fp16")
ap.add_argument("--steps", type=int, default=15); ap.add_argument("--cl", action="store_true")
a = ap.parse_args()
sys.path.insert(0, a.repo)
import modules.MNFM as mn
# random NoisePrint++ weights for timing only
np_path = os.path.join(os.path.dirname(__file__), "np_random.pth")
if not os.path.exists(np_path):
    net = mn.make_net(3, kernels=[3]*17, features=[64]*16+[1], bns=[False]+[True]*15+[False],
                      acts=['relu']*16+['linear'], dilats=[1]*17, bn_momentum=0.1, padding=1)
    torch.save(net.state_dict(), np_path)
_orig = mn.MNFM.__init__
def _init(self, modals=['noiseprint','bayar','srm'], noiseprint_path=None): _orig(self, modals, np_path)
mn.MNFM.__init__ = _init
from mymodel import MAMQ
m = MAMQ(input_size=a.size, rbk_path=None, nbk_path=None).cuda().train()
print("params(M):", round(sum(p.numel() for p in m.parameters())/1e6, 1),
      "trainable(M):", round(sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6, 1))
if a.cl: m = m.to(memory_format=torch.channels_last)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[a.amp]
scaler = torch.amp.GradScaler(enabled=(a.amp == "fp16"))
x = torch.randn(a.bs, 3, a.size, a.size, device="cuda")
if a.cl: x = x.contiguous(memory_format=torch.channels_last)
mask = (torch.rand(a.bs, 1, a.size, a.size, device="cuda") > .8).float(); edge = mask.clone()
torch.cuda.reset_peak_memory_stats(); ts = []
for i in range(a.steps):
    torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=dt, enabled=dt is not None):
        loss = m(x, mask, edge)["backward_loss"]
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); ts.append(time.time() - t)
s = sorted(ts[3:])[len(ts[3:])//2]
print(f"size={a.size} bs={a.bs} amp={a.amp} cl={a.cl} step={s:.3f}s img/s={a.bs/s:.1f} "
      f"peak_mem={torch.cuda.max_memory_allocated()/2**30:.2f}GiB loss={loss.item():.3f}")
