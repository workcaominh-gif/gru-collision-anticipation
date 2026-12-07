import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np, torch
import fcw_lab as L, fcw_zoo as Z
torch.manual_seed(0)
# Synthetic input in the stored feature format: uint8 N x 144 x 256 x 6 = RGB, flow magnitude, flow angle, vehicle mask.
x = torch.randint(0, 255, (4, L.H, L.W, 6), dtype=torch.uint8)
x[..., 5] = 255 * (torch.rand(4, L.H, L.W) > 0.7)
import torch.nn.functional as F
m = Z.StreamGRU().eval()
with torch.no_grad():
    z = m(L.prepare(x, False), 1)          # 1 clip of 4 frames
print("parameters:", sum(q.numel() for q in m.parameters()), "logits:", tuple(z.shape)); assert z.shape == (1, 4)
m.train(); opt = torch.optim.AdamW(m.groups(1e-3), lr=1e-3)
z = m(L.prepare(x, True), 1).float(); tte = torch.tensor([[1.5, 1.0, 0.5, 0.0]])
loss = (-torch.exp(-tte) * F.logsigmoid(z)).mean(); opt.zero_grad(); loss.backward(); opt.step(); print("train step OK", float(loss))
r = m.eval().score_array(x.numpy(), torch.device("cpu")); print("clip risk", r.round(3)); assert r.shape == (4,)
print("smoke OK")
