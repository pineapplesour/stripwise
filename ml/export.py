"""Fold BatchNorm into the convolutions and write site/model/{model.json,weights.bin} (float32).

usage: python ml/export.py RUN_DIR SITE_DIR
"""
import sys, os, json
import numpy as np
import torch
from common import Net

run, site = sys.argv[1], sys.argv[2]
model = Net(); model.load_state_dict(torch.load(os.path.join(run, "model.pt"))); model.eval()
P = os.path.join(run, "preds.npz")
T = float(np.load(P)["T"]) if os.path.exists(P) else 1.0
layers, blob = [], []


def fold(conv, bn):
    w = conv.weight.detach().double()
    s = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
    return (w * s[:, None, None]).float().numpy(), (bn.bias.detach().double() - bn.running_mean.double() * s).float().numpy()


def add(name, w, b, stride, pad):
    off = sum(x.size for x in blob)
    blob.append(w.ravel()); blob.append(b.ravel())
    layers.append({"name": name, "cout": w.shape[0], "cin": w.shape[1], "k": w.shape[2], "stride": stride, "pad": pad, "w": off, "b": off + w.size})


add("stem", *fold(model.stem[0], model.stem[1]), 2, 7)
for i, bl in enumerate(model.blocks):
    add(f"b{i}.c1", *fold(bl.c1, bl.b1), bl.c1.stride[0], 4)
    add(f"b{i}.c2", *fold(bl.c2, bl.b2), 1, 4)
    if bl.sc is not None:
        add(f"b{i}.sc", *fold(bl.sc[0], bl.sc[1]), bl.sc[0].stride[0], 0)
add("head", model.head.weight.detach().numpy(), model.head.bias.detach().numpy(), 1, 0)
os.makedirs(os.path.join(site, "model"), exist_ok=True)
np.concatenate(blob).astype("<f4").tofile(os.path.join(site, "model", "weights.bin"))
json.dump({"classes": ["N", "A", "O", "~"], "temperature": T, "layers": layers, "nblocks": len(model.blocks)},
          open(os.path.join(site, "model", "model.json"), "w"), indent=1)
print(len(layers), "layers", sum(x.size for x in blob), "floats, T =", T)
