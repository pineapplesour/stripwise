"""Train the rhythm model on PhysioNet/CinC 2017 (CPU only).

usage: CUDA_VISIBLE_DEVICES= python ml/train.py DATA_DIR OUT_DIR [epochs] [seed]
Model selection and temperature use the validation split only; the test split is scored once at the end.
"""
import sys, os, json, time
import numpy as np
import torch
import torch.nn.functional as F
from common import preprocess, split_of, Net, CLASSES, FS

DATA, OUT = sys.argv[1], sys.argv[2]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(8)
torch.manual_seed(SEED); np.random.seed(SEED)

z = np.load(os.path.join(DATA, "cinc2017.npz"))
raw, offs, names, labels = z["raw"], z["offs"], z["names"], z["labels"]
RAW = [raw[offs[i]:offs[i + 1]].astype(np.float32) for i in range(len(names))]   # ADC units (1000 per mV)
X = [preprocess(r) for r in RAW]                                                  # clean, for validation/test
WANDER = float(os.environ.get("WANDER", "0.5"))  # probability of adding synthetic baseline wander to a training crop
sp = np.array([split_of(n) for n in names])
idx = {s: np.where(sp == s)[0] for s in ["train", "val", "test"]}
print({s: (len(v), np.bincount(labels[v], minlength=4).tolist()) for s, v in idx.items()}, flush=True)

CROP = 18 * FS
cnt = np.bincount(labels[idx["train"]], minlength=4)
w = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32); w = w / w.mean()


def batch(ids):
    xb = np.zeros((len(ids), 1, CROP), np.float32); mb = np.zeros((len(ids), CROP), bool)
    for j, i in enumerate(ids):
        r = RAW[i]
        if len(r) > CROP:
            s = np.random.randint(0, len(r) - CROP + 1); r = r[s:s + CROP]
        r = r.astype(np.float64)
        if np.random.rand() < WANDER:
            # breathing / movement: 1-2 slow sinusoids (0.05-0.7 Hz, up to 1 mV) plus an occasional step
            t = np.arange(len(r)) / FS
            for _ in range(np.random.randint(1, 3)):
                r = r + 1000 * np.random.uniform(0, 1.0) * np.sin(2 * np.pi * np.random.uniform(0.05, 0.7) * t + np.random.uniform(0, 6.3))
            if np.random.rand() < 0.2:
                r = r + 1000 * np.random.uniform(-1, 1) * (t > np.random.uniform(0, t[-1]))
        x = preprocess(r)
        x = x * np.float32(np.exp(np.random.uniform(-0.25, 0.25)))
        if np.random.rand() < 0.2:
            x = -x
        x = x + np.float32(np.random.normal(0, 0.05)) * np.random.randn(len(x)).astype(np.float32)
        xb[j, 0, :len(x)] = x; mb[j, :len(x)] = True
    return torch.from_numpy(xb), torch.from_numpy(mb)


def downmask(mb, T):
    # evidence step t covers input around t*128; valid if its centre is inside the record
    L = mb.sum(1)
    t = torch.arange(T)[None, :] * 128 + 64
    return t < L[:, None]


@torch.no_grad()
def predict(model, ids):
    model.eval(); out = []
    for i in ids:
        lg, _ = model(torch.from_numpy(X[i])[None, None])
        out.append(lg[0].numpy())
    return np.array(out)


def f1s(y, p):
    r = []
    for c in range(4):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        r.append(2 * tp / max(2 * tp + fp + fn, 1))
    return r  # challenge score = mean of N, A, O


model = Net()
print("params", sum(p.numel() for p in model.parameters()), flush=True)
opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
steps = EPOCHS * (len(idx["train"]) // 64)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.15)
best, hist = -1, []
for ep in range(EPOCHS):
    model.train(); t0 = time.time(); perm = np.random.permutation(idx["train"]); tl = 0
    for b in range(len(perm) // 64):
        ids = perm[b * 64:(b + 1) * 64]
        xb, mb = batch(ids)
        e = model.evidence(xb)
        m = downmask(mb, e.shape[-1]).float()[:, None]
        lg = (e * m).sum(-1) / m.sum(-1).clamp(min=1)
        loss = F.cross_entropy(lg, torch.from_numpy(labels[ids]).long(), weight=w, label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
    lv = predict(model, idx["val"]); f = f1s(labels[idx["val"]], lv.argmax(1)); sc = float(np.mean(f[:3]))
    hist.append({"epoch": ep, "loss": tl / (b + 1), "val_f1": f, "val_score": sc, "sec": time.time() - t0})
    print(ep, round(tl / (b + 1), 4), [round(x, 3) for x in f], round(sc, 4), round(time.time() - t0), flush=True)
    if sc > best:
        best = sc; torch.save(model.state_dict(), os.path.join(OUT, "model.pt"))

model.load_state_dict(torch.load(os.path.join(OUT, "model.pt")))
lv = predict(model, idx["val"]); yv = labels[idx["val"]]
# temperature on validation (grid search on NLL)
Ts = np.linspace(0.5, 3, 51)
nll = [F.cross_entropy(torch.from_numpy(lv / T), torch.from_numpy(yv).long()).item() for T in Ts]
T = float(Ts[int(np.argmin(nll))])
lt = predict(model, idx["test"]); yt = labels[idx["test"]]
np.savez(os.path.join(OUT, "preds.npz"), val=lv, test=lt, val_ids=idx["val"], test_ids=idx["test"], T=T)
ft = f1s(yt, lt.argmax(1))
cm = np.zeros((4, 4), int)
for a, b in zip(yt, lt.argmax(1)):
    cm[a, b] += 1
res = {"seed": SEED, "epochs": EPOCHS, "temperature": T, "best_val_score": best,
       "test_f1": dict(zip(CLASSES, ft)), "test_score": float(np.mean(ft[:3])), "test_confusion": cm.tolist(),
       "n": {s: len(v) for s, v in idx.items()}, "history": hist}
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print("T", T, "test", [round(x, 3) for x in ft], round(res["test_score"], 4)); print(cm)
