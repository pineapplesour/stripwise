"""Stress tests on the held-out test split, run after each round's model was frozen (the round 1 results led to the round 2 fix).

usage: CUDA_VISIBLE_DEVICES= python ml/robustness.py DATA_DIR RUN_DIR OUT_JSON [NSTDB_DIR]
With NSTDB_DIR (MIT-BIH Noise Stress Test Database: em, ma, bw records), real recorded electrode-motion,
muscle and baseline-wander noise is added at a given SNR (signal power / noise power over the record).
"""
import sys, os, json
import numpy as np
import torch
from common import preprocess, split_of, Net, FS

DATA, RUN, OUT = sys.argv[1:4]
NST = sys.argv[4] if len(sys.argv) > 4 else None
torch.set_num_threads(8)
rng = np.random.default_rng(0)
z = np.load(os.path.join(DATA, "cinc2017.npz"))
raw, offs, names, labels = z["raw"], z["offs"], z["names"], z["labels"]
test = [i for i, n in enumerate(names) if split_of(n) == "test"]
y = labels[test]
model = Net(); model.load_state_dict(torch.load(os.path.join(RUN, "model.pt"))); model.eval()
T = float(np.load(os.path.join(RUN, "preds.npz"))["T"])


def lin_resample(x, fin, fout):
    # same as site/js/signal.js resample(): linear interpolation, n = floor((len-1)*fout/fin)+1
    n = int(np.floor((len(x) - 1) * fout / fin)) + 1
    return np.interp(np.arange(n) * fin / fout, np.arange(len(x)), x)


def mv_of(i):
    return raw[offs[i]:offs[i + 1]].astype(np.float64) / 1000.0


def to_input(mv):
    return preprocess(np.round(mv * 1000.0))  # preprocess() expects ADC units (1000 per mV)


@torch.no_grad()
def probs(fn):
    out = []
    for i in test:
        x = fn(mv_of(i))
        lg, _ = model(torch.from_numpy(to_input(x))[None, None])
        p = torch.softmax(lg[0] / T, 0).numpy(); out.append(p)
    return np.array(out)


def f1(yt, yp, c):
    tp = ((yp == c) & (yt == c)).sum(); fp = ((yp == c) & (yt != c)).sum(); fn = ((yp != c) & (yt == c)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def summary(p):
    yp = p.argmax(1)
    f = [f1(y, yp, c) for c in range(4)]
    conf = p.max(1); sure = conf >= 0.6
    # expected calibration error, 10 bins
    bins = np.linspace(0, 1, 11); ece = 0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            ece += m.mean() * abs((yp[m] == y[m]).mean() - conf[m].mean())
    return {"score": float(np.mean(f[:3])), "f1": [float(v) for v in f], "accuracy": float((yp == y).mean()),
            "af_recall": float(((yp == 1) & (y == 1)).sum() / (y == 1).sum()),
            "sure_share": float(sure.mean()), "sure_accuracy": float((yp[sure] == y[sure]).mean()),
            "unsure_accuracy": float((yp[~sure] == y[~sure]).mean()) if (~sure).any() else None, "ece": float(ece)}


def noise(snr_db):
    def f(x):
        p = np.mean((x - x.mean()) ** 2)
        return x + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(x))
    return f


t = np.arange(120 * FS) / FS
tests = {
    "as recorded": lambda x: x,
    "lead reversed (signal inverted)": lambda x: -x,
    "Apple Watch rate round trip (300 -> 512 -> 300 Hz)": lambda x: lin_resample(lin_resample(x, 300, 512), 512, 300),
    "baseline wander 0.5 mV at 0.3 Hz": lambda x: x + 0.5 * np.sin(2 * np.pi * 0.3 * t[:len(x)]),
    "mains hum 0.1 mV at 60 Hz": lambda x: x + 0.1 * np.sin(2 * np.pi * 60 * t[:len(x)]),
    "white noise, SNR 20 dB": noise(20),
    "white noise, SNR 10 dB": noise(10),
    "first 10 s only": lambda x: x[:10 * FS],
    "first 15 s only": lambda x: x[:15 * FS],
}


def read_212_ch0(path):
    b = np.fromfile(path, np.uint8).reshape(-1, 3).astype(np.int32)
    s0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s0[s0 > 2047] -= 4096
    return s0 / 200.0  # mV (gain 200 adu/mV, zero 0)


def real_noise(kind, snr_db):
    nz = lin_resample(read_212_ch0(os.path.join(NST, kind + ".dat")), 360, 300)
    nz = nz - nz.mean()
    def f(x):
        st = rng.integers(0, len(nz) - len(x)); seg = nz[st:st + len(x)]
        seg = seg - seg.mean()
        ps = np.mean((x - x.mean()) ** 2); pn = np.mean(seg ** 2)
        return x + seg * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return f


if NST:
    tests = {}  # only the real-noise tests
    for kind, name in [("em", "electrode motion"), ("ma", "muscle artefact"), ("bw", "recorded baseline wander")]:
        for snr in (12, 6, 0):
            tests[f"real {name} (NSTDB {kind}), SNR {snr} dB"] = real_noise(kind, snr)
res = {"n_test": len(test), "class_counts": np.bincount(y, minlength=4).tolist(), "temperature": T, "tests": {}}
for k, fn in tests.items():
    res["tests"][k] = summary(probs(fn)); print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in res["tests"][k].items()}, flush=True)
json.dump(res, open(OUT, "w"), indent=1)
