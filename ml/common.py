"""Shared preprocessing, split and model definition.

The preprocessing here is mirrored line for line in site/js/signal.js; test/parity.mjs checks
that the browser and PyTorch give the same probabilities on the same records.
"""
import hashlib
import numpy as np
from scipy.signal import lfilter
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 300                      # PhysioNet 2017 sampling rate (AliveCor, lead I equivalent)
CLASSES = ["N", "A", "O", "~"]  # normal sinus, atrial fibrillation, other rhythm, too noisy
NAMES = ["Normal sinus rhythm", "Atrial fibrillation", "Other rhythm", "Too noisy to read"]
HP_A = 0.99                   # one-pole high-pass (about 0.48 Hz at 300 Hz, ECG monitor mode) to remove baseline wander


def preprocess(raw_int16):
    """raw ADC units (1000 per mV) -> high-passed, robustly scaled float32."""
    x = raw_int16.astype(np.float64) / 1000.0
    # one-pole high-pass y[n] = a*(y[n-1] + x[n] - x[n-1]) with y[-1] = 0, x[-1] = x[0];
    # site/js/signal.js runs the same recursion as a plain loop
    y = lfilter([HP_A, -HP_A], [1.0, -HP_A], x - x[0])
    med = np.median(y)
    mad = np.median(np.abs(y - med)) * 1.4826
    y = (y - med) / max(mad, 1e-3)
    return np.clip(y, -40, 40).astype(np.float32)


def split_of(rec):
    """Deterministic 70/15/15 split by record name."""
    h = int(hashlib.md5(rec.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


class Block(nn.Module):
    def __init__(self, cin, cout, stride, k=9):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, 0, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        s = x if self.sc is None else self.sc(x)
        return F.relu(h + s)


CFG = [(32, 1), (32, 2), (48, 2), (48, 2), (64, 2), (64, 2), (96, 2)]  # total stride 2 * 64 = 128


class Net(nn.Module):
    """Fully convolutional: per-time class evidence, averaged over time.

    The per-time evidence (shape [4, T/128]) is what the app draws under the strip, so the
    "where it looked" band is the model's actual computation, not a post-hoc saliency map.
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 32, 15, 2, 7, bias=False), nn.BatchNorm1d(32), nn.ReLU())
        blocks, c = [], 32
        for cout, s in CFG:
            blocks.append(Block(c, cout, s))
            c = cout
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Conv1d(c, 4, 1)

    def evidence(self, x):
        return self.head(self.drop(self.blocks(self.stem(x))))

    def forward(self, x, mask=None):
        e = self.evidence(x)
        if mask is None:
            return e.mean(-1), e
        m = mask[:, None, : e.shape[-1]].float()
        return (e * m).sum(-1) / m.sum(-1).clamp(min=1), e


def out_len(n):
    """Length of the evidence sequence for an input of n samples (same formula as JS)."""
    n = (n + 2 * 7 - 15) // 2 + 1
    for _, s in CFG:
        n = (n + 2 * 4 - 9) // s + 1
    return n
