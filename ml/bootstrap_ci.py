"""95% bootstrap confidence intervals for the held-out test metrics (2,000 resamples of the 1,277 test records).

usage: python ml/bootstrap_ci.py DATA_DIR RUN_DIR OUT_JSON
"""
import sys, json
import numpy as np

DATA, RUN, OUT = sys.argv[1:4]
z = np.load(f"{DATA}/cinc2017.npz")
p = np.load(f"{RUN}/preds.npz"); ids = p["test_ids"]
y = z["labels"][ids]; yp = p["test"].argmax(1)


def f1(yt, yq, c):
    tp = ((yq == c) & (yt == c)).sum(); fp = ((yq == c) & (yt != c)).sum(); fn = ((yq != c) & (yt == c)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def metrics(yt, yq):
    f = [f1(yt, yq, c) for c in range(4)]
    return {"score": np.mean(f[:3]), "f1_normal": f[0], "f1_af": f[1], "f1_other": f[2], "f1_noisy": f[3], "accuracy": (yt == yq).mean()}


rng = np.random.default_rng(0); base = metrics(y, yp); boot = {k: [] for k in base}
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); m = metrics(y[i], yp[i])
    for k in m: boot[k].append(m[k])
res = {k: {"value": round(float(base[k]), 4), "ci95": [round(float(np.percentile(boot[k], 2.5)), 4), round(float(np.percentile(boot[k], 97.5)), 4)]} for k in base}
res["n_test"] = int(len(y)); json.dump(res, open(OUT, "w"), indent=1); print(json.dumps(res))
