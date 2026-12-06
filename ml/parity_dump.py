"""PyTorch probabilities for every practice-deck record -> test/fixtures/parity.json (checked by test/parity.test.mjs)."""
import sys, os, json, base64
import numpy as np
import torch
from common import preprocess, Net
run, site, out = sys.argv[1:4]
m = Net(); m.load_state_dict(torch.load(os.path.join(run, "model.pt"))); m.eval()
T = float(np.load(os.path.join(run, "preds.npz"))["T"])
deck = json.load(open(os.path.join(site, "data", "deck.json")))
pcm = np.fromfile(os.path.join(site, "data", "deck.bin"), "<i2").reshape(-1, deck["length"])
FIRST = [21, 15, 15, 9]  # per class: the first strips of each class (the original 60-strip deck)
seen = [0, 0, 0, 0]
res = {}
with torch.no_grad():
    for k, r in enumerate(deck["records"]):
        seen[r["label"]] += 1
        if seen[r["label"]] > FIRST[r["label"]]:
            continue
        x = pcm[k]
        lg, e = m(torch.from_numpy(preprocess(x))[None, None])
        res[r["id"]] = {"probs": torch.softmax(lg[0] / T, 0).tolist(), "evidence_len": e.shape[-1]}
json.dump(res, open(out, "w"), indent=1); print(len(res))
