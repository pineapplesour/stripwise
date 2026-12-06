"""PyTorch probabilities for every practice-deck record -> test/fixtures/parity.json (checked by test/parity.test.mjs)."""
import sys, os, json, base64
import numpy as np
import torch
from common import preprocess, Net
run, site, out = sys.argv[1:4]
m = Net(); m.load_state_dict(torch.load(os.path.join(run, "model.pt"))); m.eval()
T = float(np.load(os.path.join(run, "preds.npz"))["T"])
deck = json.load(open(os.path.join(site, "data", "deck.json")))
res = {}
with torch.no_grad():
    for r in deck["records"]:
        x = np.frombuffer(base64.b64decode(r["mv"]), "<i2")
        lg, e = m(torch.from_numpy(preprocess(x))[None, None])
        res[r["id"]] = {"probs": torch.softmax(lg[0] / T, 0).tolist(), "evidence_len": e.shape[-1]}
json.dump(res, open(out, "w"), indent=1); print(len(res))
