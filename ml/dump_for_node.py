"""Write DATA/raw_int16.bin + DATA/index.json so the Node scripts (stats, deck, parity, eval) read the same records."""
import sys, os, json
import numpy as np
from common import split_of
d = sys.argv[1]; z = np.load(os.path.join(d, "cinc2017.npz"))
z["raw"].astype("<i2").tofile(os.path.join(d, "raw_int16.bin"))
json.dump({"names": z["names"].tolist(), "labels": z["labels"].tolist(), "offs": z["offs"].tolist(),
           "split": [split_of(n) for n in z["names"]]}, open(os.path.join(d, "index.json"), "w"))
