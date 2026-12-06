"""Load PhysioNet 2017 .mat files into one compact npz (raw int16 + offsets + labels)."""
import sys, os, csv
import numpy as np
import scipy.io as sio

src = sys.argv[1]  # folder with training2017/ and REFERENCE-v3.csv
rows = list(csv.reader(open(os.path.join(src, "REFERENCE-v3.csv"))))
names, labels, chunks, offs = [], [], [], [0]
for rec, lab in rows:
    v = sio.loadmat(os.path.join(src, "training2017", rec + ".mat"))["val"][0].astype(np.int16)
    names.append(rec); labels.append("NAO~".index(lab)); chunks.append(v); offs.append(offs[-1] + len(v))
np.savez(os.path.join(src, "cinc2017.npz"), raw=np.concatenate(chunks), offs=np.array(offs), names=np.array(names), labels=np.array(labels))
print(len(names), offs[-1])
