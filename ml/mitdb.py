"""Convert MIT-BIH Arrhythmia Database (lead MLII) to the Node format used by eval/beats_mitdb.mjs.

The record is kept at 360 Hz here; the Node script resamples it to 300 Hz with the app's own resample().
usage: python ml/mitdb.py MITDB_DIR   -> MITDB_DIR/mitdb_int16.bin + mitdb_index.json
"""
import sys, os, json, struct
import numpy as np
d = sys.argv[1]
BEATS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 34, 35, 38}  # AAMI beat labels (N L R a V F J A S E j / Q e n f)


def read_212(path, nsig=2):
    b = np.fromfile(path, np.uint8).reshape(-1, 3).astype(np.int32)
    s0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s1 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    s0[s0 > 2047] -= 4096; s1[s1 > 2047] -= 4096
    return np.stack([s0, s1], 1)


def read_atr(path):
    w = open(path, "rb").read(); i = 0; t = 0; out = []
    while i + 1 < len(w):
        v = w[i] | (w[i + 1] << 8); i += 2
        a, n = v >> 10, v & 0x3FF
        if a == 0 and n == 0:
            break
        if a == 59:  # SKIP
            hi, lo = struct.unpack("<HH", w[i:i + 4]); i += 4; t += (hi << 16) | lo; continue
        if a in (60, 61, 62):
            continue
        if a == 63:
            i += n + (n & 1); continue
        t += n
        if a in BEATS:
            out.append(t)
    return out


recs = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".hea") and f[:-4].isdigit() and os.path.exists(os.path.join(d, f[:-4] + ".atr")))
chunks, offs, ann, names = [], [0], [], []
for r in recs:
    hea = open(os.path.join(d, r + ".hea")).read().split("\n")
    fields = hea[1].split()
    if fields[1] != "212" or "MLII" not in hea[1]:
        continue
    gain = float(fields[2].split("(")[0].split("/")[0]); zero = int(fields[4])
    x = read_212(os.path.join(d, r + ".dat"))[:, 0]
    mv = (x - zero) / gain
    chunks.append(np.round(mv * 1000).astype(np.int16)); offs.append(offs[-1] + len(mv)); names.append(r)
    ann.append(read_atr(os.path.join(d, r + ".atr")))
np.concatenate(chunks).astype("<i2").tofile(os.path.join(d, "mitdb_int16.bin"))
json.dump({"names": names, "offs": offs, "beats": ann, "fs": 360}, open(os.path.join(d, "mitdb_index.json"), "w"))
print(len(names), "records,", sum(len(a) for a in ann), "beats")
