"""Writes the expert reference (tools/alpamayo2/expert_ref.py's .npz) as raw FP32 files for tests/alpamayo_expert_verify.cpp.
The cache is written in the engine's row layout: keys and values [layer][P][8][128]. usage: ref_raw.py NPZ OUTDIR"""
import os
import sys

import numpy as np

npz, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
d = np.load(npz)
P = d["Kp"].shape[3]
def raw(name, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(os.path.join(out, name + ".f32"))
raw("x0", d["x0"].reshape(64, 2))
raw("ts", d["t"])
raw("v", d["v"].reshape(-1, 64, 2))
raw("x_final", d["x_final"].reshape(64, 2))
raw("emb0", d["emb0"].reshape(64, 1536))
# Kp, Vp: [layer][1][8][P][128] -> [layer][P][8][128]
raw("kp", d["Kp"].reshape(64, 8, P, 128).transpose(0, 2, 1, 3))
raw("vp", d["Vp"].reshape(64, 8, P, 128).transpose(0, 2, 1, 3))
open(os.path.join(out, "meta.txt"), "w").write(f"P {P} DELTA {int(d['delta']) if 'delta' in d.files else 0}\n")
print("wrote", out, "P", P)
