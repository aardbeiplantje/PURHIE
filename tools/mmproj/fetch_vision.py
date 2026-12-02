"""Makes the checkpoint directory that `rocm-convert --mmproj` reads, from a Hugging Face repo, without the whole checkpoint.

The repo's config.json, preprocessor_config.json and model.safetensors.index.json are downloaded whole (they are small); the tensors
named model.visual.* are fetched by byte range from their shards, written to OUTDIR/vision.safetensors, and OUTDIR's index maps them
there. Then:
    perl -Ilib -Iblib/lib -Iblib/arch perl/ROCm-Inference/bin/rocm-convert --mmproj OUTDIR /models/NAME.mmproj.gguf
(in the rocm-hip repository the converter is perl/ROCm-Inference/bin/rocm-convert).

usage: fetch_vision.py REPO OUTDIR      e.g. fetch_vision.py Qwen/Qwen3.5-4B-Base /data/mmproj-src/Qwen_Qwen3.5-4B-Base
"""

import json
import os
import struct
import subprocess
import sys

repo, out = sys.argv[1], sys.argv[2]
base = f"https://huggingface.co/{repo}/resolve/main/"
os.makedirs(out, exist_ok=True)


def get(name, dest):
    subprocess.run(["curl", "-sL", "-m", "120", "-o", dest, base + name], check=True)
    return dest


def rng(url, a, b):
    got = subprocess.run(["curl", "-sL", "-m", "1800", "-r", f"{a}-{b}", url], capture_output=True).stdout
    if len(got) != b - a + 1:
        sys.exit(f"short read of {url} bytes {a}-{b}: {len(got)}")
    return got


for name in ("config.json", "preprocessor_config.json", "model.safetensors.index.json"):
    get(name, os.path.join(out, name))
wm = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
visual = sorted(k for k in wm if k.startswith("model.visual."))
if not visual:
    sys.exit(f"{repo}: no model.visual.* tensors")
by_shard = {}
for k in visual:
    by_shard.setdefault(wm[k], []).append(k)
print(f"{repo}: {len(visual)} visual tensors in {len(by_shard)} shard(s)", flush=True)

new_hdr, pieces, off = {}, [], 0
for shard, names in sorted(by_shard.items()):
    url = base + shard
    n = struct.unpack("<Q", rng(url, 0, 7))[0]
    hdr = json.loads(rng(url, 8, 8 + n - 1))
    hdr.pop("__metadata__", None)
    data0 = 8 + n
    spans = [hdr[k]["data_offsets"] for k in names]
    lo = min(a for a, _ in spans)
    hi = max(b for _, b in spans)
    total = sum(b - a for a, b in spans)
    if hi - lo <= 1.1 * total:
        # the visual tensors are one block of the shard (usual for the HF writer): one range, sliced
        block = rng(url, data0 + lo, data0 + hi - 1)
        pieces_of = {k: block[hdr[k]["data_offsets"][0] - lo:hdr[k]["data_offsets"][1] - lo] for k in names}
    else:
        pieces_of = {k: rng(url, data0 + hdr[k]["data_offsets"][0], data0 + hdr[k]["data_offsets"][1] - 1) for k in names}
    for k in names:
        v = hdr[k]
        data = pieces_of[k]
        new_hdr[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + len(data)]}
        pieces.append(data)
        off += len(data)
    print(f"  {shard}: {len(names)} tensors, {off / 1e9:.2f} GB so far", flush=True)

hb = json.dumps(new_hdr, separators=(",", ":")).encode()
hb += b" " * ((8 - len(hb) % 8) % 8)
with open(os.path.join(out, "vision.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(hb)))
    f.write(hb)
    for p in pieces:
        f.write(p)
json.dump({"metadata": {}, "weight_map": {k: "vision.safetensors" for k in visual}},
          open(os.path.join(out, "model.safetensors.index.json"), "w"))
print("wrote", os.path.join(out, "vision.safetensors"), f"{off / 1e9:.2f} GB")
