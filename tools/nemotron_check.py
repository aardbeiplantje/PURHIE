#!/usr/bin/env python3
"""Word error rates of the Nemotron oracle's dumps against the reference transcripts (PLAN.md item 22, L0).

  tools/nemotron_check.py <manifest.json> <out-dir>

The manifest lists {clip, reference} (LibriSpeech's upper-case text); <out-dir> holds <clip>/offline.json and
<clip>/stream_r<R>.json, as tools/nemotron_oracle.py writes them. Both sides are normalised the same way: lower case,
punctuation dropped except the apostrophe, "mr" read as "mister". Prints the WER of each clip (offline, and each right
context), the mean over the clips, and the count of clips whose stream matches the reference exactly."""
import json
import os
import re
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
out = sys.argv[2]


def norm(text):
    text = text.lower().replace("mr.", "mister").replace("mr ", "mister ")
    text = re.sub(r"[^a-z' ]", " ", text)
    words = [w.strip("'") for w in text.split()]
    return ["mister" if w == "mr" else w for w in words if w]


def wer(ref, hyp):
    """word-level edit distance over the reference length"""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / max(1, len(ref))


rows = []
for item in manifest:
    ref = norm(item["reference"])
    d = os.path.join(out, item["clip"])
    got = {"offline": json.load(open(os.path.join(d, "offline.json")))["text"][0]}
    for right in (0, 1, 6, 13):
        got[f"r{right}"] = json.load(open(os.path.join(d, f"stream_r{right}.json")))["text"]
    rows.append((item["clip"], {k: wer(ref, norm(v)) for k, v in got.items()},
                 {k: norm(v) == ref for k, v in got.items()}))

keys = ["offline", "r0", "r1", "r6", "r13"]
print("clip    " + "".join(f"{k:>9}" for k in keys))
for clip, w, _ in rows:
    print(f"{clip}  " + "".join(f"{w[k] * 100:8.1f}%" for k in keys))
means = {k: sum(w[k] for _, w, _ in rows) / len(rows) for k in keys}
print("mean    " + "".join(f"{means[k] * 100:8.1f}%" for k in keys))
exact = {k: sum(e[k] for _, _, e in rows) for k in keys}
print("exact   " + "".join(f"{exact[k]:>5}/{len(rows):<3}" for k in keys))
