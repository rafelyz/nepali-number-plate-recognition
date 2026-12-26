"""Shared helpers: score the segment-then-classify models (KNN, SVM) on the 164 hand-labelled real plates.

The plate-ready KNN and SVM were trained on dataset characters plus augmented / synthetic-plate crops and NEVER on real plates,
so all 164 real plates are a held-out test for them (no cross-validation needed).
Pipeline: real plate -> frozen segmenter v4 (seg_v2.segment_plate_v4) -> one 32 x 32 crop per found character -> classifier -> text.
"""
import csv
import pickle
from pathlib import Path

import numpy as np

import plate_utils as pu

CACHE = Path("data/processed/real_plate_segments.pkl")
DIRS = ("real_labeled", "real_labeled2", "real_labeled3")


def load_real(classes=None):
    classes = classes or pu.load_classes()
    out = []
    for d in DIRS:
        for r in csv.DictReader(open(f"data/{d}/labels.csv", encoding="utf-8-sig")):
            out.append({"file": r["filename"], "dir": d, "label": r["text"],
                        "true_rows": [pu.tokenize(p, classes) for p in r["text"].split()]})
    return out


def segment_all(real):
    """segment every plate (cached on disk: takes about two minutes the first time)."""
    if CACHE.exists():
        cache = pickle.load(open(CACHE, "rb"))
        if all(r["file"] in cache for r in real):
            return [cache[r["file"]] for r in real]
    import seg_v2
    cache = {}
    for r in real:
        s = seg_v2.segment_plate_v4(pu.load_image(f"data/{r['dir']}/{r['file']}"))
        cache[r["file"]] = {"crops": s["crops"], "seg_rows": [len(x) for x in s["rows"]]}
    pickle.dump(cache, open(CACHE, "wb"))
    return [cache[r["file"]] for r in real]


def read_rows(model, seg, classes):
    """classify the crops of one segmented plate and cut the characters back into the segmenter's rows."""
    if not len(seg["crops"]):
        return []
    chars = [classes[int(k)] for k in model.predict(seg["crops"])]
    rows, k = [], 0
    for n in seg["seg_rows"]:
        rows.append(chars[k:k + n]); k += n
    return rows


def lcs(a, b):
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            d[i][j] = d[i - 1][j - 1] + 1 if x == y else max(d[i - 1][j], d[i][j - 1])
    return d[-1][-1]
