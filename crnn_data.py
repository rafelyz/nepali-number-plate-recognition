"""Synthetic plate data for the CRNN (no torch here, so multiprocessing is safe).

usage: python crnn_data.py N_TRAIN   -> data/processed/crnn_train.npz and crnn_val.npz
"""
import multiprocessing as mp
import sys

import cv2
import numpy as np

import plate_utils as pu

CLASSES = pu.load_classes()
SEP = len(CLASSES) + 1
IMG_H, IMG_W = 64, 192
NEW_FMT, ZONE_BIAS, REAL_STYLE, REAL_PRIOR, NATURAL, LOT_NEW = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0       # set by the command line below


def preprocess(img, size=None):
    h, w = size or (IMG_H, IMG_W)
    g = pu.to_gray(img)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)


def encode(rows):
    cid = {c: i + 1 for i, c in enumerate(CLASSES)}
    out = []
    for r, row in enumerate(rows):
        if r:
            out.append(SEP)
        out += [cid[c] for c in row]
    return out


def _gen(args):
    seed, split = args
    import plate_synth as ps
    rng = np.random.default_rng(seed)
    img, rows = ps.make_plate(rng, two_rows=(rng.random() < 0.67), split=split, hard=True,
                              new_fmt_prob=NEW_FMT, zone_bias=ZONE_BIAS, real_style=REAL_STYLE, real_prior=REAL_PRIOR, natural=NATURAL, lot_new=LOT_NEW)
    return preprocess(img), encode(rows)


def make_dataset(n, seed0, split, workers=8):
    with mp.get_context("fork").Pool(workers) as pool:
        out = pool.map(_gen, [(seed0 + i, split) for i in range(n)], chunksize=64)
    X = np.stack([o[0] for o in out])
    lens = np.array([len(o[1]) for o in out]); flat = np.array([k for o in out for k in o[1]], np.int16)
    return X, flat, lens


def save(path, X, flat, lens):
    np.savez_compressed(path, X=X, flat=flat, lens=lens)


def load(path):
    d = np.load(path)
    X, flat, lens = d["X"], d["flat"], d["lens"]
    ends = np.cumsum(lens); starts = ends - lens
    return X, [flat[s:e].tolist() for s, e in zip(starts, ends)]


if __name__ == "__main__":
    n = int(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else ""            # "v2" -> mixed plate layouts
    if tag == "v2":
        NEW_FMT, ZONE_BIAS = 0.35, 0.5
    if tag == "v4":                                   # + real priors (ना zone letter, dot, 2-digit codes, province glyphs), 80x240 input
        NEW_FMT, ZONE_BIAS, REAL_STYLE, REAL_PRIOR = 0.15, 0.3, 0.6, 0.6
        IMG_H, IMG_W = 80, 240
    if tag == "v6":                                   # v5 + 35% newer-format plates (3 lot digits + letter, e.g. ०२६प ७७९२)
        NEW_FMT, ZONE_BIAS, REAL_STYLE, REAL_PRIOR, NATURAL, LOT_NEW = 0.15, 0.3, 0.6, 0.6, 0.7, 0.35
        IMG_H, IMG_W = 80, 240
    if tag == "v5":                                   # v4 + natural glyph widths (thin १ stays thin) on 70% of plates
        NEW_FMT, ZONE_BIAS, REAL_STYLE, REAL_PRIOR, NATURAL = 0.15, 0.3, 0.6, 0.6, 0.7
        IMG_H, IMG_W = 80, 240
    if tag == "v3":                                   # + real-style plates: small top row, big bold digits
        NEW_FMT, ZONE_BIAS, REAL_STYLE = 0.35, 0.5, 0.6
    save(f"data/processed/crnn_val{tag}.npz", *make_dataset(2000, 9_000_000, "val"))
    save(f"data/processed/crnn_train{tag}.npz", *make_dataset(n, 1_000_000, "train"))
    print(f"saved crnn_train{tag}.npz ({n} plates) and crnn_val{tag}.npz (2000 plates)")
