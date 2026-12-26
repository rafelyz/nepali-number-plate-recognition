"""Build the EXTRA training data for the plate-ready KNN and SVM (the CRNN and the whole-plate CNN use synthetic plates, not these crops).

kind 0 : augmented copies of the 70 % training characters (shift, zoom, rotate, blur, brightness)
kind 1 : character crops cut out by the plate pipeline (seg_v2.segment_plate_v4) from synthetic
         plates built from TRAINING characters only (labels are exact)

Saved to data/processed/train_extra.npz. Validation characters are never used.
Same seed and code as train_v4.py, so it reproduces the data behind models/knn_plate.joblib.
"""
import sys, time, cv2, numpy as np
import plate_utils as pu, plate_synth as ps, seg_v2

N_PLATES = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
CLASSES = pu.load_classes(); cid = {c: i for i, c in enumerate(CLASSES)}
Xtr, ytr = pu.load_split("train")
rng = np.random.default_rng(31)


def augment(img):
    s = rng.uniform(0.85, 1.12); tx, ty = rng.uniform(-3, 3, 2); a = rng.uniform(-6, 6)
    M = cv2.getRotationMatrix2D((16, 16), a, s); M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (32, 32), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.6:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.3))
    out = out.astype(np.float32) * rng.uniform(0.75, 1.1) + rng.uniform(-15, 15) + rng.normal(0, rng.uniform(0, 6), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


Xaug = np.stack([augment(im) for im in Xtr])
Xs, ys = [], []; t0 = time.time(); ok = 0
for i in range(N_PLATES):
    img, rows = ps.make_plate(rng, two_rows=(i % 3 != 0), split="train")
    seg = seg_v2.segment_plate_v4(img)
    if [len(r) for r in seg["rows"]] == [len(r) for r in rows]:
        ok += 1; Xs.append(seg["crops"]); ys.extend(cid[c] for r in rows for c in r)
Xp = np.concatenate(Xs); yp = np.array(ys)
print(f"{ok}/{N_PLATES} plates segmented right -> {len(Xp)} pipeline crops ({time.time()-t0:.0f}s)")
np.savez_compressed("data/processed/train_extra.npz",
                    X=np.concatenate([Xaug, Xp]), y=np.concatenate([ytr, yp]),
                    kind=np.concatenate([np.zeros(len(Xaug), np.uint8), np.ones(len(Xp), np.uint8)]))
print("saved data/processed/train_extra.npz")
