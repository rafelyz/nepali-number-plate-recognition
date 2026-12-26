"""KNN trained on: original training characters + augmented copies (shift, scale, blur, contrast)
+ crops cut by the v4 pipeline from synthetic hard plates built from TRAINING characters only."""
import sys, time, joblib, cv2, numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
import plate_utils as pu, plate_synth as ps, seg_v2

N_PLATES = int(sys.argv[1])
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


Xaug = np.stack([augment(im) for im in Xtr]); yaug = ytr.copy()
Xs, ys = [], []
t0 = time.time(); ok = 0
for i in range(N_PLATES):
    img, rows = ps.make_plate(rng, two_rows=(i % 3 != 0), split="train")
    seg = seg_v2.segment_plate_v4(img)
    if [len(r) for r in seg["rows"]] == [len(r) for r in rows]:
        ok += 1; Xs.append(seg["crops"]); ys.extend(cid[c] for r in rows for c in r)
print(f"{ok}/{N_PLATES} plates segmented right ({time.time()-t0:.0f}s)", flush=True)
X = np.concatenate([Xtr, Xaug] + Xs); y = np.concatenate([ytr, yaug, np.array(ys)])
m = Pipeline([("prep", FunctionTransformer(pu.standardize_per_image)), ("pca", PCA(n_components=100, random_state=42)),
              ("knn", KNeighborsClassifier(n_neighbors=1))]).fit(X, y)
joblib.dump(m, "models/knn_v4.joblib"); print("saved models/knn_v4.joblib on", len(X), "crops")
