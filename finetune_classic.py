"""Fine-tune the plate-ready KNN and SVM with real plate characters, scored with the CRNN's 5 folds.

  python finetune_classic.py seg      cut every cleaned real plate into characters (v4 segmenter), cache them
  python finetune_classic.py cv       5-fold CV: plate-ready training set + real characters of the other folds
  python finetune_classic.py final    fit on all plates -> models/knn_plate_ft.joblib, svm_plate_ft.joblib

A real plate gives training characters only if the segmenter finds exactly the rows/characters of its label
(so the labels line up one-to-one). Held-out plates are scored whatever the segmenter does with them,
so the whole-plate number includes segmentation failures. Recipe fixed in advance: each real crop is
copied COPIES times with small shift/zoom/blur and added to the original plate-ready training data.
"""
import csv, json, os, pickle, sys
import numpy as np, cv2, joblib
from joblib import Parallel, delayed
import plate_utils as pu, seg_v2

CL = pu.load_classes()
COPIES = 20
CACHE = os.environ.get("CLASSIC_CACHE", "/private/tmp/claude-501/s/142017546821/scratchpad/classic_seg.pkl")
DEL = "/Users/ray/.claude/uploads/b94a73f3-4a63-42ef-ab95-ce4743009227/3f7dfbf8-deleted_plates.csv"
FIXLAB = {"ishwor_038.jpg": "०२४च६७०८", "nisha_038.jpg": "०२प६५४०"}   # single-line plates, labels had a stray space


def plates_meta():
    d = json.load(open("reports/results/finetune_cv_v6_plates.json")); d = d if isinstance(d, list) else d["plates"]
    dl = {r["filename"] for r in csv.DictReader(open(DEL, encoding="utf-8-sig")) if r["deleted"] == "1"}
    out = []
    for x in d:
        if x["file"] in dl:
            continue
        lab = FIXLAB.get(x["file"], x["label"])
        out.append({"file": x["file"], "dir": x["dir"], "fold": x["fold"],
                    "rows": [pu.tokenize(p, CL) for p in lab.split()]})
    return out


def do_seg():
    res = []
    for i, m in enumerate(plates_meta()):
        img = pu.load_image(f"data/{m['dir']}/{m['file']}")
        s = seg_v2.segment_plate_v4(img)
        res.append({**m, "crops": s["crops"], "seg_rows": [len(r) for r in s["rows"]]})
        if i % 40 == 0: print(i, flush=True)
    pickle.dump(res, open(CACHE, "wb"))
    ok = [r for r in res if r["seg_rows"] == [len(t) for t in r["rows"]]]
    print(f"{len(res)} plates; segmentation matches the label's rows on {len(ok)} ({len(ok)/len(res):.0%}), "
          f"{sum(len(r['crops']) for r in ok)} usable real characters")


def augment(crops, labels, rng):
    X, y = [], []
    for c, l in zip(crops, labels):
        for _ in range(COPIES):
            s = rng.uniform(0.9, 1.1); a = rng.uniform(-4, 4)
            M = cv2.getRotationMatrix2D((16, 16), a, s); M[:, 2] += rng.uniform(-1.5, 1.5, 2)
            im = cv2.warpAffine(c, M, (32, 32), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if rng.random() < 0.4:
                im = cv2.GaussianBlur(im, (3, 3), 0)
            X.append(im); y.append(l)
    return np.stack(X).astype(np.uint8), np.array(y)


def real_chars(plates, rng):
    crops, labels = [], []
    for p in plates:
        if p["seg_rows"] == [len(t) for t in p["rows"]]:
            flat = [c for r in p["rows"] for c in r]
            crops += list(p["crops"]); labels += [CL.index(c) for c in flat]
    return augment(crops, labels, rng) if crops else (np.zeros((0, 32, 32), np.uint8), np.zeros(0, int)), len(crops)


def base_data():
    X, y = pu.load_split("train"); Xe, ye = pu.load_train_extra()
    return np.concatenate([X, Xe]), np.concatenate([y, ye])


def fit(kind, X, y):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    if kind == "knn":
        m = Pipeline([("prep", FunctionTransformer(pu.standardize_per_image)), ("pca", PCA(n_components=100, random_state=42)),
                      ("knn", KNeighborsClassifier(n_neighbors=1))])
    else:
        m = Pipeline([("hog", pu.HOGFeatures(pixels_per_cell=4)), ("svm", SVC(kernel="rbf", C=10, gamma="scale"))])
    return m.fit(X, y)


def lcs(a, b):
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            d[i][j] = d[i-1][j-1] + 1 if x == y else max(d[i-1][j], d[i][j-1])
    return d[-1][-1]


def score(plates, model):
    exact = seg_ok = hit = tot = cc = cs = 0; per = {}
    for p in plates:
        preds = model.predict(p["crops"]) if len(p["crops"]) else []
        chars = [CL[int(k)] for k in preds]
        flat = [c for r in p["rows"] for c in r]
        pr, k = [], 0
        for n in p["seg_rows"]:
            pr.append(chars[k:k + n]); k += n
        ok = p["seg_rows"] == [len(r) for r in p["rows"]]
        seg_ok += ok; ex = pr == p["rows"]; exact += ex
        hit += lcs(flat, chars); tot += len(flat)
        if ok: cs += len(flat); cc += sum(a == b for a, b in zip(chars, flat))
        per[p["file"]] = ex
    return {"plates": len(plates), "exact": exact, "seg_ok": seg_ok, "chars_in_order": hit, "chars": tot,
            "char_acc_when_seg_ok": cc / max(cs, 1)}, per


def cv_fold(f, plates, kinds):
    rng = np.random.default_rng(100 + f)
    tr = [p for p in plates if p["fold"] != f]; te = [p for p in plates if p["fold"] == f]
    (Xr, yr), nreal = real_chars(tr, rng)
    Xb, yb = base_data()
    X = np.concatenate([Xb, Xr]); y = np.concatenate([yb, yr])
    out = {"fold": f, "n_real_crops": nreal}
    for kind in kinds:
        base = joblib.load(f"models/{kind}_plate.joblib")
        ft = fit(kind, X, y)
        out[kind] = {"base": score(te, base), "ft": score(te, ft)}
        print(f"fold {f} {kind}: base {out[kind]['base'][0]['exact']}/{len(te)}  ft {out[kind]['ft'][0]['exact']}/{len(te)}", flush=True)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "seg":
        do_seg()
    elif mode == "cv":
        plates = pickle.load(open(CACHE, "rb"))
        folds = sorted({p["fold"] for p in plates})
        res = Parallel(n_jobs=len(folds))(delayed(cv_fold)(f, plates, ["knn", "svm"]) for f in folds)
        summ = {}
        for kind in ("knn", "svm"):
            for v in ("base", "ft"):
                agg = {k: sum(r[kind][v][0][k] for r in res) for k in ("plates", "exact", "seg_ok", "chars_in_order", "chars")}
                summ[f"{kind}_{v}"] = agg
                print(f"{kind} {v}: whole plate {agg['exact']}/{agg['plates']} = {agg['exact']/agg['plates']:.1%} | "
                      f"segmentation OK {agg['seg_ok']} | chars in order {agg['chars_in_order']}/{agg['chars']} = {agg['chars_in_order']/agg['chars']:.1%}")
        json.dump({"summary": summ, "folds": [{k: (v if k in ("fold", "n_real_crops") else {a: {"metrics": b[0], "exact_per_plate": b[1]} for a, b in v.items()}) for k, v in r.items()} for r in res]},
                  open("reports/results/finetune_classic.json", "w"), indent=1, ensure_ascii=False)
    elif mode == "final":
        plates = pickle.load(open(CACHE, "rb"))
        (Xr, yr), n = real_chars(plates, np.random.default_rng(7)); Xb, yb = base_data()
        X = np.concatenate([Xb, Xr]); y = np.concatenate([yb, yr])
        res = Parallel(n_jobs=2)(delayed(fit)(k, X, y) for k in ("knn", "svm"))
        for k, m in zip(("knn", "svm"), res):
            joblib.dump(m, f"models/{k}_plate_ft.joblib"); print("saved", k, "from", n, "real crops")
