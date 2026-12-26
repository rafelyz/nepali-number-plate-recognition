"""Cross-validated fine-tuning of the CRNN (base model v6) on the 164 hand-labelled REAL plates (data/real_labeled, real_labeled2, real_labeled3).

Plates are grouped by look-alike (same physical plate / vehicle, SIFT + homography) and split into K folds; for each fold
the model is fine-tuned on the other folds and scored on the held-out one, so every plate is scored by a model that never
saw it or a look-alike. Each batch mixes real plates (augmented) with synthetic plates so the model keeps what it knew.
Recipe fixed in advance: STEPS=1000, lr 3e-4 -> cosine -> 3e-5, 50/50 real/synthetic batches, K=5.

usage: python finetune_crnn.py cv        # cross-validation report
       python finetune_crnn.py final     # fine-tune on ALL real plates -> models/crnn_ft_{BASE}.pt (no clean test left afterwards)
"""
import csv, json, math, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2, numpy as np, torch, torch.nn.functional as F
import crnn as C, crnn_data, plate_utils as pu

MODE = sys.argv[1]; BASE = sys.argv[2] if len(sys.argv) > 2 else "v4"; SYN = sys.argv[3] if len(sys.argv) > 3 else BASE
K, STEPS, BATCH = 5, 1000, 64
CK = (250, 500, 1000)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
CL = pu.load_classes()
DIRS = ["data/real_labeled", "data/real_labeled2", "data/real_labeled3"]
rows = []; imgs = []; _n = []
for d in DIRS:
    for r in csv.DictReader(open(d + "/labels.csv", encoding="utf-8-sig")):
        rows.append(r); imgs.append(pu.load_image(d + "/" + r["filename"]))
    _n.append(len(rows))
N1, N2 = _n[0], _n[1] - _n[0]
truth = [[pu.tokenize(p, CL) for p in r["text"].split()] for r in rows]
group = [r["group"] for r in rows]; N = len(rows)

# ---- look-alike clusters -> folds
def clusters():
    sift = cv2.SIFT_create(nfeatures=400); bf = cv2.BFMatcher()
    def feats(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        g = cv2.resize(g, (240, max(40, int(g.shape[0] * 240 / g.shape[1])))); return sift.detectAndCompute(cv2.createCLAHE(2.0, (4, 4)).apply(g), None)
    def same(a, b, mi=12):
        (ka, da), (kb, db) = a, b
        if da is None or db is None or len(ka) < 8 or len(kb) < 8: return False
        good = [m for m, n in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < mi: return False
        s = np.float32([ka[m.queryIdx].pt for m in good]); d = np.float32([kb[m.trainIdx].pt for m in good])
        _, mk = cv2.findHomography(s, d, cv2.RANSAC, 5.0); return mk is not None and int(mk.sum()) >= mi
    F_ = [feats(i) for i in imgs]; parent = list(range(N))
    find = lambda x: x if parent[x] == x else find(parent[x])
    for i in range(N):
        for j in range(i + 1, N):
            if same(F_[i], F_[j]) or (rows[i]["text"].replace(" ", "") == rows[j]["text"].replace(" ", "") and len(rows[i]["text"]) > 8):
                parent[find(i)] = find(j)
    return [find(i) for i in range(N)]

cl = clusters(); ids = sorted(set(cl))
size = {c: cl.count(c) for c in ids}
print(f"{N} plates, {len(ids)} look-alike groups, largest {max(size.values())}", flush=True)
load = [0] * K; fold_of = {}
for c in sorted(ids, key=lambda c: -size[c]):            # balanced folds: biggest groups first into the emptiest fold
    k = int(np.argmin(load)); fold_of[c] = k; load[k] += size[c]
fold = np.array([fold_of[c] for c in cl]); print("fold sizes:", load, flush=True)
DIGF = [r["text"][0] in "०१२३४५६७८९" for r in rows]

# ---- data
Xs, Ls = crnn_data.load(f"data/processed/crnn_train{SYN}.npz"); Xs = torch.from_numpy(Xs)
base = C.load_model(f"models/crnn{BASE}.pt"); SIZE = base.size
Xr = np.stack([C.preprocess(i, SIZE) for i in imgs]); Lr = [crnn_data.encode(t) for t in truth]
Xr = torch.from_numpy(Xr)
ctc = torch.nn.CTCLoss(blank=C.BLANK, zero_infinity=True)

def predict(m, X):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 64): out += C.greedy_decode(m(C.normalize(X[i:i+64].to(dev))))
    return out

def finetune(train_idx, seed=0):
    torch.manual_seed(seed); g = np.random.default_rng(seed)
    m = C.load_model(f"models/crnn{BASE}.pt").to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    snaps = {}
    for step in range(1, STEPS + 1):
        m.train(); lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * step / STEPS))
        for pg in opt.param_groups: pg["lr"] = lr
        ri = g.choice(train_idx, BATCH // 2); si = g.choice(len(Xs), BATCH // 2, replace=False)
        x = torch.cat([Xr[ri], Xs[si]]).to(dev); tg = [Lr[i] for i in ri] + [Ls[i] for i in si]
        x = C.augment(C.normalize(x))
        lp = F.log_softmax(m(x).float(), -1).permute(1, 0, 2).cpu()
        loss = ctc(lp, torch.tensor([k for t in tg for k in t], dtype=torch.long), torch.full((len(tg),), lp.shape[0], dtype=torch.long),
                   torch.tensor([len(t) for t in tg], dtype=torch.long))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if step in CK: snaps[step] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    return m, snaps

if MODE == "final":
    t0 = time.time(); m, _ = finetune(np.arange(N))
    torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "size": SIZE, "arch": base.arch}, f"models/crnn_ft_{BASE}.pt")
    print(f"fine-tuned on all {N} real plates -> models/crnn_ft_{BASE}.pt ({time.time()-t0:.0f}s)"); sys.exit()

pred0 = predict(base.to(dev), Xr); pred = {s: [None] * N for s in CK}
if MODE == "holdnew":      # memorisation check: train on everything except the fresh Nisha plates, then score them
    te = np.array([i for i in range(N) if group[i] == "new"]); tr = np.array([i for i in range(N) if group[i] != "new"])
    m, snaps = finetune(tr, seed=7)
    print(f"trained on {len(tr)} plates, held out {len(te)} fresh plates | v4 baseline: held-out {sum(pred0[i]==truth[i] for i in te)}/{len(te)}, training plates {sum(pred0[i]==truth[i] for i in tr)}/{len(tr)}")
    for st, sd in snaps.items():
        mm = C.CRNN(size=SIZE, arch=base.arch).to(dev); mm.load_state_dict(sd); P = predict(mm, Xr)
        print(f"after {st:4d} steps: held-out {sum(P[i]==truth[i] for i in te)}/{len(te)} | on the plates it trained on {sum(P[i]==truth[i] for i in tr)}/{len(tr)}")
    sys.exit()
for k in range(K):
    t0 = time.time(); te = np.flatnonzero(fold == k); tr = np.flatnonzero(fold != k)
    m, snaps = finetune(tr, seed=k)
    for s, sd in snaps.items():
        mm = C.CRNN(size=SIZE, arch=base.arch).to(dev); mm.load_state_dict(sd)
        for i, p in zip(te, predict(mm, Xr[te])): pred[s][i] = p
    print(f"fold {k}: {len(te)} held-out plates, trained on {len(tr)} | baseline {sum(pred0[i]==truth[i] for i in te)} -> "
          + " / ".join(f"{s} steps {sum(pred[s][i]==truth[i] for i in te)}" for s in CK) + f" | {time.time()-t0:.0f}s", flush=True)

def lcs(a, b):
    d = [[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1): d[i][j] = d[i-1][j-1]+1 if x == y else max(d[i-1][j], d[i][j-1])
    return d[-1][-1]
def summ(P, ix):
    ok = sum(P[i] == truth[i] for i in ix); n = sum(len([c for x in truth[i] for c in x]) for i in ix)
    ch = sum(lcs([c for x in truth[i] for c in x], [c for x in P[i] for c in x]) for i in ix); return ok, len(ix), ch / n
res = {}
for name, P in [("v4 (no fine-tune)", pred0)] + [(f"fine-tuned, {s} steps", pred[s]) for s in CK]:
    res[name] = {g: summ(P, [i for i in range(N) if g is None or (DIGF[i] if g == "digit-first" else (not DIGF[i]) if g == "zone-letter" else group[i] == g)]) for g in (None, "digit-first", "zone-letter")}
    a = res[name]; print(f"{name:26s} ALL {a[None][0]}/{a[None][1]} ({a[None][0]/a[None][1]:.0%}, chars {a[None][2]:.0%}) | digit-first {a['digit-first'][0]}/{a['digit-first'][1]} | zone-letter {a['zone-letter'][0]}/{a['zone-letter'][1]}")
j2 = lambda p: " ".join("".join(x) for x in p)
json.dump([dict(file=rows[i]["filename"], dir=("real_labeled", "real_labeled2", "real_labeled3")[0 if i < N1 else 1 if i < N1 + N2 else 2], group=group[i],
                label=j2(truth[i]), v6_baseline=j2(pred0[i]), cv_reading=j2(pred[1000][i]), fold=int(fold[i]), correct=pred[1000][i] == truth[i]) for i in range(N)],
          open(f"reports/results/finetune_cv_{BASE}_plates.json", "w"), ensure_ascii=False, indent=1)
json.dump({k: {str(g): v for g, v in d.items()} for k, d in res.items()}, open(f"reports/results/finetune_cv_{BASE}.json", "w"), indent=1)
