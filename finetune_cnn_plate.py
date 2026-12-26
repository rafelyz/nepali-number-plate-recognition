"""Fine-tune the whole-plate multi-head CNN on the 164 real plates, scored with the SAME 5 folds as the CRNN.

  python finetune_cnn_plate.py cv      5-fold CV (look-alike groups stay in one fold) -> reports/results/finetune_cnn_plate*.json
  python finetune_cnn_plate.py final   fine-tune on all 164 plates -> models/cnnplate_ft.pt

Recipe fixed in advance and identical to the CRNN's: 1000 steps, lr 3e-4 -> 3e-5 (cosine), every batch 32 real + 32 synthetic plates.
The preregistered result is the 1000-step one.
"""
import csv, json, math, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
import crnn as C, crnn_data, cnn_plate as P, plate_utils as pu

MODE = sys.argv[1]
K, STEPS, BATCH, CK = 5, 1000, 64, (250, 500, 1000)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
CL = pu.load_classes()
FOLDS = json.load(open("reports/results/folds_164.json"))
rows, imgs, dirs = [], [], []
for d in ("real_labeled", "real_labeled2", "real_labeled3"):
    for r in csv.DictReader(open(f"data/{d}/labels.csv", encoding="utf-8-sig")):
        rows.append(r); dirs.append(d); imgs.append(pu.load_image(f"data/{d}/{r['filename']}"))
N = len(rows); assert N == 164, N
truth = [[pu.tokenize(p, CL) for p in r["text"].split()] for r in rows]
fold = np.array([FOLDS[r["filename"]] for r in rows])
Xs, Ls = crnn_data.load("data/processed/crnn_trainv6.npz"); Xs = torch.from_numpy(Xs); Ys = torch.tensor([P.pad_ids(l) for l in Ls])
SIZE = (80, 240)
Xr = torch.from_numpy(np.stack([C.preprocess(i, SIZE) for i in imgs]))
Yr = torch.tensor([P.pad_ids(crnn_data.encode(t)) for t in truth])
base_ck = torch.load("models/cnnplate.pt", map_location="cpu")


def new_model():
    m = P.PlateCNN(size=SIZE); m.load_state_dict(base_ck["state"]); return m.to(dev)


def predict(m, X, fix=True):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 64): out += P.decode(m(C.normalize(X[i:i + 64].to(dev))))
    return [C.fix_rows(r) for r in out] if fix else out


def finetune(train_idx, seed=0):
    torch.manual_seed(seed); g = np.random.default_rng(seed)
    m = new_model(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4); snaps = {}
    for step in range(1, STEPS + 1):
        m.train(); lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * step / STEPS))
        for pg in opt.param_groups: pg["lr"] = lr
        ri = g.choice(train_idx, BATCH // 2); si = g.choice(len(Xs), BATCH // 2, replace=False)
        x = C.augment(C.normalize(torch.cat([Xr[ri], Xs[si]]).to(dev))); y = torch.cat([Yr[ri], Ys[si]]).to(dev)
        loss = F.cross_entropy(m(x).reshape(-1, P.N_CLS), y.reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if step in CK: snaps[step] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    return m, snaps


if MODE == "final":
    t0 = time.time(); m, _ = finetune(np.arange(N))
    torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "size": SIZE}, "models/cnnplate_ft.pt")
    print(f"fine-tuned on all {N} plates -> models/cnnplate_ft.pt ({time.time()-t0:.0f}s)"); sys.exit()

DIG = [t[0][0][0] in "०१२३४५६७८९" for t in truth]
pred0 = predict(new_model(), Xr); pred = {s: [None] * N for s in CK}
for k in range(K):
    t0 = time.time(); te = np.flatnonzero(fold == k); tr = np.flatnonzero(fold != k)
    m, snaps = finetune(tr, seed=k)
    for s, sd in snaps.items():
        mm = new_model(); mm.load_state_dict(sd)
        for i, p in zip(te, predict(mm, Xr[te])): pred[s][i] = p
    print(f"fold {k}: {len(te)} held-out | baseline {sum(pred0[i]==truth[i] for i in te)} -> "
          + " / ".join(f"{s} steps {sum(pred[s][i]==truth[i] for i in te)}" for s in CK) + f" | {time.time()-t0:.0f}s", flush=True)
tot = lambda p, idx=None: sum(p[i] == truth[i] for i in (range(N) if idx is None else idx))
dig = [i for i in range(N) if DIG[i]]; zone = [i for i in range(N) if not DIG[i]]
print(f"\npre-trained only   ALL {tot(pred0)}/{N} ({tot(pred0)/N:.0%}) | digit-first {tot(pred0, dig)}/{len(dig)} | zone-letter {tot(pred0, zone)}/{len(zone)}")
for s in CK:
    print(f"fine-tuned, {s:4d} steps ALL {tot(pred[s])}/{N} ({tot(pred[s])/N:.1%}) | digit-first {tot(pred[s], dig)}/{len(dig)} | zone-letter {tot(pred[s], zone)}/{len(zone)}")
text = lambda rr: " ".join("".join(r) for r in rr)
json.dump([dict(file=rows[i]["filename"], dir=dirs[i], label=rows[i]["text"], baseline=text(pred0[i]), cv_reading=text(pred[1000][i]),
                fold=int(fold[i]), correct=bool(pred[1000][i] == truth[i])) for i in range(N)],
          open("reports/results/finetune_cnn_plate_plates.json", "w"), ensure_ascii=False, indent=1)
json.dump({"plates": N, "preregistered_steps": 1000, "pretrained": tot(pred0), **{f"steps_{s}": tot(pred[s]) for s in CK},
           "digit_first_1000": [tot(pred[1000], dig), len(dig)], "zone_letter_1000": [tot(pred[1000], zone), len(zone)]},
          open("reports/results/finetune_cnn_plate.json", "w"), indent=1)
