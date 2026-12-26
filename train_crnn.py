"""Train the CRNN-CTC plate reader on synthetic plates (training characters only).

usage: python crnn_data.py N [v2] ; python train_crnn.py N_TRAIN EPOCHS [v2]
Validation = synthetic plates built from VALIDATION characters (never seen in training).
Your real plates are not used here.
"""
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
import torch.nn.functional as F

import crnn as C

N_TRAIN = int(sys.argv[1]); EPOCHS = int(sys.argv[2]); TAG = sys.argv[3] if len(sys.argv) > 3 else ""
DATA = os.environ.get("DATA_TAG", TAG); ARCH = os.environ.get("ARCH", "lstm")   # e.g. DATA_TAG=v6 ARCH=transformer ... v6tf
BATCH = 64
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)

t0 = time.time()
import crnn_data
Xtr, Ltr = crnn_data.load(f"data/processed/crnn_train{DATA}.npz"); Xtr, Ltr = Xtr[:N_TRAIN], Ltr[:N_TRAIN]
Xva, Lva = crnn_data.load(f"data/processed/crnn_val{DATA}.npz")
print(f"data loaded: {len(Xtr)} train / {len(Xva)} val plates | device {dev}", flush=True)

# validation truth as rows of characters
def rows_from_ids(ids):
    rows, cur = [], []
    for k in ids:
        if k == C.SEP:
            rows.append(cur); cur = []
        else:
            cur.append(C.CLASSES[k - 1])
    rows.append(cur)
    return rows
Tva = [rows_from_ids(l) for l in Lva]

model = C.CRNN(size=Xtr.shape[1:], arch=ARCH).to(dev)
print("parameters:", sum(p.numel() for p in model.parameters()))
steps = EPOCHS * (len(Xtr) // BATCH)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
ctc = torch.nn.CTCLoss(blank=C.BLANK, zero_infinity=True)
Xt = torch.from_numpy(Xtr)
best = 1e9; hist = []
for ep in range(1, EPOCHS + 1):
    model.train(); perm = torch.randperm(len(Xt)); tot = 0; nb = 0; t1 = time.time()
    for i in range(0, len(perm) - BATCH + 1, BATCH):
        idx = perm[i:i + BATCH]
        x = C.augment(C.normalize(Xt[idx].to(dev)))
        tg = [Ltr[j] for j in idx.tolist()]
        targets = torch.tensor([k for t in tg for k in t], dtype=torch.long)
        tlen = torch.tensor([len(t) for t in tg], dtype=torch.long)
        logits = model(x)                                         # (B, T, K)
        lp = F.log_softmax(logits.float(), -1).permute(1, 0, 2).cpu()
        ilen = torch.full((len(idx),), lp.shape[0], dtype=torch.long)
        loss = ctc(lp, targets, ilen, tlen)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step(); tot += loss.item(); nb += 1
    model.eval()
    with torch.no_grad():
        pred = []
        for i in range(0, len(Xva), 250):
            pred += C.greedy_decode(model(C.normalize(torch.from_numpy(Xva[i:i + 250]).to(dev))))
    m = C.score(pred, Tva); hist.append({"epoch": ep, "loss": tot / nb, **m})
    print(f"epoch {ep:2d}/{EPOCHS} loss {tot/nb:.3f} | val plate acc {m['plate_acc']:.1%} CER {m['CER']:.1%} "
          f"structure {m['right_structure']:.1%} | {time.time()-t1:.0f}s", flush=True)
    if m["CER"] < best:
        best = m["CER"]; torch.save({"state": model.state_dict(), "size": tuple(Xtr.shape[1:]), "arch": ARCH}, f"models/crnn{TAG}.pt")
json.dump(hist, open(f"reports/results/crnn_training{TAG}.json", "w"), indent=1)
print("best val CER", f"{best:.2%}", f"| saved models/crnn{TAG}.pt", flush=True)
