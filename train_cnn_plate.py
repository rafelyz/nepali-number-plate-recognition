"""Pre-train the whole-plate multi-head CNN on the synthetic v6 plates.

usage: python train_cnn_plate.py N_TRAIN EPOCHS [DATA_TAG=v6]  ->  models/cnnplate.pt, reports/results/cnnplate_training.json
"""
import json, os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, torch, torch.nn.functional as F
import crnn as C, crnn_data, cnn_plate as P

N_TRAIN = int(sys.argv[1]); EPOCHS = int(sys.argv[2]); TAG = sys.argv[3] if len(sys.argv) > 3 else "v6"
BATCH = 64
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
Xtr, Ltr = crnn_data.load(f"data/processed/crnn_train{TAG}.npz"); Xtr, Ltr = Xtr[:N_TRAIN], Ltr[:N_TRAIN]
Xva, Lva = crnn_data.load(f"data/processed/crnn_val{TAG}.npz")
Ytr = torch.tensor([P.pad_ids(l) for l in Ltr]); Yva = torch.tensor([P.pad_ids(l) for l in Lva])
print(f"{len(Xtr)} train / {len(Xva)} val plates | device {dev}", flush=True)

model = P.PlateCNN(size=Xtr.shape[1:]).to(dev)
print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)
steps = EPOCHS * (len(Xtr) // BATCH)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
Xt = torch.from_numpy(Xtr); hist = []; best = -1
for ep in range(1, EPOCHS + 1):
    model.train(); perm = torch.randperm(len(Xt)); tot = nb = 0; t1 = time.time()
    for i in range(0, len(perm) - BATCH + 1, BATCH):
        idx = perm[i:i + BATCH]
        x = C.augment(C.normalize(Xt[idx].to(dev))); y = Ytr[idx].to(dev)
        loss = F.cross_entropy(model(x).reshape(-1, P.N_CLS), y.reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step(); tot += loss.item(); nb += 1
    model.eval(); ok = slot = 0
    with torch.no_grad():
        for i in range(0, len(Xva), 250):
            pr = model(C.normalize(torch.from_numpy(Xva[i:i + 250]).to(dev))).argmax(-1).cpu()
            yy = Yva[i:i + 250]; ok += (pr == yy).all(1).sum().item(); slot += (pr == yy).float().mean(1).sum().item()
    acc = ok / len(Xva); hist.append({"epoch": ep, "loss": tot / nb, "plate_acc": acc, "slot_acc": slot / len(Xva)})
    print(f"epoch {ep:2d}/{EPOCHS} loss {tot/nb:.3f} | val whole plate {acc:.1%} | slot acc {slot/len(Xva):.1%} | {time.time()-t1:.0f}s", flush=True)
    if acc > best:
        best = acc; torch.save({"state": model.state_dict(), "size": tuple(Xtr.shape[1:])}, "models/cnnplate.pt")
json.dump(hist, open("reports/results/cnnplate_training.json", "w"), indent=1)
print(f"best val whole-plate {best:.2%} | saved models/cnnplate.pt", flush=True)
