"""Whole-plate CNN with one output head per character slot (no LSTM, no CTC, no segmentation).

   plate image (80 x 240, grayscale)
        -> CNN: height 80 -> 5, width 240 -> 15 (spatial layout is kept)
        -> flatten -> one fully connected layer
        -> SLOTS separate classifiers: slot k answers "which symbol is the k-th symbol of the plate text?"
           (a character, the ROW SEPARATOR, or EMPTY when the text is shorter than the slot count)

The text is the same symbol sequence the CRNN uses (rows separated by one separator symbol), padded with EMPTY
to SLOTS symbols. Training = cross-entropy on every slot, so unlike CTC the network must learn a fixed
position -> symbol map by itself.
"""
import numpy as np
import torch
import torch.nn as nn

import crnn as C                        # reuse preprocessing, normalisation, augmentation, row rules
from crnn_data import SEP, IMG_H, IMG_W

SLOTS = 10
EMPTY = 0
N_CLS = len(C.CLASSES) + 2              # empty + 34 characters + separator


class PlateCNN(nn.Module):
    def __init__(self, size=(80, 240)):
        super().__init__()
        self.size = tuple(size)
        self.cnn = nn.Sequential(
            C.conv_bn(1, 32), nn.MaxPool2d(2),            # 40 x 120
            C.conv_bn(32, 64), nn.MaxPool2d(2),           # 20 x 60
            C.conv_bn(64, 128), C.conv_bn(128, 128), nn.MaxPool2d(2),    # 10 x 30
            C.conv_bn(128, 192), C.conv_bn(192, 192), nn.MaxPool2d(2),   # 5 x 15
            C.conv_bn(192, 256),
        )
        flat = 256 * (size[0] // 16) * (size[1] // 16)
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(flat, 512), nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.heads = nn.Linear(512, SLOTS * N_CLS)       # SLOTS independent classifiers

    def forward(self, x):                                # (B, 1, H, W) -> (B, SLOTS, N_CLS)
        return self.heads(self.fc(self.cnn(x))).view(-1, SLOTS, N_CLS)


def pad_ids(ids):
    """symbol ids of one plate -> exactly SLOTS ids (padded with EMPTY)."""
    assert len(ids) <= SLOTS, f"plate text longer than {SLOTS} symbols: {ids}"
    return list(ids) + [EMPTY] * (SLOTS - len(ids))


def decode(logits):
    """(B, SLOTS, N_CLS) -> list of rows-of-characters per plate (EMPTY slots are skipped, SEP starts a new row)."""
    best = logits.argmax(-1).cpu().numpy()
    out = []
    for seq in best:
        rows, cur = [], []
        for k in seq:
            if k == EMPTY:
                continue
            if k == SEP:
                rows.append(cur); cur = []
            else:
                cur.append(C.CLASSES[k - 1])
        rows.append(cur)
        out.append([r for r in rows if r])
    return out


@torch.no_grad()
def read_plates(model, imgs, device="cpu", batch=128, fix=True):
    model.eval()
    X = np.stack([C.preprocess(i, model.size) for i in imgs])
    res = []
    for i in range(0, len(X), batch):
        res += decode(model(C.normalize(torch.from_numpy(X[i:i + batch]).to(device))))
    return [C.fix_rows(r) for r in res] if fix else res


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = PlateCNN(size=ck["size"]); m.load_state_dict(ck["state"])
    return m.to(device).eval()
