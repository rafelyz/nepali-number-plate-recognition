"""CRNN + CTC plate reader: reads a whole plate image directly, with no character segmentation.

   plate image (64 x 192, grayscale)
        -> CNN: strong feature maps, height shrunk to 4, width kept at 48
        -> the 4 x 48 feature map is read row by row (top rows first) as ONE sequence of 192 steps
        -> bidirectional LSTM
        -> a class score per step: 34 characters + a ROW SEPARATOR + the CTC blank
        -> CTC decoding collapses the 192 steps into the text, e.g. "बा२च ४५६७"

Trained on synthetic plates built from the training characters. No bounding boxes are
needed: CTC learns where the characters are by itself.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import plate_utils as pu

CLASSES = pu.load_classes()
BLANK = 0
N_OUT = len(CLASSES) + 2               # blank + characters + separator


# ----------------------------------------------------------------------------- data
from crnn_data import preprocess, encode, IMG_H, IMG_W, SEP  # noqa: E402  (no torch inside, safe to fork)


# --------------------------------------------------------------------------- model
def conv_bn(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    def __init__(self, hidden=128, size=(IMG_H, IMG_W), arch="lstm"):
        """arch="lstm": BiLSTM sequence model (the CRNN). arch="transformer": the same CNN, then
        a Transformer encoder (self-attention + learned positions) instead of the LSTM."""
        super().__init__()
        self.size = tuple(size); self.arch = arch
        self.cnn = nn.Sequential(
            conv_bn(1, 32), nn.MaxPool2d(2, 2),                       # 32 x 96
            conv_bn(32, 64), nn.MaxPool2d(2, 2),                      # 16 x 48
            conv_bn(64, 128), conv_bn(128, 128), nn.MaxPool2d((2, 1), (2, 1)),   # 8 x 48
            conv_bn(128, 192), conv_bn(192, 192), nn.MaxPool2d((2, 1), (2, 1)),  # 4 x 48
        )
        if arch == "transformer":
            steps = (size[0] // 16) * (size[1] // 4)           # 4-5 rows x 48-60 columns
            self.pos = nn.Parameter(torch.zeros(1, steps, 192)); nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(192, 4, 512, dropout=0.1, batch_first=True, norm_first=True)
            self.rnn = nn.TransformerEncoder(layer, num_layers=3)
            self.norm = nn.LayerNorm(192); self.fc = nn.Linear(192, N_OUT)
        else:
            self.rnn = nn.LSTM(192, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            self.fc = nn.Linear(2 * hidden, N_OUT)

    def forward(self, x):                       # x: (B, 1, 64, 192) in [0, 1]
        f = self.cnn(x)                         # (B, 192, 4, 48)
        B, C, H, W = f.shape
        seq = f.permute(0, 2, 3, 1).reshape(B, H * W, C)   # row-major: top rows first
        if self.arch == "transformer":
            return self.fc(self.norm(self.rnn(seq + self.pos)))
        out, _ = self.rnn(seq)
        return self.fc(out)                     # (B, 192, N_OUT)


def normalize(xb):
    """uint8 batch (B, H, W) tensor -> float (B, 1, H, W), each image scaled to mean 0 / std 1."""
    x = xb.float().unsqueeze(1) / 255.0
    m = x.mean(dim=(2, 3), keepdim=True); s = x.std(dim=(2, 3), keepdim=True)
    return (x - m) / (s + 1e-4)


def augment(x):
    """GPU batch augmentation on float images (B, 1, H, W): affine + brightness/contrast + noise + blur."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) - 0.5) * 2 * np.deg2rad(4)
    sc = 1 + (torch.rand(B, device=dev) - 0.5) * 0.2
    tx = (torch.rand(B, device=dev) - 0.5) * 0.12
    ty = (torch.rand(B, device=dev) - 0.5) * 0.12
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin * x.shape[2] / x.shape[3], tx], 1),
                         torch.stack([sin * x.shape[3] / x.shape[2], cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = x * (1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.5) + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.5
    x = x + torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * 0.15)
    blur = torch.rand(B, device=dev) < 0.3
    if blur.any():
        k = torch.tensor([1., 2., 1.], device=dev); k = (k[:, None] * k[None]) / 16
        xb = F.conv2d(F.pad(x[blur], (1, 1, 1, 1), mode="replicate"), k[None, None])
        x = x.clone(); x[blur] = xb
    return x


# ------------------------------------------------------------------------ decoding
def greedy_decode(logits):
    """(B, T, N_OUT) -> list of rows-of-characters per image (CTC collapse, separator = new row)."""
    best = logits.argmax(-1).cpu().numpy()
    out = []
    for seq in best:
        rows, cur, prev = [], [], BLANK
        for k in seq:
            if k != prev and k != BLANK:
                if k == SEP:
                    rows.append(cur); cur = []
                else:
                    cur.append(CLASSES[k - 1])
            prev = k
        rows.append(cur)
        out.append([r for r in rows if r])
    return out


DIGITS = set("०१२३४५६७८९")


def fix_rows(rows):
    """Row-structure rules applied after decoding (rows = list of lists of characters).

    1. A plate has at most two rows we want. If the model reads three or more, the extra
       top row is the province line (same size as the number on some plates), so only the
       last two rows are kept.
    2. A second row of one or two digits is not a real row: no plate puts so few digits on
       its own line, so it is the same line and the rows are merged.
    """
    rows = [list(r) for r in rows if r]
    if len(rows) > 2:
        rows = rows[-2:]
    if len(rows) == 2 and len(rows[1]) <= 2 and all(c in DIGITS for c in rows[1]):
        rows = [rows[0] + rows[1]]
    return rows


@torch.no_grad()
def read_plates(model, imgs, device="cpu", batch=128, fix=True):
    """list of plate images (any size, RGB/gray) -> list of rows of characters.
    fix=True applies the row rules in fix_rows."""
    model.eval()
    X = np.stack([preprocess(i, getattr(model, 'size', None)) for i in imgs])
    res = []
    for i in range(0, len(X), batch):
        xb = normalize(torch.from_numpy(X[i:i + batch]).to(device))
        res += greedy_decode(model(xb))
    return [fix_rows(r) for r in res] if fix else res


def score(pred_rows, true_rows):
    """exact-plate accuracy, character error rate, and share with the right row structure."""
    n = len(true_rows); exact = ce = cn = struct = 0
    for p, t in zip(pred_rows, true_rows):
        exact += p == t
        struct += [len(r) for r in p] == [len(r) for r in t]
        fp, ft = [c for r in p for c in r], [c for r in t for c in r]
        ce += pu.edit_distance(fp, ft); cn += len(ft)
    return {"plate_acc": exact / n, "CER": ce / cn, "right_structure": struct / n}


def load_model(path, device="cpu"):
    """load a CRNN checkpoint: a plain state_dict (v1-v3, 64x192) or {"state", "size"} (v4+)."""
    ck = torch.load(path, map_location=device)
    if "state" in ck:
        m = CRNN(size=ck["size"], arch=ck.get("arch", "lstm")); m.load_state_dict(ck["state"])
    else:
        m = CRNN(); m.load_state_dict(ck)
    return m.to(device).eval()
