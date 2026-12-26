"""Synthetic number plates for DEVELOPING the plate reader (never the real test plates).

Plates are built from single-character images, then degraded to look like photos of
real plates: low resolution, blur, uneven light, rim and screws, a small province line,
dots between characters, perspective, noise and JPEG compression.

`split="val"` uses validation characters (the model never saw them) - use it to measure.
"""
import cv2
import numpy as np

import plate_utils as pu

CLASSES = pu.load_classes()
DIGITS = list(range(10))
LETTERS = list(range(10, len(CLASSES)))

SCHEMES = [  # (background RGB, text RGB)
    ((185, 25, 30), (245, 245, 245)),     # red, white text
    ((200, 70, 80), (250, 235, 235)),     # faded red/pink
    ((25, 25, 25), (240, 240, 240)),      # black, white text
    ((30, 115, 60), (245, 245, 245)),     # green, white text
    ((235, 200, 45), (20, 20, 20)),       # yellow, black text
    ((240, 240, 240), (25, 25, 25)),      # white, black text
    ((215, 120, 70), (245, 235, 225)),    # orange (tempo), light text
    ((120, 25, 40), (235, 225, 225)),     # dark red, light text
]

_data = {}


def _chars(split):
    if split not in _data:
        X, y = pu.load_split(split)
        _data[split] = (X, {c: np.flatnonzero(y == c) for c in range(len(CLASSES))})
    return _data[split]


def _alpha(c, rng, split):
    X, idx = _chars(split)
    img = X[rng.choice(idx[c])].astype(np.float32)
    lo, hi = np.percentile(img, 5), np.percentile(img, 95)
    return np.clip((img - lo) / max(hi - lo, 1.0), 0, 1)


def _clean(g):
    """glyph tile -> bright glyph on a clean background (no tile box), polarity fixed."""
    b = 3
    ring = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()]).mean()
    if g[b:-b, b:-b].mean() < ring:
        g = 1 - g; ring = 1 - ring
    g = np.clip((g - ring) / max(np.percentile(g, 98) - ring, 0.25), 0, 1) ** 0.7
    g[:b] = g[-b:] = 0; g[:, :b] = g[:, -b:] = 0
    return g


def _crop(g, thr=0.25):
    """crop to the glyph's bounding box so its natural width/height ratio is known (a thin १ stays thin)."""
    ys, xs = np.where(g > thr)
    if len(xs) < 8:
        return g
    return g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def make_plate(rng, two_rows=True, split="val", hard=True, new_fmt_prob=0.0, zone_bias=0.0, real_style=0.0, real_prior=0.0, natural=0.0, lot_new=0.0):
    """Returns (RGB uint8 image, true rows as lists of characters)."""
    letter = lambda: int(rng.choice(LETTERS))
    nat = bool(natural) and rng.random() < natural         # natural glyph widths (thin १ stays thin)
    p_dig = np.full(10, 1.0); p_dig[1] = 2.2 if nat else 1.0; p_dig /= p_dig.sum()
    digit = (lambda: int(rng.choice(DIGITS, p=p_dig))) if nat else (lambda: int(rng.choice(DIGITS)))
    BA = CLASSES.index("बा")
    rp = bool(real_prior) and rng.random() < real_prior
    lot = bool(lot_new) and rng.random() < lot_new          # newer Bagmati format: 3 lot digits + category letter, e.g. ०२६प ७७९२
    if lot:
        d2p = np.array([.25, .05, .30, .15, .15, .025, .025, .02, .02, .01]); d2p /= d2p.sum()
        lots = [0 if rng.random() < 0.85 else digit(), int(rng.choice(DIGITS, p=d2p)), digit()]
        el = rng.random()
        end = CLASSES.index("प") if el < 0.4 else CLASSES.index("च") if el < 0.7 else CLASSES.index("ज") if el < 0.85 else letter()
        top = lots + [end]
    elif rp:                                                # zone letter / digits / end letter like real Bagmati plates
        zl = rng.random()
        first = {True: CLASSES.index("ना")}.get(zl < 0.35) or (BA if zl < 0.6 else
                  CLASSES.index(str(rng.choice(["ग", "लु", "को", "ग", "प्र", "सि", "डी", "ज", "ख", "म"]))) if zl < 0.82 else letter())
        el = rng.random()
        end = CLASSES.index("प") if el < 0.45 else int(rng.choice([CLASSES.index(c) for c in ["च", "ख", "ज", "ह", "ब", "त", "को"]])) if el < 0.8 else letter()
        top = [first] + [digit() for _ in range(2 if rng.random() < 0.55 else 1)] + [end]
    elif new_fmt_prob and rng.random() < new_fmt_prob:     # newer plates: 3 digits + letter, e.g. ०२७च / ८७५४
        top = [digit() for _ in range(3)] + [letter()]
    else:                                                 # older plates: zone letter + 1-2 digits + letter, e.g. बा१८च
        first = BA if (zone_bias and rng.random() < zone_bias) else letter()
        top = [first] + [digit() for _ in range(rng.integers(1, 3))] + [letter()]
    n_bot = int(rng.choice([3, 4, 4, 4])) if (new_fmt_prob or zone_bias) else 4   # some older plates have 3 digits
    bottom = [digit() for _ in range(n_bot)]
    rows = [top, bottom] if two_rows else [top + bottom]

    ch = 64
    # real_style: like real Nepali plates - a SMALL thin top row (zone code) over BIG bold digits
    rs = bool(real_style) and rng.random() < real_style and len(rows) == 2
    rscale = [float(rng.uniform(0.45, 0.85)), 1.0] if rs else [1.0] * len(rows)
    bold = rs and rng.random() < 0.6
    gap = int(rng.integers(5, 14))
    margin = int(rng.integers(18, 34))
    row_gap = int(rng.integers(10, 22))
    if nat:
        pre = [[_crop(_clean(_alpha(c, rng, split))) for c in r] for r in rows]
        widths = [[int(np.clip(ch * rscale[i] * (1.15 if (rs and i == 1) else 1) * p.shape[1] / p.shape[0]
                               * rng.uniform(0.95, 1.2), 10, 80)) for p in pr] for i, pr in enumerate(pre)]
    else:
        widths = [[int(rng.integers(38, 60) * rscale[i] * (1.15 if (rs and i == 1) else 1)) for _ in r]
                  for i, r in enumerate(rows)]
    dots = hard and rng.random() < 0.4               # '.' between letters/digits
    prov = hard and rng.random() < 0.55              # small province line on top
    prov_h = int(rng.integers(20, 28)) if prov else 0
    gaps = [max(2, int(gap * (rscale[i] ** 0.5))) for i in range(len(rows))]
    row_w = [sum(w) + gaps[i] * (len(w) - 1) for i, w in enumerate(widths)]
    W = max(row_w) + 2 * margin
    H = int(sum(ch * k for k in rscale)) + (len(rows) - 1) * row_gap + 2 * margin + prov_h
    alpha = np.zeros((H, W), np.float32)

    y = margin + prov_h
    for ri, (r, ws, rw) in enumerate(zip(rows, widths, row_w)):
        x = margin + (max(row_w) - rw) // 2
        rch = int(ch * rscale[ri]); gp = gaps[ri]
        for k, (c, w) in enumerate(zip(r, ws)):
            hh = rch + (int(rng.integers(-4, 5)) if hard else 0)
            if nat:
                g = pre[ri][k]
            else:
                g = _alpha(c, rng, split)
                if rs:                               # glyph on a clean background, no tile box
                    g = _clean(g)
            gl = cv2.resize(g, (w, hh))
            if bold and gl.mean() < 0.3:
                gl = cv2.dilate(gl, np.ones((3, 3), np.uint8))
            alpha[y:y + hh, x:x + w] = np.maximum(alpha[y:y + hh, x:x + w], gl[:alpha.shape[0] - y]) if rs else gl[:alpha.shape[0] - y]
            x += w + gp
            if rp and ri == 0 and k == 0 and len(rows) == 2 and rng.random() < 0.7:     # "ना." dot after the zone letter
                cv2.circle(alpha, (x - gp // 2, y + rch - 5), max(2, int(3 * rscale[ri])), 1.0, -1)
            elif dots and k < len(r) - 1 and rng.random() < 0.5:
                cv2.circle(alpha, (x - gp // 2, y + rch - 6), max(2, int(3 * rscale[ri])), 1.0, -1)
        y += rch + row_gap

    if prov and rp and rng.random() < 0.6:    # province line written with real small glyphs (e.g. "प्रदेश ३-०२")
        n_g = int(rng.integers(4, 8)); gw = int(rng.integers(12, 20)); ph = prov_h - 6
        px = (W - n_g * (gw + 3)) // 2; y0 = 10 + margin // 3
        for kk in range(n_g):
            gimg = _alpha(int(rng.integers(len(CLASSES))), rng, split)
            ring = np.concatenate([gimg[:3].ravel(), gimg[-3:].ravel(), gimg[:, :3].ravel(), gimg[:, -3:].ravel()]).mean()
            if gimg[3:-3, 3:-3].mean() < ring: gimg = 1 - gimg; ring = 1 - ring
            gimg = np.clip((gimg - ring) / max(np.percentile(gimg, 98) - ring, 0.25), 0, 1) ** 0.7
            xs = px + kk * (gw + 3)
            if 0 <= xs and xs + gw <= W and y0 + ph <= H:
                alpha[y0:y0 + ph, xs:xs + gw] = np.maximum(alpha[y0:y0 + ph, xs:xs + gw], cv2.resize(gimg, (gw, ph)))
    elif prov:    # small text-like strokes: wide, short, centred
        pw = int(rng.integers(int(0.35 * W), int(0.6 * W)))
        px = (W - pw) // 2
        for k in range(int(rng.integers(5, 9))):
            sx = px + k * pw // 8
            cv2.rectangle(alpha, (sx, 10 + margin // 3), (sx + pw // 11, 10 + margin // 3 + prov_h - 8), 0.9, -1)
        cv2.line(alpha, (px, 10 + margin // 3 + 3), (px + pw, 10 + margin // 3 + 3), 1.0, 2)

    m = 6
    # rim: thin or thick, sometimes absent
    if not hard or rng.random() < 0.85:
        t = int(rng.integers(2, 5)) if hard else 3
        m = int(rng.integers(4, 9)) if hard else 6
        cv2.rectangle(alpha, (m, m), (W - m - 1, H - m - 1), 1.0, t)

    bg, fg = SCHEMES[rng.integers(len(SCHEMES))]
    bg = np.array(bg, np.float32); fg = np.array(fg, np.float32)
    a = alpha[..., None]
    rgb = bg * (1 - a) + fg * a

    if hard:
        for _ in range(2):     # screws
            if rng.random() < 0.7:
                sx = int(rng.choice([m + 10, W - m - 10]))
                cv2.circle(rgb, (sx, int(rng.integers(8, 20))), 4, (200, 200, 200), -1)
        # uneven light: gradient + soft shadow band
        gx = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(0.85, 1.15), W, dtype=np.float32)[None, :, None]
        gy = np.linspace(rng.uniform(0.8, 1.05), rng.uniform(0.85, 1.1), H, dtype=np.float32)[:, None, None]
        rgb = rgb * gx * gy
        if rng.random() < 0.35:
            y0 = int(rng.integers(0, H)); rgb[y0:y0 + int(rng.integers(H // 6, H // 3))] *= rng.uniform(0.55, 0.85)
        # perspective
        j = 0.06 * min(W, H)
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
        rgb = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (W, H),
                                  borderMode=cv2.BORDER_REPLICATE)
    rgb += rng.normal(0, 8 if not hard else rng.uniform(6, 16), rgb.shape)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    ang = float(rng.uniform(-3, 3) if not hard else rng.uniform(-6, 6))
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    rgb = cv2.warpAffine(rgb, M, (W, H), borderMode=cv2.BORDER_REPLICATE)

    if hard:   # low resolution + blur + JPEG, like a small crop from a video frame
        tw = int(rng.integers(110, 330)); th = max(24, int(H * tw / W))
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = cv2.GaussianBlur(rgb, (0, 0), float(rng.uniform(0.3, 1.4)))
        ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 85))])
        rgb = cv2.imdecode(enc, 1)[..., ::-1].copy()
    else:
        rgb = cv2.GaussianBlur(rgb, (0, 0), float(rng.uniform(0.3, 1.2)))
    return rgb, [[CLASSES[c] for c in r] for r in rows]


def make_set(n, seed, split="val", hard=True):
    rng = np.random.default_rng(seed)
    return [make_plate(rng, two_rows=(i % 3 != 0), split=split, hard=hard) for i in range(n)]
