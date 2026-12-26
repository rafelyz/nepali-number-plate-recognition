"""Improved plate segmentation (developed on synthetic plates only).

Changes against plate_utils.segment_plate:
  1. rim removal      : long thin horizontal/vertical lines (plate frame) are erased, so
                        characters touching the frame are no longer lost with it
  2. blob splitting   : blobs much wider than a typical character are cut at the
                        weakest column of their vertical projection (touching characters)
  3. small-row drop   : a row whose characters are clearly smaller than the main rows
                        (province line, small print) is removed
  4. neighbour rule   : characters must have a similar height to their row
"""
import cv2
import numpy as np

import plate_utils as pu


def remove_rim(binary, fw=0.7, fh=0.85):
    H, W = binary.shape
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(fw * W)), 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(fh * H))))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kh) | cv2.morphologyEx(binary, cv2.MORPH_OPEN, kv)
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    out = binary.copy()
    out[lines > 0] = 0
    return out


def _components(binary, min_area_frac=0.0004):
    H, W = binary.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_frac * H * W:
            continue
        if w > 0.45 * W or h > 0.95 * H:
            continue
        blobs.append([int(x), int(y), int(w), int(h)])
    return blobs


def _split_wide(binary, boxes, ref_w, ref_h):
    """Cut blobs that are too wide to be one character at the weakest column."""
    out = []
    for x, y, w, h in boxes:
        if w <= 1.45 * ref_w:
            out.append([x, y, w, h]); continue
        n_parts = int(round(w / ref_w))
        if n_parts < 2:
            out.append([x, y, w, h]); continue
        prof = binary[y:y + h, x:x + w].sum(axis=0).astype(np.float32) / 255.0
        prof = np.convolve(prof, np.ones(3) / 3, mode="same")
        cuts, last = [], 0
        for k in range(1, n_parts):
            centre = int(round(k * w / n_parts))
            lo, hi = max(last + int(0.4 * ref_w), centre - int(0.3 * ref_w)), min(w - 2, centre + int(0.3 * ref_w))
            if hi <= lo:
                continue
            cut = lo + int(np.argmin(prof[lo:hi]))
            cuts.append(cut); last = cut
        edges = [0] + cuts + [w]
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a >= 0.3 * ref_w:
                out.append([x + a, y, b - a, h])
    return out


def find_char_boxes_v2(binary, split=True):
    H, W = binary.shape
    blobs = _components(binary)
    if not blobs:
        return []
    heights = np.array([b[3] for b in blobs])
    ref_h = np.percentile(heights, 75)
    big = [b for b in blobs if b[3] >= 0.5 * ref_h]
    small = [b for b in blobs if b[3] < 0.5 * ref_h]

    def merge(a, b):
        x0, y0 = min(a[0], b[0]), min(a[1], b[1])
        x1 = max(a[0] + a[2], b[0] + b[2]); y1 = max(a[1] + a[3], b[1] + b[3])
        return [x0, y0, x1 - x0, y1 - y0]

    for s in small:        # vowel signs / dots belong to the character they touch horizontally
        best, best_d = None, None
        for k, b in enumerate(big):
            if pu._overlap_1d(s[0], s[0] + s[2], b[0], b[0] + b[2]) <= 0:
                continue
            if s[2] > 1.2 * b[2]:      # wider than the character: a text line, not a vowel sign
                continue
            v_gap = max(b[1] - (s[1] + s[3]), s[1] - (b[1] + b[3]), 0)
            if v_gap < 0.35 * ref_h and (best_d is None or v_gap < best_d):
                best, best_d = k, v_gap
        if best is not None:
            big[best] = merge(big[best], s)

    merged = True
    while merged:          # two big parts of one character stacked on each other
        merged = False
        for i in range(len(big)):
            for j in range(i + 1, len(big)):
                a, b = big[i], big[j]
                h_ov = pu._overlap_1d(a[0], a[0] + a[2], b[0], b[0] + b[2])
                v_gap = max(b[1] - (a[1] + a[3]), a[1] - (b[1] + b[3]), 0)
                if h_ov > 0.6 * min(a[2], b[2]) and v_gap < 0.08 * ref_h and \
                        pu._overlap_1d(a[1], a[1] + a[3], b[1], b[1] + b[3]) > 0:
                    big[i] = merge(a, b); del big[j]; merged = True
                    break
            if merged:
                break

    big = [b for b in big if b[3] >= 0.4 * ref_h]
    if not big:
        return []
    ref_w = float(np.median([b[2] for b in big if b[2] / b[3] <= 1.2] or [np.median([b[2] for b in big])]))
    if split:
        big = _split_wide(binary, big, ref_w, ref_h)
    out = []
    for x, y, w, h in big:
        if w / h > 3.0 or w / h < 0.10:
            continue
        if (x <= 2 or x + w >= W - 2) and w / h < 0.3:      # sliver of the frame at the plate edge
            continue
        out.append([x, y, w, h])
    return out


def drop_small_rows(rows, ratio=0.62):
    """Remove rows whose typical character height is far below the tallest row."""
    if len(rows) < 2:
        return rows
    med = [np.median([b[3] for b in r]) for r in rows]
    top = max(med)
    return [r for r, m in zip(rows, med) if m >= ratio * top]


def binarize_tophat(gray, k_frac=0.16):
    """Strokes brighter OR darker than their surroundings, whatever the plate colours.

    White/black top-hat removes slow changes (glare, shadow, plate edge) and keeps thin
    strokes; the polarity that gives more character-like boxes is chosen.
    """
    H, W = gray.shape
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k_frac * H) | 1,) * 2)
    best, best_n = None, -1
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        th = cv2.morphologyEx(g, op, k)
        _, b = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        boxes = find_char_boxes_v2(b, split=False)
        hs = [bx[3] for bx in boxes]
        # many boxes of similar height = text; penalise ragged height distributions
        n = len(boxes) * (1.0 if not hs else max(0.0, 1.0 - np.std(hs) / np.mean(hs)))
        if n > best_n:
            best, best_n = b, n
    return best


def segment_plate_v2(img, rim=False, split=False, small=True, tophat=False):
    gray = pu.resize_to_height(pu.to_gray(img))
    binary = binarize_tophat(gray) if tophat else pu.binarize_plate(gray)
    if rim:
        binary = remove_rim(binary)
    rows = pu.group_rows(find_char_boxes_v2(binary, split=split))
    if small:
        rows = drop_small_rows(rows)
    crops = [pu.crop_char(gray, b) for row in rows for b in row]
    crops = np.stack(crops) if crops else np.zeros((0, pu.IMG_SIZE, pu.IMG_SIZE), np.uint8)
    return {"gray": gray, "binary": binary, "rows": rows, "crops": crops}


# ------------------------------------------------------------------ deskew
def estimate_skew(binary, max_deg=20, step=1.0):
    """Angle (degrees) that makes the text rows most horizontal.

    Rotating by the right angle makes the row profile (sum of white pixels per image row)
    spiky: rows of characters and gaps between them.
    """
    small = cv2.resize(binary, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    best_a, best_s = 0.0, -1.0
    for a in np.arange(-max_deg, max_deg + 1e-6, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_LINEAR)
        p = r.sum(axis=1).astype(np.float64)
        s = float((p ** 2).sum())
        if s > best_s:
            best_a, best_s = float(a), s
    return best_a


def rotate(img, angle, border=0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE if border == 'rep' else cv2.BORDER_CONSTANT,
                          borderValue=0)


def segment_plate_v3(img, deskew=True, min_angle=1.5):
    gray = pu.resize_to_height(pu.to_gray(img))
    binary = pu.binarize_plate(gray)
    if deskew:
        a = estimate_skew(binary)
        if abs(a) >= min_angle:
            gray = rotate(gray, a, 'rep'); binary = rotate(binary, a)
            binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)[1]
    rows = pu.group_rows(find_char_boxes_v2(binary, split=False))
    rows = drop_small_rows(rows)
    crops = [pu.crop_char(gray, b) for row in rows for b in row]
    crops = np.stack(crops) if crops else np.zeros((0, pu.IMG_SIZE, pu.IMG_SIZE), np.uint8)
    return {"gray": gray, "binary": binary, "rows": rows, "crops": crops}


# ------------------------------------------------- hypothesis selection (v4)
def _odd(v):
    return int(v) | 1


def _bin_adapt(g, blk, C):
    gg = cv2.GaussianBlur(g, (3, 3), 0)
    outs = [cv2.adaptiveThreshold(gg, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, t, _odd(blk * g.shape[0]), C)
            for t in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV)]
    return cv2.morphologyEx(min(outs, key=lambda o: o.mean()), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _bin_tophat(g, k):
    gg = cv2.GaussianBlur(g, (3, 3), 0)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(k * g.shape[0]),) * 2)
    outs = []
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        _, b = cv2.threshold(cv2.morphologyEx(gg, op, ker), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        outs.append(b)
    return cv2.morphologyEx(min(outs, key=lambda o: o.mean()), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


BINARIZERS = [("otsu", pu.binarize_plate), ("adapt30", lambda g: _bin_adapt(g, 0.30, 6)),
              ("adapt45", lambda g: _bin_adapt(g, 0.45, 8)), ("tophat16", lambda g: _bin_tophat(g, 0.16)),
              ("tophat25", lambda g: _bin_tophat(g, 0.25)), ("tophat35", lambda g: _bin_tophat(g, 0.35))]


def plate_plausibility(rows):
    """How much does this segmentation look like a Nepali plate? (higher = better, max ~ 0)"""
    if not rows:
        return -100.0
    counts = [len(r) for r in rows]
    boxes = [b for r in rows for b in r]
    s = 0.0
    if len(rows) > 2:
        s -= 12 * (len(rows) - 2)
    if len(rows) == 2:                     # e.g. बा१८च / ४५६७ : 3-5 characters per row
        s -= sum(4 * max(0, 3 - c) + 4 * max(0, c - 5) for c in counts)
    else:                                  # one row: 7-9 characters in total
        c = counts[0]; s -= 4 * max(0, 7 - c) + 4 * max(0, c - 9)
    hs = np.array([b[3] for b in boxes], float)
    s -= 6 * float(hs.std() / hs.mean())   # similar character heights
    for r in rows:                         # similar widths and regular gaps inside a row
        if len(r) >= 3:
            ws = np.array([b[2] for b in r], float)
            gaps = np.array([r[i + 1][0] - (r[i][0] + r[i][2]) for i in range(len(r) - 1)], float)
            s -= 2 * float(ws.std() / ws.mean()) + 1.5 * float(gaps.std() / (np.abs(gaps).mean() + ws.mean() * 0.2))
    return s


def _channels(img):
    """Grayscale (used for the crops) plus a 'darkest channel' image that keeps white-on-red contrast."""
    rgb = np.asarray(img)
    gray = pu.to_gray(rgb)
    chans = [("gray", gray)]
    if rgb.ndim == 3 and rgb.shape[2] >= 3:
        chans.append(("min", rgb[..., :3].min(axis=2).astype(np.uint8)))
    return chans


def segment_plate_v4(img, channels=True, splits=(False, True)):
    img = np.asarray(img)
    gray_full = pu.resize_to_height(pu.to_gray(img))
    best = None
    for cname, ch_img in (_channels(img) if channels else _channels(img)[:1]):
        c0 = pu.resize_to_height(ch_img)
        for name, bfn in BINARIZERS:
            b0 = bfn(c0)
            for deskew in (False, True):
                gray, b = gray_full, b0
                if deskew:
                    a = estimate_skew(b0)
                    if abs(a) < 1.5:
                        continue                  # same as the non-deskewed hypothesis
                    gray = rotate(gray_full, a, 'rep'); b = cv2.threshold(rotate(b0, a), 127, 255, cv2.THRESH_BINARY)[1]
                for sp in splits:
                    rows = drop_small_rows(pu.group_rows(find_char_boxes_v2(b, split=sp)))
                    sc = plate_plausibility(rows) + (0.5 if (name == "otsu" and cname == "gray" and not sp) else 0.0)
                    if best is None or sc > best[0]:
                        best = (sc, gray, b, rows)
    _, gray, binary, rows = best
    crops = [pu.crop_char(gray, bx) for r in rows for bx in r]
    crops = np.stack(crops) if crops else np.zeros((0, pu.IMG_SIZE, pu.IMG_SIZE), np.uint8)
    return {"gray": gray, "binary": binary, "rows": rows, "crops": crops}
