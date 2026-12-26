"""Shared helpers for the Nepali number plate project.

Every notebook (and the final plate-reading pipeline) imports from here, so the
same preprocessing is applied in training and when reading a real plate.

The functions are defined in a .py file, not inside a notebook, so that models
saved with joblib (which store references to these functions) can be loaded
again from any notebook.
"""
import json
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
IMG_SIZE = 32


# --------------------------------------------------------------------------- data
def load_split(name):
    """Load 'train' or 'val' -> (X uint8 [N, 32, 32], y int [N])."""
    d = np.load(PROCESSED_DIR / f"{name}.npz")
    return d["X"], d["y"]


def load_classes():
    """Class id -> character, e.g. classes[0] == '०'."""
    with open(PROCESSED_DIR / "classes.json", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------ image preprocessing
def fix_polarity(img):
    """Make a 32x32 grayscale character light-on-dark (same rule as notebook 01).

    If the border (background) is brighter than the centre (character), invert.
    """
    img = np.asarray(img, dtype=np.uint8)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).mean()
    centre = img[8:-8, 8:-8].mean()
    return 255 - img if border > centre else img


# ------------------------------------------------------- feature transformations
# Used inside sklearn Pipelines through FunctionTransformer. Input: uint8 images
# of shape (N, 32, 32). Output: (N, 1024) float32 feature vectors.

def to_float_flat(X):
    """Flatten and scale pixels to the range 0-1."""
    X = np.asarray(X, dtype=np.float32)
    return X.reshape(len(X), -1) / 255.0


def standardize_per_image(X):
    """Flatten, then give each image mean 0 and standard deviation 1.

    This removes differences in overall brightness and contrast between images
    (bright sunlight vs. shadow), so only the character's shape is left.
    """
    Xf = to_float_flat(X)
    mean = Xf.mean(axis=1, keepdims=True)
    std = Xf.std(axis=1, keepdims=True)
    return (Xf - mean) / (std + 1e-6)


def load_train_extra():
    """Extra training data shared by the plate-reading models (built by make_train_extra.py).

    Returns (X uint8 [N, 32, 32], y int [N]): augmented copies of the training characters
    plus crops cut from synthetic plates. Built from the TRAINING split only.
    """
    d = np.load(PROCESSED_DIR / "train_extra.npz")
    return d["X"], d["y"]


from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class HOGFeatures(BaseEstimator, TransformerMixin):
    """Histogram of Oriented Gradients for a batch of 32x32 uint8 images.

    HOG describes the directions of edges in small cells instead of raw pixel values,
    so a character that moves by a pixel or two, or gets brighter or darker, still has
    almost the same description.
    Defined here (not in a notebook) so saved pipelines can be loaded from anywhere.
    """

    def __init__(self, orientations=9, pixels_per_cell=8, cells_per_block=2, sqrt=True):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.sqrt = sqrt

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from skimage.feature import hog
        X = np.asarray(X)
        return np.stack([
            hog(im, orientations=self.orientations,
                pixels_per_cell=(self.pixels_per_cell,) * 2,
                cells_per_block=(self.cells_per_block,) * 2,
                transform_sqrt=self.sqrt, feature_vector=True)
            for im in X]).astype(np.float32)


# =========================================================================
# Plate reading: whole number plate image -> text
# =========================================================================
# Steps (same for every model):
#   1. to_gray            colour photo -> grayscale
#   2. binarize_plate     grayscale -> black/white, characters white
#   3. find_char_boxes    connected white blobs -> one box per character
#   4. group_rows         split boxes into rows (Nepali plates often have 2)
#   5. crop_char          cut each box from the GRAYSCALE plate, resize to 32x32,
#                         make light-on-dark (exactly like the training data)
#   6. model.predict      classify every crop, then join the rows into text

import cv2  # noqa: E402  (OpenCV, only needed for plate reading)

PLATE_HEIGHT = 200  # every plate is rescaled to this height before segmenting


def load_image(path):
    """Read an image file as an RGB uint8 array."""
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def to_gray(img):
    """RGB / RGBA / grayscale array -> grayscale uint8."""
    img = np.asarray(img)
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.uint8)


def resize_to_height(gray, height=PLATE_HEIGHT):
    h, w = gray.shape
    return cv2.resize(gray, (max(1, round(w * height / h)), height),
                      interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC)


def binarize_plate(gray):
    """Black/white image with the characters WHITE, whatever the plate colours.

    CLAHE evens out shadows and glare, Otsu picks the threshold automatically.
    Characters cover less of the plate than the background, so if white is the
    majority after thresholding, the image is inverted.
    """
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, binary = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        binary = 255 - binary
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _overlap_1d(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def find_char_boxes(binary):
    """Return a list of character boxes (x, y, w, h) from a binarized plate."""
    H, W = binary.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 0.0004 * H * W:                 # specks of noise
            continue
        if w > 0.45 * W or h > 0.95 * H:          # plate frame / large background patch
            continue
        blobs.append([x, y, w, h])
    if not blobs:
        return []

    ref_h = np.percentile([b[3] for b in blobs], 75)  # typical character height
    big = [b for b in blobs if b[3] >= 0.5 * ref_h]
    small = [b for b in blobs if b[3] < 0.5 * ref_h]

    def merge(a, b):
        x0, y0 = min(a[0], b[0]), min(a[1], b[1])
        x1 = max(a[0] + a[2], b[0] + b[2]); y1 = max(a[1] + a[3], b[1] + b[3])
        return [x0, y0, x1 - x0, y1 - y0]

    # Vowel signs / dots that came out as separate small blobs are attached to
    # the character they sit above or below; small blobs with no partner are noise.
    for s in small:
        best, best_d = None, None
        for k, b in enumerate(big):
            if _overlap_1d(s[0], s[0] + s[2], b[0], b[0] + b[2]) <= 0:
                continue
            v_gap = max(b[1] - (s[1] + s[3]), s[1] - (b[1] + b[3]), 0)
            if v_gap < 0.35 * ref_h and (best_d is None or v_gap < best_d):
                best, best_d = k, v_gap
        if best is not None:
            big[best] = merge(big[best], s)

    # Two large parts of ONE character stacked on each other (heavy overlap, no gap)
    merged = True
    while merged:
        merged = False
        for i in range(len(big)):
            for j in range(i + 1, len(big)):
                a, b = big[i], big[j]
                h_ov = _overlap_1d(a[0], a[0] + a[2], b[0], b[0] + b[2])
                v_gap = max(b[1] - (a[1] + a[3]), a[1] - (b[1] + b[3]), 0)
                if h_ov > 0.6 * min(a[2], b[2]) and v_gap < 0.08 * ref_h and \
                        _overlap_1d(a[1], a[1] + a[3], b[1], b[1] + b[3]) > 0:
                    big[i] = merge(a, b); del big[j]; merged = True
                    break
            if merged:
                break

    return [b for b in big if b[3] >= 0.4 * ref_h and b[2] / b[3] <= 3.0]


def group_rows(boxes):
    """Split boxes into rows (top to bottom), each row sorted left to right."""
    if not boxes:
        return []
    ref_h = np.median([b[3] for b in boxes])
    rows = []
    for b in sorted(boxes, key=lambda b: b[1] + b[3] / 2):
        cy = b[1] + b[3] / 2
        if rows and abs(cy - np.mean([r[1] + r[3] / 2 for r in rows[-1]])) < 0.5 * ref_h:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b[0]) for r in rows]


def crop_char(gray, box, pad_frac=0.08):
    """Cut one character from the grayscale plate -> 32x32 light-on-dark uint8.

    The crop is stretched to a square, like the training images, which were
    resized to 32x32 without keeping the aspect ratio.
    """
    x, y, w, h = box
    p = max(1, round(pad_frac * h))
    H, W = gray.shape
    crop = gray[max(0, y - p):min(H, y + h + p), max(0, x - p):min(W, x + w + p)]
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return fix_polarity(crop)


def segment_plate(img):
    """Plate image -> dict with the grayscale plate, binary image, rows of boxes and 32x32 crops."""
    gray = resize_to_height(to_gray(img))
    binary = binarize_plate(gray)
    rows = group_rows(find_char_boxes(binary))
    crops = [crop_char(gray, b) for row in rows for b in row]
    crops = np.stack(crops) if crops else np.zeros((0, IMG_SIZE, IMG_SIZE), np.uint8)
    return {"gray": gray, "binary": binary, "rows": rows, "crops": crops}


def read_plate(img, model, classes):
    """Read a whole number plate.

    img     : plate image (RGB / grayscale array) or a file path
    model   : any trained character model with .predict(X) where X is (N, 32, 32) uint8
    classes : list of characters (class id -> character)

    Returns a dict: 'text' (rows separated by a space), 'rows' (list of lists of
    characters), plus the intermediate images and boxes for plotting.
    """
    if isinstance(img, (str, Path)):
        img = load_image(img)
    seg = segment_plate(img)
    preds = model.predict(seg["crops"]) if len(seg["crops"]) else []
    chars = [classes[int(p)] for p in preds]
    out_rows, k = [], 0
    for row in seg["rows"]:
        out_rows.append(chars[k:k + len(row)]); k += len(row)
    seg.update(rows_text=out_rows, text=" ".join("".join(r) for r in out_rows), chars=chars)
    return seg


# ---------------------------------------------------------------- evaluation
def tokenize(text, classes):
    """Split plate text into class tokens, e.g. 'प्र१' -> ['प्र', '१'] (spaces ignored)."""
    by_len = sorted(classes, key=len, reverse=True)
    tokens, i = [], 0
    text = text.replace(" ", "")
    while i < len(text):
        for c in by_len:
            if text.startswith(c, i):
                tokens.append(c); i += len(c); break
        else:
            raise ValueError(f"Unknown character {text[i]!r} in {text!r}")
    return tokens


def edit_distance(a, b):
    """Levenshtein distance between two token lists."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
