"""Local web app: load the four models and read a number plate with each of them.

    python app.py            ->  open http://127.0.0.1:8000

Runs only on this computer (127.0.0.1), nothing is uploaded anywhere and nothing is saved.
Models: KNN and SVM (single-character classifiers, they need the segmenter), whole-plate CNN (slot heads), CRNN + CTC.
"""
import base64
import csv
import json
import os
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
try:
    import cv2
    import joblib
    import numpy as np
    import torch

    import cnn_plate as P
    import crnn as C
    import plate_utils as pu
    import seg_v2
except ImportError as e:
    sys.exit(f"\nMissing Python package: {e.name}\n"
             "Easiest fix: run ./run_app.sh (macOS / Linux) or run_app.bat (Windows). It creates a private environment, installs everything and starts the page.\n"
             "Or install by hand:  pip install -r requirements.txt\n")

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", 8000))
CLASSES = pu.load_classes()
MAX_BODY = 20 * 1024 * 1024
torch.set_num_threads(2)

print("loading models ...", flush=True)
t0 = time.time()
KNN = joblib.load(ROOT / "models/knn_plate.joblib")
SVM = joblib.load(ROOT / "models/svm_plate.joblib")
CRNN = C.load_model(ROOT / "models/crnn.pt")
CNN = P.load_model(ROOT / "models/cnnplate_ft.pt")
print(f"models loaded in {time.time() - t0:.1f}s", flush=True)
LOCK = threading.Lock()                      # one prediction at a time (the models are not built for parallel calls)


def text_of(rows):
    return " ".join("".join(r) for r in rows)


# ------------------------------------------------------------------ examples
def build_examples(n_zone=14, n_digit=10):
    """a small fixed selection of example plates: zone-letter plates and the newer digit-first plates."""
    import random
    pool = []
    for d in ("real_labeled", "real_labeled2", "real_labeled3"):
        for r in csv.DictReader(open(ROOT / f"data/{d}/labels.csv", encoding="utf-8-sig")):
            pool.append((ROOT / f"data/{d}/{r['filename']}", r["filename"], r["text"]))
    rnd = random.Random(7)
    digit = [p for p in pool if p[2][0] in "०१२३४५६७८९"]; zone = [p for p in pool if p[2][0] not in "०१२३४५६७८९"]
    pick = rnd.sample(zone, n_zone) + rnd.sample(digit, n_digit)
    rnd.shuffle(pick)
    return {f"plate/{name}": {"path": path, "label": label} for path, name, label in pick}


EXAMPLES = build_examples()
print(f"{len(EXAMPLES)} example plates", flush=True)


# ------------------------------------------------------------------ reading
def jpg_b64(img_bgr, q=85):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode()


# ------------------------------------------------------------------ "how the model sees the plate"
def png_b64(a):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1]).decode()


def to_u8(a):
    a = a.astype(np.float32); a = a - a.min()
    return (255 * a / (a.max() + 1e-9)).astype(np.uint8)


def model_input(model, img_rgb):
    """the plate as the model gets it: grey, resized, as a float batch of one (needs grad for saliency)."""
    pre = C.preprocess(img_rgb, model.size)
    return pre, C.normalize(torch.from_numpy(pre[None])).requires_grad_(True)


SAL_SAMPLES, SAL_NOISE = 10, 0.3


def smoothgrad(x, t, k):
    """sharper saliency: gradient x input, averaged over 10 slightly noisy copies of the plate (SmoothGrad),
    which removes the speckle of a single gradient. Returned as a 40 x 120 map, 0..99."""
    xb = (x.detach() + torch.randn(SAL_SAMPLES, *x.shape[1:]) * SAL_NOISE).requires_grad_(True)
    g = torch.autograd.grad(CRNN(xb)[:, t, k].sum(), xb)[0].mean(0)[0]
    g = (g * x.detach()[0, 0]).abs().numpy()
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    g = cv2.resize(g, (CRNN.size[1] // 2, CRNN.size[0] // 2), interpolation=cv2.INTER_AREA)
    return (99 * np.clip(g / (np.percentile(g, 99.5) + 1e-9), 0, 1)).astype(int).flatten().tolist()


def crnn_viz(img_rgb):
    """per emitted character: where in the image it looked (gradient saliency), plus the 300-step timeline."""
    pre, x = model_input(CRNN, img_rgb)
    rows_f, cols_f = CRNN.size[0] // 16, CRNN.size[1] // 4
    with torch.enable_grad():
        lg = CRNN(x)[0]
        p = lg.softmax(-1).detach()
        best = lg.argmax(-1).tolist(); prev = 0; em = []
        for t, k in enumerate(best):
            if k != prev and k != 0:
                e = {"t": t, "row": t // cols_f, "col": t % cols_f, "sep": k == C.SEP, "p": round(float(p[t, k]), 3),
                     "ch": "⏎" if k == C.SEP else CLASSES[k - 1]}
                if k != C.SEP:
                    e["sal"] = smoothgrad(x, t, k)
                em.append(e)
            prev = k
    return {"input": jpg_b64(cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)), "size": list(CRNN.size), "steps": int(lg.shape[0]),
            "grid": [rows_f, cols_f], "speak": [round(1 - float(v), 2) for v in p[:, 0]], "emit": em,
            "sal_size": [CRNN.size[0] // 2, CRNN.size[1] // 2]}


def cnn_viz(img_rgb):
    """per slot: the answer, its confidence, the runners-up, and a heat map of the image regions behind it."""
    pre, x = model_input(CNN, img_rgb)
    slots = []
    with torch.enable_grad():
        f = CNN.cnn(x)
        lg = CNN.heads(CNN.fc(f)).view(-1, P.SLOTS, P.N_CLS)[0]
        pr = lg.softmax(-1).detach()
        for s in range(P.SLOTS):
            top = pr[s].topk(3)
            names = ["·" if k == P.EMPTY else ("⏎" if k == C.SEP else CLASSES[k - 1]) for k in top.indices.tolist()]
            k = int(top.indices[0])
            g = torch.autograd.grad(lg[s, k], f, retain_graph=True)[0]
            cam = torch.relu((g * f.detach()).sum(1))[0].numpy()
            slots.append({"i": s + 1, "ch": names[0], "kind": "empty" if k == P.EMPTY else ("sep" if k == C.SEP else "char"),
                          "p": round(float(top.values[0]), 3),
                          "alt": [[n, round(float(v), 3)] for n, v in zip(names[1:], top.values[1:].tolist())],
                          "cam": (99 * cam / (cam.max() + 1e-9)).astype(int).flatten().tolist()})
    return {"input": jpg_b64(cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)), "size": list(CNN.size), "cam_size": [CNN.size[0] // 16, CNN.size[1] // 16], "slots": slots}


def classic_viz(key, model, seg):
    """per cut-out character: the crop, what the model actually looks at, and its top choices."""
    crops = seg["crops"]
    if not len(crops):
        return {"chars": []}
    row_of = [ri for ri, r in enumerate(seg["rows"]) for _ in r]
    pred = [CLASSES[int(k)] for k in model.predict(crops)]
    items = [{"row": row_of[i], "ch": pred[i], "crop": png_b64(crops[i])} for i in range(len(crops))]
    if key == "svm":
        from skimage.feature import hog
        h = model.named_steps["hog"]
        sc = model.decision_function(crops); cls = model.named_steps["svm"].classes_
        for i, c in enumerate(crops):
            _, hi = hog(c, orientations=h.orientations, pixels_per_cell=(h.pixels_per_cell,) * 2, cells_per_block=(h.cells_per_block,) * 2,
                        transform_sqrt=h.sqrt, feature_vector=True, visualize=True)
            order = np.argsort(-sc[i])[:3]
            items[i]["seen"] = png_b64(to_u8(hi))
            # the SVM decides by 33 one-against-one duels per class; the score is (duels won) + a small confidence term
            items[i]["alts"] = [[CLASSES[int(cls[j])], f"{int(round(float(sc[i][j])))}/{len(cls) - 1}"] for j in order]
            items[i]["info"] = "duels won"
    else:
        prep, pca, knn = model.named_steps["prep"], model.named_steps["pca"], model.named_steps["knn"]
        Z = pca.transform(prep.transform(crops)); rec = pca.inverse_transform(Z).reshape(-1, *crops.shape[1:])
        d, idx = knn.kneighbors(Z, n_neighbors=3)
        y = getattr(knn, "_y", None)
        if y is None:
            y = getattr(knn, "_fit_y")
        for i in range(len(crops)):
            nb = [CLASSES[int(knn.classes_[int(y[j])])] for j in idx[i]]
            items[i]["seen"] = png_b64(to_u8(rec[i]))
            items[i]["alts"] = [[n, round(float(v), 1)] for n, v in zip(nb, d[i])]
            items[i]["info"] = f"nearest stored example is {nb[0]} (distance {d[i][0]:.1f})"
    return {"chars": items}


ALL_MODELS = ("crnn", "cnn", "svm", "knn")


def safe_viz(fn):
    """a failed picture must never hide the reading itself."""
    try:
        return fn()
    except Exception as e:
        print("viz failed:", repr(e), flush=True)
        return None


def parse_models(q):
    """?models=crnn,cnn  ->  only those models run (default: all four)."""
    raw = q.get("models", [""])[0]
    keys = [k for k in raw.split(",") if k in ALL_MODELS]
    return keys or list(ALL_MODELS)


def read_all(img_rgb, keys=ALL_MODELS):
    """read the plate with the chosen models only. The segmenter runs only if KNN or SVM is chosen."""
    out = {}
    with LOCK:
        t_seg, seg = 0.0, None
        if "knn" in keys or "svm" in keys:
            t = time.perf_counter(); seg = seg_v2.segment_plate_v4(img_rgb); t_seg = time.perf_counter() - t
            overlay = cv2.cvtColor(seg["gray"], cv2.COLOR_GRAY2BGR)
            palette = [(46, 160, 67), (40, 90, 220), (200, 120, 20)]
            for ri, row in enumerate(seg["rows"]):
                for (x, y, w, h) in row:
                    cv2.rectangle(overlay, (int(x), int(y)), (int(x + w), int(y + h)), palette[ri % 3], 2)
            out["segmentation"] = {"image": jpg_b64(overlay), "rows": [len(r) for r in seg["rows"]], "characters": int(sum(len(r) for r in seg["rows"])), "ms": round(1000 * t_seg)}
        for key, model in (("knn", KNN), ("svm", SVM)):
            if key not in keys:
                continue
            t = time.perf_counter()
            rows = R_read(model, seg)
            out[key] = {"reading": text_of(rows), "ms": round(1000 * (time.perf_counter() - t) + 1000 * t_seg)}
            out[key]["viz"] = safe_viz(lambda: classic_viz(key, model, seg))
        if "cnn" in keys:
            t = time.perf_counter(); out["cnn"] = {"reading": text_of(P.read_plates(CNN, [img_rgb])[0]), "ms": round(1000 * (time.perf_counter() - t), 1)}
            out["cnn"]["viz"] = safe_viz(lambda: cnn_viz(img_rgb))
        if "crnn" in keys:
            t = time.perf_counter(); out["crnn"] = {"reading": text_of(C.read_plates(CRNN, [img_rgb])[0]), "ms": round(1000 * (time.perf_counter() - t), 1)}
            out["crnn"]["viz"] = safe_viz(lambda: crnn_viz(img_rgb))
    return out


def R_read(model, seg):
    if not len(seg["crops"]):
        return []
    chars = [CLASSES[int(k)] for k in model.predict(seg["crops"])]
    rows, k = [], 0
    for n in (len(r) for r in seg["rows"]):
        rows.append(chars[k:k + n]); k += n
    return rows


def decode_upload(data, rotate):
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("could not read this file as an image")
    if rotate:
        arr = cv2.rotate(arr, cv2.ROTATE_180)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("  " + fmt % args + "\n")

    def send_bytes(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self.send_bytes(200, (ROOT / "webapp/index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/examples":
                return self.send_json([{"id": k, "label": v["label"]} for k, v in EXAMPLES.items()])
            if u.path == "/api/img":
                ex = EXAMPLES.get(q.get("id", [""])[0])
                if not ex: return self.send_json({"error": "unknown example"}, 404)
                return self.send_bytes(200, ex["path"].read_bytes(), "image/jpeg")
            if u.path == "/api/example":
                eid = q.get("id", [""])[0]; ex = EXAMPLES.get(eid)
                if not ex: return self.send_json({"error": "unknown example"}, 404)
                img = decode_upload(ex["path"].read_bytes(), q.get("rotate", ["0"])[0] == "1")
                res = read_all(img, parse_models(q))
                res["truth"] = {"label": ex["label"]}
                return self.send_json(res)
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        try:
            if u.path != "/api/predict":
                return self.send_json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_BODY:
                return self.send_json({"error": "send one image file, 20 MB at most"}, 400)
            img = decode_upload(self.rfile.read(n), q.get("rotate", ["0"])[0] == "1")
            self.send_json(read_all(img, parse_models(q)))
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"\nopen  http://127.0.0.1:{PORT}   (Ctrl+C to stop)\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
