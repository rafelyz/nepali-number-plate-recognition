"""Character-level metrics for whole-plate readers (CRNN, slot-CNN): precision / recall / F1, confusion matrix, CER, confidence intervals.

A plate reading is a list of rows of characters. To get per-character metrics we ALIGN each true character sequence with the
predicted one (difflib), which gives for every true character either the character that was read in its place, or "missing",
and for every extra read character an "extra":
   match            -> (true, true)               counts as a correct hit
   substitution     -> (true, other)              a confusion
   missing char     -> (true, NONE)               the model skipped it
   extra char       -> (NONE, predicted)          the model invented it
Per class:  recall = hits / true occurrences,  precision = hits / times the model wrote the class,  F1 = their harmonic mean.
"""
import difflib
import numpy as np
import pandas as pd

NONE = "∅"


def flat(rows):
    return [c for r in rows for c in r]


def align(true, pred):
    """list of (true_char | NONE, pred_char | NONE) pairs."""
    pairs = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, true, pred, autojunk=False).get_opcodes():
        a, b = true[i1:i2], pred[j1:j2]
        if tag == "equal":
            pairs += list(zip(a, b))
        else:
            n = max(len(a), len(b))
            pairs += [(a[k] if k < len(a) else NONE, b[k] if k < len(b) else NONE) for k in range(n)]
    return pairs


def confusion(true_rows_list, pred_rows_list, classes):
    """(n+1) x (n+1) matrix; rows = true character, columns = read character, last row/column = NONE."""
    idx = {c: i for i, c in enumerate(classes)}; idx[NONE] = len(classes)
    cm = np.zeros((len(classes) + 1, len(classes) + 1), dtype=np.int64)
    for t, p in zip(true_rows_list, pred_rows_list):
        for a, b in align(flat(t), flat(p)):
            cm[idx[a], idx[b]] += 1
    return cm


def per_class(cm, classes):
    tp = np.diag(cm)[:-1].astype(float)
    support = cm[:-1].sum(1).astype(float)                # true occurrences
    written = cm[:, :-1].sum(0).astype(float)             # times the model wrote the class (incl. invented ones)
    prec = np.divide(tp, written, out=np.zeros_like(tp), where=written > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return pd.DataFrame({"precision": prec, "recall": rec, "f1": f1, "support": support.astype(int)}, index=list(classes))


def summary(cm, df):
    """macro (mean over classes that occur), weighted (by support) and micro averages."""
    seen = df["support"] > 0
    tp = np.diag(cm)[:-1].sum(); fp = cm[:, :-1].sum() - tp; fn = cm[:-1].sum() - tp
    mp = tp / (tp + fp); mr = tp / (tp + fn)
    w = df["support"] / df["support"].sum()
    return {"macro_precision": float(df.loc[seen, "precision"].mean()), "macro_recall": float(df.loc[seen, "recall"].mean()),
            "macro_f1": float(df.loc[seen, "f1"].mean()), "weighted_f1": float((df["f1"] * w).sum()),
            "micro_f1": float(2 * mp * mr / (mp + mr)), "characters": int(df["support"].sum())}


def top_confusions(cm, classes, k=10):
    names = list(classes) + [NONE]; rows = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j]:
                rows.append((names[i], names[j], int(cm[i, j])))
    out = pd.DataFrame(rows, columns=["true", "read as", "times"]).sort_values("times", ascending=False).head(k)
    out["read as"] = out["read as"].replace({NONE: "∅ (missing)"}); out.loc[out["true"] == NONE, "true"] = "∅ (extra)"
    return out.reset_index(drop=True)


def plot_confusion(cm, classes, ax, normalize=True, title="", annotate=False):
    names = list(classes) + [NONE]
    m = cm.astype(float)
    if normalize:
        m = 100 * m / np.maximum(m.sum(1, keepdims=True), 1)
    show = np.ma.masked_where(m == 0, m)
    im = ax.imshow(show, cmap="Blues", vmin=0, vmax=100 if normalize else None)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8); ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("read as"); ax.set_ylabel("true character"); ax.set_title(title); ax.grid(False)
    if annotate:
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if cm[i, j] and i != j:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7, color="#B03A2E")
    return im


def wilson(k, n, z=1.96):
    """95 % Wilson confidence interval for k successes out of n."""
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cer(true_rows_list, pred_rows_list):
    import plate_utils as pu
    e = n = 0
    for t, p in zip(true_rows_list, pred_rows_list):
        e += pu.edit_distance(flat(p), flat(t)); n += len(flat(t))
    return e / n
