"""A bigger synthetic VALIDATION set (v6 settings, validation characters only): 30 % of all synthetic plates.

100,000 training plates -> 42,857 validation plates, so plates are split 70 / 30 like the characters.
New random seeds (20,000,000+), so none of these plates is in the old 2,000-plate validation set or the training set.
usage: python make_val_large.py [N=42857]  ->  data/processed/crnn_valv6_large.npz
"""
import sys
import crnn_data as D
D.NEW_FMT, D.ZONE_BIAS, D.REAL_STYLE, D.REAL_PRIOR, D.NATURAL, D.LOT_NEW = 0.15, 0.3, 0.6, 0.6, 0.7, 0.35   # = tag v6
D.IMG_H, D.IMG_W = 80, 240
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 42857
    D.save("data/processed/crnn_valv6_large.npz", *D.make_dataset(n, 20_000_000, "val"))
    print(f"saved data/processed/crnn_valv6_large.npz ({n} validation plates)")
