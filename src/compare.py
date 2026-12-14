"""Yöntemleri yazar düzeyinde eşleştirilmiş bootstrap ile karşılaştırır.

Her yöntem için yazar başına ölçüt (Top-1 isabet, Top-10 isabet, 1/sıra) tekrarlar/seed'ler
üzerinden ortalanır; sonra aynı yazarlar üzerinde iki yöntemin farkı 10.000 kez yeniden
örneklenir. p değeri iki yönlüdür; Bonferroni düzeltmesi tüm karşılaştırma x ölçüt sayısına
uygulanır.

Girdi: results/logs/ranks_*.csv (train_model.py, cnn_baseline.py, lpq_baseline.py üretir)
Kullanım:
    python src/compare.py --logs results/logs --out results/tables --senaryo A_dogal->kilik
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

METHODS = {                       # ad -> dosya deseni
    "KGA-Net": "ranks_kga_s*.csv",
    "KGA-Net (geri almasız)": "ranks_kga_ham_s*.csv",
    "Model (aug)": "ranks_aug_s*.csv",
    "Model (base)": "ranks_base_s*.csv",
    "Model (full)": "ranks_full_s*.csv",
    "LPQ+SVM (ham yama)": "ranks_lpq_patch_s*.csv",
    "LPQ+SVM (doku bloğu)": "ranks_lpq_texture_s*.csv",
    "ResNet50 (ImageNet)": "ranks_resnet50.csv",
}
COMPARISONS = [("KGA-Net", "LPQ+SVM (ham yama)"), ("KGA-Net", "ResNet50 (ImageNet)"),
               ("KGA-Net", "Model (aug)"), ("KGA-Net", "KGA-Net (geri almasız)"),
               ("Model (aug)", "LPQ+SVM (ham yama)"), ("Model (aug)", "ResNet50 (ImageNet)"),
               ("Model (aug)", "LPQ+SVM (doku bloğu)"), ("Model (aug)", "Model (base)"),
               ("Model (full)", "Model (aug)")]
METRICS = {"top1": lambda r: (r <= 1) * 100.0, "top10": lambda r: (r <= 10) * 100.0,
           "mrr": lambda r: 100.0 / r}


def per_writer(logs, pattern, senaryo):
    """Yazar x ölçüt tablosu (tekrarlar üzerinden ortalama)."""
    files = sorted(glob.glob(os.path.join(logs, pattern)))
    if not files:
        return None
    R = pd.concat([pd.read_csv(f, index_col=0, dtype={"yazar": str})[senaryo] for f in files], axis=1)
    return pd.DataFrame({m: f(R.values.astype(float)).mean(1) for m, f in METRICS.items()},
                        index=R.index), len(files)


def bootstrap(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return d.mean(), lo, hi, max(p, 1 / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="results/logs")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--senaryo", default="A_dogal->kilik")
    a = ap.parse_args()

    W = {}
    for name, pat in METHODS.items():
        r = per_writer(a.logs, pat, a.senaryo)
        if r is None:
            print(f"uyarı: {name} için sıra dosyası yok ({pat})")
            continue
        W[name] = r[0]
        print(f"{name:24s} tekrar={r[1]:2d}  " +
              "  ".join(f"{m}={r[0][m].mean():5.1f}" for m in METRICS))

    comps = [(x, y) for x, y in COMPARISONS if x in W and y in W]
    k = len(comps) * len(METRICS)
    rows = []
    for x, y in comps:
        common = W[x].index.intersection(W[y].index)
        assert len(common) == len(W[x]) == len(W[y]), "yazar kümeleri farklı"
        for m in METRICS:
            diff, lo, hi, p = bootstrap((W[x].loc[common, m] - W[y].loc[common, m]).values)
            rows.append({"senaryo": a.senaryo, "yontem": x, "karsi": y, "olcut": m,
                         "yontem_deger": W[x].loc[common, m].mean(), "karsi_deger": W[y].loc[common, m].mean(),
                         "fark": diff, "ci95_alt": lo, "ci95_ust": hi, "p": p,
                         "p_bonferroni": min(1.0, p * k), "anlamli_0.05": p * k < 0.05, "n_yazar": len(common)})
    T = pd.DataFrame(rows).round(4)
    os.makedirs(a.out, exist_ok=True)
    tag = a.senaryo.split("_")[0]
    path = os.path.join(a.out, f"karsilastirma_{tag}.csv")
    T.to_csv(path, index=False)
    print(f"\nEşleştirilmiş bootstrap ({a.senaryo}, 10.000 örnek, Bonferroni k={k}):")
    print(T[["yontem", "karsi", "olcut", "yontem_deger", "karsi_deger", "fark", "ci95_alt", "ci95_ust",
             "p_bonferroni", "anlamli_0.05"]].round(2).to_string(index=False))
    print("Kaydedildi:", path)


if __name__ == "__main__":
    main()
