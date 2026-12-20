"""Adli doğrulama analizi: benzerlik puanlarından olabilirlik oranı (LR), EER, Cllr ve Tippett grafiği.

Soru: "Bu sorgu yazısı bu kişiye mi ait?"  (sıralama değil, bire bir doğrulama)
  - Aynı yazar çifti   = skor matrisinin köşegeni        (148 çift)
  - Farklı yazar çifti = köşegen dışı                    (148 × 147 çift)

Kalibrasyon (puan -> log10 LR) lojistik regresyonla yapılır; iki farklı kurulum raporlanır:
  1. "Aynı senaryo"   : kalibrasyon aynı senaryonun verisiyle, yazarlar ikiye bölünerek (çapraz doğrulama).
  2. "Kılıksız kalibrasyon": kalibrasyon kılıksız B senaryosunda (p1 -> p4) öğrenilir, kılıklı A senaryosuna uygulanır.
     Gerçek hayatta uzman sistemi normal yazılarla kalibre eder; kılıklı vakada LR'lerin ne kadar yanıltıcı olduğunu gösterir.

Ölçütler
  EER   : yanlış kabul = yanlış ret olduğu eşikteki hata oranı (düşük = iyi)
  Cllr  : LR'lerin bilgi değeri ve kalibrasyonu (0 = mükemmel, 1 = bilgisiz, >1 = yanıltıcı)
  Yanıltıcı kanıt oranları: aynı yazarda LR < 1 ve farklı yazarda LR > 1 olan çiftlerin oranı

Kullanım (Colab):
    python src/lr_analysis.py --logs /content/drive/MyDrive/rapor2_hibrit/logs --out results/lr
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

SCEN = {"A_dogal->kilik": "A: doğal → kılıklı", "B_p1->p4": "B: doğal → doğal",
        "C_kilik->kilik": "C: kılıklı yarı sayfa", "D_dogal->buyukharf": "D: doğal → büyük harf"}
MODEL = {"kapi_kilik": "Hibrit (kılık kapısı)", "cnn": "Yalnız CNN", "gnn": "Yalnız GNN",
         "toplam": "Hibrit (toplam)", "kapi_sabit": "Hibrit (sabit kapı)"}


def pairs(S, idx=None):
    """Skor matrisinden (puan, etiket) çiftleri; idx verilirse yalnız bu yazarlar arasında."""
    if idx is not None:
        S = S[np.ix_(idx, idx)]
    y = np.eye(len(S), dtype=bool)
    return S.ravel(), y.ravel()


def eer(s, y):
    fpr, tpr, _ = roc_curve(y, s)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    return 100 * (fpr[i] + 1 - tpr[i]) / 2


def fit_cal(s, y):
    """Dengeli sınıf ağırlıklı lojistik regresyon: çıktı doğrudan log LR (öncül oran 1)."""
    m = LogisticRegression(class_weight="balanced", C=1e4)
    m.fit(s.reshape(-1, 1), y)
    return lambda x: (m.intercept_[0] + m.coef_[0, 0] * x) / np.log(10)      # log10 LR


def cllr(l10, y):
    lr = 10.0 ** np.clip(l10, -30, 30)
    a = np.mean(np.log2(1 + 1 / lr[y]))
    b = np.mean(np.log2(1 + lr[~y]))
    return 0.5 * (a + b)


def cv_llr(S, seed=0):
    """Yazarları ikiye böl: bir yarıda kalibre et, diğerinde uygula (ve tersi)."""
    n = len(S)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    halves = [perm[: n // 2], perm[n // 2:]]
    L, Y = [], []
    for k in (0, 1):
        tr, te = halves[k], halves[1 - k]
        f = fit_cal(*pairs(S, tr))
        s, y = pairs(S, te)
        L.append(f(s))
        Y.append(y)
    return np.concatenate(L), np.concatenate(Y)


def summarize(l10, y):
    return dict(Cllr=cllr(l10, y),
                aynı_yazar_LR_lt1=100 * np.mean(l10[y] < 0),
                farkli_yazar_LR_gt1=100 * np.mean(l10[~y] > 0),
                aynı_yazar_medyan_LR=10 ** np.median(l10[y]),
                farkli_yazar_medyan_LR=10 ** np.median(l10[~y]))


def tippett(ax, l10, y, title):
    xs = np.linspace(-4, 4, 400)
    ax.plot(xs, [100 * np.mean(l10[y] > x) for x in xs], color="#1f3a5f", lw=2, label="Aynı yazar")
    ax.plot(xs, [100 * np.mean(l10[~y] > x) for x in xs], color="#b8413b", lw=2, ls="--", label="Farklı yazar")
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("log10 LR")
    ax.set_ylabel("LR'si bu değerden büyük çiftler (%)")
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylim(0, 102)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True, help="skor_hib_*_s*.npz dosyalarının bulunduğu klasör(ler)")
    ap.add_argument("--out", default="results/lr")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = sorted({os.path.basename(f): f for d in a.logs for f in glob.glob(os.path.join(d, "skor_hib_*_s*.npz"))}.values())
    if not files:
        raise SystemExit("skor_hib_*.npz bulunamadı: --logs klasörünü kontrol et")
    print("Bulunan skor dosyaları:", ", ".join(os.path.basename(f) for f in files))

    rows = []
    for f in files:
        m, seed = re.match(r"skor_hib_(.+)_s(\d+)\.npz", os.path.basename(f)).groups()
        z = np.load(f)
        for sc in SCEN:
            S = z[sc]
            s, y = pairs(S)
            l10, yy = cv_llr(S, int(seed))
            rows.append(dict(model=MODEL.get(m, m), tohum=int(seed), senaryo=SCEN[sc], kalibrasyon="aynı senaryo",
                             EER=eer(s, y), **summarize(l10, yy)))
        # gerçekçi kurulum: B'de (kılıksız) kalibre et, A'ya (kılıklı) uygula
        f_b = fit_cal(*pairs(z["B_p1->p4"]))
        s, y = pairs(z["A_dogal->kilik"])
        rows.append(dict(model=MODEL.get(m, m), tohum=int(seed), senaryo=SCEN["A_dogal->kilik"],
                         kalibrasyon="kılıksız (B) ile", EER=eer(s, y), **summarize(f_b(s), y)))

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "lr_tum_sonuclar.csv"), index=False)
    num = ["EER", "Cllr", "aynı_yazar_LR_lt1", "farkli_yazar_LR_gt1", "aynı_yazar_medyan_LR", "farkli_yazar_medyan_LR"]
    T = R.groupby(["model", "senaryo", "kalibrasyon"])[num].agg(["mean", "std"]).round(3)
    T.to_csv(os.path.join(a.out, "lr_ozet.csv"))
    pd.set_option("display.width", 250)
    print("\n=== ÖZET (tohumlar üzerinden ortalama ± std) ===")
    for (mdl, sc, kal), g in R.groupby(["model", "senaryo", "kalibrasyon"]):
        mu, sd = g[num].mean(), g[num].std().fillna(0)
        print(f"{mdl:22s} | {sc:24s} | {kal:16s} | EER %{mu.EER:5.1f}±{sd.EER:3.1f} | Cllr {mu.Cllr:.3f}±{sd.Cllr:.3f} | "
              f"aynı yazarda LR<1: %{mu.aynı_yazar_LR_lt1:4.1f} | farklı yazarda LR>1: %{mu.farkli_yazar_LR_gt1:4.1f} | "
              f"medyan LR aynı {mu.aynı_yazar_medyan_LR:7.1f} / farklı {mu.farkli_yazar_medyan_LR:.3f}  (n={len(g)})")

    # Tippett grafiği: hibrit model, ilk bulunan tohum
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hib = [f for f in files if "kapi_kilik" in f]
    if hib:
        z = np.load(hib[0])
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        tippett(ax[0], *cv_llr(z["B_p1->p4"]), "(a) Doğal → doğal (B)")
        tippett(ax[1], *cv_llr(z["A_dogal->kilik"]), "(b) Doğal → kılıklı (A), A ile kalibre")
        s, y = pairs(z["A_dogal->kilik"])
        tippett(ax[2], fit_cal(*pairs(z["B_p1->p4"]))(s), y, "(c) Doğal → kılıklı (A), kılıksız veriyle kalibre")
        ax[0].legend(frameon=False)
        fig.tight_layout()
        p = os.path.join(a.out, "tippett.png")
        fig.savefig(p, dpi=170)
        print("\nTippett grafiği:", p)
    print("Tablolar:", os.path.join(a.out, "lr_ozet.csv"), "ve lr_tum_sonuclar.csv")


if __name__ == "__main__":
    main()
