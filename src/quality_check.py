"""Veri kalitesi denetimi.

1. Kopya sayfa taraması: Her yazarın 4 sayfası ikişer ikişer karşılaştırılır (MD5 ve
   normalize görüntü korelasyonu). Korelasyonu eşiği aşan çiftler hatalı/kopya sayfa kabul
   edilir. Kılıklı sayfası (p3) başka bir sayfanın kopyası olan test yazarları split.json'da
   "excluded" altına gerekçesiyle yazılır ve test kümesinden çıkarılır.
2. Kırpma denetimi: Kırpma çizgisine en yakın yerde en çok mürekkep olan (en riskli) sayfalar
   görselleştirilir; başlıktaki kişisel bilgilerin modele girmediği gözle doğrulanır.

Kullanım:
    python src/quality_check.py --root data/firemaker/firemaker/300dpi --patches data/patches_v1 \
        --fig results/figures --table results/tables
"""
import argparse
import hashlib
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from tqdm.auto import tqdm

PG = {"p1": "p1-copy-normal", "p2": "p2-copy-upper", "p3": "p3-copy-forged", "p4": "p4-self-natural"}
TOP, BOT = 0.21, 0.90
CORR_THR = 0.8


def _load(root, w, p):
    path = os.path.join(root, PG[p], f"{w}0{p[1]}.tif")
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    im = Image.open(path).convert("L")
    W, H = im.size
    a = np.array(im.crop((0, int(TOP * H), W, int(BOT * H))).resize((200, 280))).astype(np.float32)
    a = 255 - a
    return md5, (a - a.mean()) / (a.std() + 1e-6)


def _pairs(root, w):
    d = {p: _load(root, w, p) for p in PG}
    row = {"writer": w}
    for a, b in itertools.combinations(PG, 2):
        row[f"{a}{b}_md5"] = d[a][0] == d[b][0]
        row[f"{a}{b}_r"] = float((d[a][1] * d[b][1]).mean())
    return row


def _band_ink(path):
    g = np.array(Image.open(path).convert("L"))
    H, W = g.shape
    return (g[int(0.19 * H):int(0.23 * H), int(0.03 * W):int(0.97 * W)] < 128).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/firemaker/firemaker/300dpi")
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--fig", default="results/figures")
    ap.add_argument("--table", default="results/tables")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    os.makedirs(a.table, exist_ok=True)

    # ---- 1) Kopya sayfa taraması ----
    writers = sorted(f[:3] for f in os.listdir(os.path.join(a.root, PG["p3"])) if f.endswith(".tif"))
    df = pd.DataFrame(Parallel(n_jobs=-1)(delayed(_pairs)(a.root, w) for w in tqdm(writers, desc="kopya taraması")))
    df.to_csv(os.path.join(a.table, "sayfa_kopya_kontrol.csv"), index=False)
    rc = [c for c in df.columns if c.endswith("_r")]
    mc = [c for c in df.columns if c.endswith("_md5")]
    print("Korelasyon dağılımı:\n", df[rc].describe().round(2).to_string())
    dup = df[(df[rc] > CORR_THR).any(axis=1) | df[mc].any(axis=1)]
    print(f"\nKopya sayfa şüphesi ({len(dup)} yazar):\n", dup[["writer"] + rc].round(2).to_string(index=False))

    # p3 başka bir sayfanın kopyasıysa A senaryosunda sorgu referansta görünür -> test dışı
    sp_path = os.path.join(a.patches, "split.json")
    split = json.load(open(sp_path))
    excluded = dict(split.get("excluded", {}))
    for _, r in dup.iterrows():
        bad = [c[:-2] for c in rc if "p3" in c and r[c] > CORR_THR]
        if bad:
            detay = ", ".join("%s: r=%.2f" % (b, r[b + "_r"]) for b in bad)
            excluded[r.writer] = "p3 dosyası başka bir sayfanın kopyası (" + detay + ")"
    split["excluded"] = excluded
    split["test"] = [w for w in split["test"] if w not in excluded]
    json.dump(split, open(sp_path, "w"), indent=1)
    print("\nDışlanan yazarlar:", excluded)
    print("Güncel bölme:", {k: len(v) for k, v in split.items() if k != "excluded"})

    # ---- 2) Kırpma denetimi (en riskli 20 sayfa) ----
    files = [os.path.join(a.root, d, f) for d in sorted(os.listdir(a.root))
             for f in sorted(os.listdir(os.path.join(a.root, d))) if f.endswith(".tif")]
    ink = np.array(Parallel(n_jobs=-1)(delayed(_band_ink)(f) for f in tqdm(files, desc="kırpma denetimi")))
    order = np.argsort(ink)[::-1][:20]
    fig, ax = plt.subplots(5, 4, figsize=(20, 16))
    for axi, i in zip(ax.flat, order):
        g = np.array(Image.open(files[i]).convert("L"))
        H = g.shape[0]
        y0, y1 = int(0.05 * H), int(0.32 * H)
        axi.imshow(g[y0:y1], cmap="gray")
        axi.axhline(int(TOP * H) - y0, color="red", lw=2)
        axi.set_title(f"{os.path.basename(files[i])}  mürekkep={ink[i]:.3f}", fontsize=9)
        axi.axis("off")
    plt.suptitle("Kırpma denetimi (en riskli 20 sayfa): kırmızı çizginin ÜSTÜ atılır, ALTI modele girer")
    plt.tight_layout()
    out = os.path.join(a.fig, "kirpma_riskli20.png")
    plt.savefig(out, dpi=55)
    print(f"\nŞerit mürekkep oranı: medyan {np.median(ink):.4f} | en yüksek {ink.max():.4f} -> {out}")


if __name__ == "__main__":
    main()
