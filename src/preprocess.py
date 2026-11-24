"""Firemaker sayfalarını kırpar ve 224x224 yamalara böler.

Her sayfa için:
  1. Başlık (%21) ve alt bilgi (%10) kırpılır. Başlıkta yazarın elle yazdığı doğum
     tarihi ve cinsiyet kutuları bulunur; bunlar modele GİRMEZ (KVKK + sızıntı önlemi).
  2. Sol/sağ %3'lük tarama kenarı atılır.
  3. 150 dpi'a indirilir, mürekkep bölgesine kırpılır.
  4. 224x224 yamalar %50 örtüşmeyle çıkarılır; mürekkebi %2'den az olan yamalar atılır.

Çıktı: <out>/<yazar>_<sayfa>.npz  (x: yamalar uint8, pos: yamanın (y, x) konumu)
       <out>/meta.csv              (yazar, sayfa, yama sayısı)

Kullanım:
    python src/preprocess.py --root data/firemaker/firemaker/300dpi --out data/patches_v1
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from tqdm.auto import tqdm

TOP, BOT, LEFT, RIGHT = 0.21, 0.90, 0.03, 0.97
SCALE, P, STRIDE = 0.5, 224, 112
INK_THR, MIN_INK = 200, 0.02
PAGES = {"p1-copy-normal": "p1", "p2-copy-upper": "p2",
         "p3-copy-forged": "p3", "p4-self-natural": "p4"}


def body(path):
    g = Image.open(path).convert("L")
    W, H = g.size
    g = g.crop((int(LEFT * W), int(TOP * H), int(RIGHT * W), int(BOT * H)))
    g = g.resize((int(g.width * SCALE), int(g.height * SCALE)), Image.LANCZOS)
    a = np.array(g)
    ink = a < INK_THR
    rows = np.where(ink.sum(1) > 15)[0]
    cols = np.where(ink.sum(0) > 15)[0]
    if len(rows) == 0:
        return a
    m = 10
    return a[max(rows[0] - m, 0):rows[-1] + m, max(cols[0] - m, 0):cols[-1] + m]


def to_patches(a):
    H, W = a.shape
    if H < P or W < P:
        a = np.pad(a, ((0, max(0, P - H)), (0, max(0, P - W))), constant_values=255)
        H, W = a.shape
    xs, pos = [], []
    for y in range(0, H - P + 1, STRIDE):
        for x in range(0, W - P + 1, STRIDE):
            t = a[y:y + P, x:x + P]
            if (t < INK_THR).mean() >= MIN_INK:
                xs.append(t)
                pos.append((y, x))
    xs = np.stack(xs) if xs else np.zeros((0, P, P), np.uint8)
    return xs, np.array(pos, dtype=np.int32).reshape(-1, 2)


def job(root, out, d, f):
    w, pg = f[:3], PAGES[d]
    xs, pos = to_patches(body(os.path.join(root, d, f)))
    np.savez_compressed(os.path.join(out, f"{w}_{pg}.npz"), x=xs, pos=pos)
    return {"writer": w, "page": pg, "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/firemaker/firemaker/300dpi")
    ap.add_argument("--out", default="data/patches_v1")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    jobs = [(d, f) for d in PAGES for f in sorted(os.listdir(os.path.join(a.root, d))) if f.endswith(".tif")]
    meta = Parallel(n_jobs=a.jobs)(delayed(job)(a.root, a.out, d, f) for d, f in tqdm(jobs))
    df = pd.DataFrame(meta).sort_values(["page", "writer"])
    df.to_csv(os.path.join(a.out, "meta.csv"), index=False)
    print(df.groupby("page").n.describe().round(1))


if __name__ == "__main__":
    main()
