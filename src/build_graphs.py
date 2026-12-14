"""Yamalardan iskelet grafı çıkarır (hibrit modelin topoloji kolu için).

Her 224x224 yama için:
  1. Mürekkep ikili hâle getirilir (Otsu, yama başına) ve iskeletleştirilir (skimage).
  2. İskelet pikselleri CELL x CELL hücrelere toplanır; dolu her hücre bir DÜĞÜM olur.
     Böylece yalnızca uç/kesişim noktaları değil, çizgi boyunca örneklenmiş noktalar da düğümdür.
  3. İki hücre, iskelette 8-komşu pikseller üzerinden bağlıysa aralarında KENAR vardır
     (yani kenarlar gerçek çizgi bağlantısını izler -> harf topolojisi korunur).
  4. Düğüm özellikleri (ham; ölçek normalizasyonu modelde, artırmadan SONRA yapılır):
       y, x            : hücre ağırlık merkezi (piksel)
       n_pix           : hücredeki iskelet pikseli sayısı
       uc, kesisim     : hücrede uç nokta (derece 1) / kesişim (derece >= 3) var mı
       cos2φ, sin2φ    : yerel çizgi yönü (piksel kovaryansının ana ekseni, 2φ ile yönsüz)
       anizotropi      : yönün belirginliği (0..1)
Düğüm sayısı NMAX'ı aşarsa hücre boyu büyütülerek yeniden hesaplanır.

Çıktı: her sayfa için <out>/<yazar>_<sayfa>.npz
   nodes (n, NMAX, 8) float16, nmask (n, NMAX) bool, edges (n, EMAX, 2) int16 (-1 = boş)

Kullanım (CPU yeterli, ~2-5 dk):
    python src/build_graphs.py --patches data/patches_v1 --out data/graphs_v1 --check results/figures
"""
import argparse
import glob
import os

import numpy as np
from joblib import Parallel, delayed
from scipy.ndimage import convolve
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

NMAX, EMAX, NF = 192, 640, 8
CELLS = (8, 11, 14, 18)
K8 = np.ones((3, 3), np.uint8)
K8[1, 1] = 0
SHIFTS = [(0, 1), (1, -1), (1, 0), (1, 1)]          # her komşuluk çifti bir kez


def skeleton_of(patch):
    p = patch.astype(np.float32)
    try:
        t = threshold_otsu(p)
    except ValueError:
        t = 128
    ink = p < min(t, 200)
    if ink.sum() < 30:
        return np.zeros_like(ink)
    return skeletonize(ink)


def graph_of(sk, cell):
    H, W = sk.shape
    deg = convolve(sk.astype(np.uint8), K8, mode="constant") * sk
    rr, cc = np.nonzero(sk)
    if len(rr) == 0:
        return np.zeros((0, NF), np.float32), np.zeros((0, 2), np.int64)
    nx = (W + cell - 1) // cell
    cid = (rr // cell) * nx + (cc // cell)
    uniq, inv = np.unique(cid, return_inverse=True)
    n = len(uniq)
    cnt = np.bincount(inv, minlength=n).astype(np.float32)
    my = np.bincount(inv, rr, n) / cnt
    mx = np.bincount(inv, cc, n) / cnt
    dy, dx = rr - my[inv], cc - mx[inv]
    syy, sxx, sxy = (np.bincount(inv, dy * dy, n) / cnt, np.bincount(inv, dx * dx, n) / cnt,
                     np.bincount(inv, dx * dy, n) / cnt)
    phi2 = np.arctan2(2 * sxy, sxx - syy)                       # 2φ (yönsüz çizgi açısı)
    tr = sxx + syy
    aniso = np.where(tr > 0, np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2) / np.maximum(tr, 1e-6), 0)
    end = np.bincount(inv, (deg[rr, cc] == 1), n) > 0
    junc = np.bincount(inv, (deg[rr, cc] >= 3), n) > 0
    feats = np.stack([my, mx, cnt, end, junc, np.cos(phi2), np.sin(phi2), aniso], 1).astype(np.float32)

    # kenarlar: farklı hücrelerdeki 8-komşu iskelet pikselleri
    lab = -np.ones((H, W), np.int64)
    lab[rr, cc] = inv
    E = []
    for a, b in SHIFTS:                              # (r, c) <-> (r + a, c + b), a ∈ {0,1}
        A = lab[0:H - a, max(0, -b):W - max(0, b)]
        B = lab[a:H, max(0, b):W + min(0, b)]
        m = (A >= 0) & (B >= 0) & (A != B)
        if m.any():
            E.append(np.stack([A[m], B[m]], 1))
    if E:
        E = np.unique(np.sort(np.concatenate(E), 1), axis=0)
    else:
        E = np.zeros((0, 2), np.int64)
    return feats, E


def patch_graph(patch):
    sk = skeleton_of(patch)
    for cell in CELLS:
        f, e = graph_of(sk, cell)
        if len(f) <= NMAX and len(e) <= EMAX:
            return f, e, cell
    keep = np.argsort(-f[:, 2])[:NMAX]                           # son çare: en dolu hücreler
    remap = -np.ones(len(f), np.int64)
    remap[keep] = np.arange(len(keep))
    e = remap[e]
    e = e[(e >= 0).all(1)][:EMAX]
    return f[keep], e, CELLS[-1]


def page_graphs(path, out):
    z = np.load(path)
    x = z["x"]
    n = len(x)
    nodes = np.zeros((n, NMAX, NF), np.float16)
    nmask = np.zeros((n, NMAX), bool)
    edges = -np.ones((n, EMAX, 2), np.int16)
    stats = []
    for i in range(n):
        f, e, cell = patch_graph(x[i])
        nodes[i, :len(f)] = f
        nmask[i, :len(f)] = True
        edges[i, :len(e)] = e
        stats.append((len(f), len(e), cell))
    np.savez_compressed(os.path.join(out, os.path.basename(path)), nodes=nodes, nmask=nmask, edges=edges)
    return stats


def draw_check(patches, out_graphs, fig_dir, k=6, seed=0):
    """Graf kalitesi kontrolü: rastgele yamalar üzerine düğüm ve kenarları çizer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(os.path.join(patches, "*_p3.npz")))
    k = min(k, len(files))
    pick = rng.choice(files, k, replace=False)
    fig, axs = plt.subplots(2, k, figsize=(3 * k, 6))
    for j, f in enumerate(pick):
        x = np.load(f)["x"]
        g = np.load(os.path.join(out_graphs, os.path.basename(f)))
        i = rng.integers(len(x))
        nf, nm, ed = g["nodes"][i].astype(np.float32), g["nmask"][i], g["edges"][i]
        axs[0, j].imshow(x[i], cmap="gray")
        axs[0, j].set_title(os.path.basename(f).replace(".npz", ""), fontsize=9)
        axs[1, j].imshow(skeleton_of(x[i]), cmap="gray_r")
        for a, b in ed[(ed >= 0).all(1)]:
            axs[1, j].plot([nf[a, 1], nf[b, 1]], [nf[a, 0], nf[b, 0]], "-", c="tab:blue", lw=1)
        v = nf[nm]
        col = np.where(v[:, 4] > 0, "tab:red", np.where(v[:, 3] > 0, "tab:green", "tab:orange"))
        axs[1, j].scatter(v[:, 1], v[:, 0], s=8, c=col)
        axs[1, j].set_title(f"{nm.sum()} düğüm, {(ed >= 0).all(1).sum()} kenar", fontsize=9)
        for a in axs[:, j]:
            a.axis("off")
    fig.suptitle("İskelet grafı kontrolü (kırmızı: kesişim, yeşil: uç, turuncu: çizgi noktası)")
    fig.tight_layout()
    os.makedirs(fig_dir, exist_ok=True)
    p = os.path.join(fig_dir, "graf_kontrol.png")
    fig.savefig(p, dpi=110)
    print("Kontrol görseli:", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--out", default="data/graphs_v1")
    ap.add_argument("--check", default="results/figures", help="kontrol görselinin klasörü ('' = çizme)")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for f in glob.glob(os.path.join(a.patches, "*.npz")))
    print("Sayfa:", len(files))
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(page_graphs)(f, a.out) for f in files)
    st = np.array([s for r in res for s in r])
    print(f"Yama: {len(st)} | düğüm ort {st[:, 0].mean():.1f} (min {st[:, 0].min()}, max {st[:, 0].max()}) | "
          f"kenar ort {st[:, 1].mean():.1f} | boş graf: {(st[:, 0] == 0).sum()} | "
          f"hücre boyu dağılımı: {dict(zip(*np.unique(st[:, 2], return_counts=True)))}")
    if a.check:
        draw_check(a.patches, a.out, a.check)


if __name__ == "__main__":
    main()
