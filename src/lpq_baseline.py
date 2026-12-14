"""Temel yöntem: LPQ doku tanımlayıcısı + farklılık (dissimilarity) SVM'i.

Bertolini vd. (2014) yönteminin bu projedeki protokole uyarlanmış yeniden uygulamasıdır.

  * LPQ (Ojansivu & Heikkilä 2008): 7x7 pencere, 256 kutulu normalize histogram.
  * Farklılık çerçevesi: iki örnek arasındaki |f1 - f2| vektörü "aynı yazar / farklı yazar"
    olarak RBF-SVM ile sınıflandırılır. SVM yalnızca eğitim yazarlarıyla eğitilir; test yazarları
    hiç görülmez (yazardan bağımsız).
  * Eğitim çiftleri yalnızca doğal sayfalardan (p1, p4) kurulur; her yazardan R = 9 örnek.
  * SVM'in C değeri yalnızca doğrulama yazarlarında, kılıksız p1 -> p4 eşleştirmesiyle seçilir.
  * Tanıma: her test yazarından k = 9 referans ve 9 sorgu örneği rastgele seçilir; tüm
    sorgu-referans çiftlerinin SVM skorlarının ortalaması yazar skorudur. Rastgele seçim
    nedeniyle değerlendirme --seeds kez tekrarlanır (ortalama ± standart sapma).

İki örnek türü:
  --variant patch    : 224x224 ham yamalar (data/patches_v1)
  --variant texture  : Bertolini/Hanusiak doku blokları. Bağlantılı bileşenler boşluksuz
                       dizilerek sıkışık bir doku oluşturulur, 256x256 bloklara bölünür
                       (300 dpi, 512 piksel tuval, 128 adım). Eğitim yazarlarında yalnızca
                       örtüşmeyen bloklar kullanılır.

Kullanım (GPU önerilir; SVM skorlaması GPU'da yapılır):
    python src/lpq_baseline.py --variant patch   --patches data/patches_v1 --cache data/cache
    python src/lpq_baseline.py --variant texture --root data/firemaker/firemaker/300dpi --patches data/patches_v1 --cache data/cache
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from scipy import ndimage
from scipy.signal import convolve2d
from sklearn.svm import SVC
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev  # noqa: E402

try:
    import torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:  # torch yoksa numpy ile skorlanır
    torch, DEV = None, "cpu"


# ------------------------------------------------------------------ LPQ
def lpq(img, win=7):
    img = img.astype(np.float64)
    r = (win - 1) / 2
    x = np.arange(-r, r + 1)[np.newaxis]
    w0 = np.ones_like(x)
    w1 = np.exp(-2j * np.pi * x / win)
    w2 = np.conj(w1)
    f1 = convolve2d(convolve2d(img, w0.T, "valid"), w1, "valid")
    f2 = convolve2d(convolve2d(img, w1.T, "valid"), w0, "valid")
    f3 = convolve2d(convolve2d(img, w1.T, "valid"), w1, "valid")
    f4 = convolve2d(convolve2d(img, w1.T, "valid"), w2, "valid")
    F_ = np.dstack([f1.real, f1.imag, f2.real, f2.imag, f3.real, f3.imag, f4.real, f4.imag])
    code = ((F_ > 0) * (2 ** np.arange(8))).sum(2)
    h = np.bincount(code.ravel(), minlength=256).astype(np.float32)
    return h / h.sum()


# ------------------------------------------------------------------ Doku blokları
TOP, BOT, LEFT, RIGHT = 0.21, 0.90, 0.03, 0.97
TB, CANVAS_W, TS = 256, 512, 128
DIRS = {"p1": "p1-copy-normal", "p2": "p2-copy-upper", "p3": "p3-copy-forged", "p4": "p4-self-natural"}


def texture_canvas(path):
    from skimage.filters import threshold_otsu
    g = np.array(Image.open(path).convert("L"))
    H, W = g.shape
    g = g[int(TOP * H):int(BOT * H), int(LEFT * W):int(RIGHT * W)]
    bw = g < threshold_otsu(g)
    lab, _ = ndimage.label(bw, structure=np.ones((3, 3)))          # 8-komşuluk
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        if m.sum() < 30:                                             # toz / leke
            continue
        comps.append((g[sl][:, :CANVAS_W], m[:, :CANVAS_W]))
    lines, cur, x = [], [], 0
    for gi, m in comps:                                              # bileşenleri yan yana diz
        if x + m.shape[1] > CANVAS_W and cur:
            lines.append(cur)
            cur, x = [], 0
        cur.append((x, gi, m))
        x += m.shape[1]
    if cur:
        lines.append(cur)
    place, base = [], 0.0
    for ln in lines:                                                 # satırlar arası = ort. yükseklik
        base += np.mean([m.shape[0] for _, _, m in ln])
        for x, gi, m in ln:
            place.append((int(round(base - m.shape[0] / 2)), x, gi, m))
    y0 = min(p[0] for p in place)
    y1 = max(p[0] + p[3].shape[0] for p in place)
    canvas = np.full((y1 - y0, CANVAS_W), 255, np.uint8)
    for y, x, gi, m in place:
        y -= y0
        reg = canvas[y:y + m.shape[0], x:x + m.shape[1]]
        np.minimum(reg, np.where(m, gi, 255).astype(np.uint8), out=reg)
    return canvas


def texture_blocks(path):
    c = texture_canvas(path)
    if c.shape[0] < TB:
        c = np.pad(c, ((0, TB - c.shape[0]), (0, 0)), constant_values=255)
    xs, pos = [], []
    for r in range(0, c.shape[0] - TB + 1, TS):
        for col in range(0, CANVAS_W - TB + 1, TS):
            b = c[r:r + TB, col:col + TB]
            if (b < 200).mean() >= 0.05:
                xs.append(b)
                pos.append((r, col))
    xs = np.stack(xs) if xs else np.zeros((0, TB, TB), np.uint8)
    return xs, np.array(pos, np.int32).reshape(-1, 2)


# ------------------------------------------------------------------ Özellik çıkarma
def _feat_patch(patches, w, p):
    z = np.load(os.path.join(patches, f"{w}_{p}.npz"))
    f = np.stack([lpq(b) for b in z["x"]]) if len(z["x"]) else np.zeros((0, 256), np.float32)
    return f, z["pos"]


def _feat_texture(root, w, p, train_writer):
    x, pos = texture_blocks(os.path.join(root, DIRS[p], f"{w}0{p[1]}.tif"))
    if train_writer:                                                 # eğitimde yalnızca örtüşmeyen bloklar
        keep = (pos[:, 0] % TB == 0) & (pos[:, 1] % TB == 0)
        x, pos = x[keep], pos[keep]
    f = np.stack([lpq(b) for b in x]) if len(x) else np.zeros((0, 256), np.float32)
    return f, pos


def extract(a, split):
    cache = os.path.join(a.cache, f"lpq_{a.variant}.npz")
    trva = split["train"] + split["val"]
    jobs = [(w, p) for w in trva for p in ["p1", "p2", "p4"]] + \
           [(w, p) for w in split["test"] for p in ["p1", "p2", "p3", "p4"]]
    if os.path.exists(cache):
        z = np.load(cache)
        if all(f"{w}_{p}" in z.files for w, p in jobs):
            print("Önbellekten yüklendi:", cache)
            return ({(w, p): z[f"{w}_{p}"] for w, p in jobs},
                    {(w, p): z[f"{w}_{p}_pos"] for w, p in jobs})
    trva = set(trva)
    if a.variant == "patch":
        out = Parallel(n_jobs=-1)(delayed(_feat_patch)(a.patches, w, p) for w, p in tqdm(jobs, desc="LPQ"))
    else:
        out = Parallel(n_jobs=-1)(delayed(_feat_texture)(a.root, w, p, w in trva) for w, p in tqdm(jobs, desc="doku+LPQ"))
    F = {k: v[0] for k, v in zip(jobs, out)}
    POS = {k: v[1] for k, v in zip(jobs, out)}
    os.makedirs(a.cache, exist_ok=True)
    np.savez_compressed(cache, **{f"{w}_{p}": F[(w, p)] for w, p in jobs},
                        **{f"{w}_{p}_pos": POS[(w, p)] for w, p in jobs})
    return F, POS


# ------------------------------------------------------------------ Farklılık SVM'i
def sample(f, k, rng):
    return f if len(f) <= k else f[rng.choice(len(f), k, replace=False)]


def make_pairs(F, writers, pages, R=9, seed=0):
    rng = np.random.default_rng(seed)
    sel = {w: sample(np.concatenate([F[(w, p)] for p in pages]), R, rng) for w in writers}
    pos = [np.abs(a - b) for w in writers for i, a in enumerate(sel[w]) for b in sel[w][i + 1:]]
    neg = []
    while len(neg) < len(pos):
        w1, w2 = rng.choice(writers, 2, replace=False)
        neg.append(np.abs(sel[w1][rng.integers(len(sel[w1]))] - sel[w2][rng.integers(len(sel[w2]))]))
    return np.vstack(pos + neg).astype(np.float32), np.r_[np.ones(len(pos)), np.zeros(len(neg))]


class Scorer:
    """RBF-SVM karar fonksiyonu; GPU varsa torch ile hesaplanır."""

    def __init__(self, clf):
        self.sign = 1.0 if clf.classes_[1] == 1 else -1.0
        self.g, self.b = float(clf._gamma), float(clf.intercept_[0])
        self.sv = clf.support_vectors_.astype(np.float32)
        self.c = clf.dual_coef_[0].astype(np.float32)
        if torch is not None:
            self.tsv = torch.tensor(self.sv, device=DEV)
            self.tc = torch.tensor(self.c, device=DEV)

    def __call__(self, Z):
        if torch is not None:
            with torch.no_grad():
                Z = torch.as_tensor(Z, device=DEV)
                out = [torch.exp(-self.g * torch.cdist(Z[i:i + 16384], self.tsv).pow(2)) @ self.tc + self.b
                       for i in range(0, len(Z), 16384)]
                return self.sign * torch.cat(out).cpu().numpy()
        out, sv2 = [], (self.sv ** 2).sum(1)
        for i in range(0, len(Z), 8192):
            z = Z[i:i + 8192]
            d = np.maximum((z ** 2).sum(1)[:, None] + sv2[None] - 2 * z @ self.sv.T, 0)
            out.append(np.exp(-self.g * d) @ self.c + self.b)
        return self.sign * np.concatenate(out)


def identify(scorer, gal, qry, writers, return_ranks=False):
    """Ortalama kuralı: yazar skoru = tüm sorgu-referans çiftlerinin SVM skorlarının ortalaması.
    return_ranks=True -> ölçütler yerine yazar başına doğru sıra (eşleştirilmiş testler için)."""
    G = np.concatenate([gal[w] for w in writers]).astype(np.float32)
    seg = np.concatenate([np.full(len(gal[w]), i) for i, w in enumerate(writers)])
    cnt = np.bincount(seg, minlength=len(writers))
    S = np.zeros((len(writers), len(writers)))
    for qi, w in enumerate(writers):
        Q = np.asarray(qry[w], np.float32)
        s = scorer(np.abs(Q[:, None, :] - G[None]).reshape(-1, G.shape[1])).reshape(len(Q), len(G)).mean(0)
        S[qi] = np.bincount(seg, weights=s, minlength=len(writers)) / cnt
    r = ev.ranks_from_scores(S)
    return r if return_ranks else ev.metrics(r)


def halves_for(variant, F, POS, w):
    f, pos = F[(w, "p3")], POS[(w, "p3")]
    if variant == "texture":                                         # sol sütun / sağ sütun
        left, right = pos[:, 1] == 0, pos[:, 1] == TB
        if left.sum() and right.sum():
            return f[left], f[right]
        n = max(1, len(f) // 2)
        return f[:n], (f[n:] if len(f) > 1 else f)
    top, bot = ev.p3_halves(pos)
    return f[top], f[bot]


def run_scenarios(scorer, F, POS, writers, variant, k, rng):
    """Döner: {senaryo: yazar başına doğru sıra}"""
    nat = {w: sample(np.concatenate([F[(w, "p1")], F[(w, "p4")]]), k, rng) for w in writers}
    h = {w: halves_for(variant, F, POS, w) for w in writers}
    idr = lambda g, q: identify(scorer, g, q, writers, return_ranks=True)
    return {
        "A_dogal->kilik": idr(nat, {w: sample(F[(w, "p3")], k, rng) for w in writers}),
        "B_p1->p4": idr({w: sample(F[(w, "p1")], k, rng) for w in writers},
                        {w: sample(F[(w, "p4")], k, rng) for w in writers}),
        "C_kilik->kilik": idr({w: sample(h[w][0], k, rng) for w in writers},
                              {w: sample(h[w][1], k, rng) for w in writers}),
        "D_dogal->buyukharf": idr(nat, {w: sample(F[(w, "p2")], k, rng) for w in writers}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["patch", "texture"], default="patch")
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--root", default="data/firemaker/firemaker/300dpi")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--Cs", default="1,10,100")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--logs", default="results/logs", help="yazar başına sıraların yazılacağı klasör")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.logs, exist_ok=True)
    print("SVM skorlama cihazı:", DEV)

    split = ev.load_split(a.patches)
    TR, VA, TE = split["train"], split["val"], split["test"]
    F, POS = extract(a, split)

    # ---- C seçimi: yalnızca doğrulama yazarları, kılıksız p1 -> p4 ----
    X, y = make_pairs(F, TR, ["p1", "p4"], R=a.k)
    best = None
    for C in [float(c) for c in a.Cs.split(",")]:
        scorer = Scorer(SVC(C=C, kernel="rbf", gamma="scale").fit(X, y))
        rng = np.random.default_rng(0)
        v = identify(scorer, {w: sample(F[(w, "p1")], a.k, rng) for w in VA},
                     {w: sample(F[(w, "p4")], a.k, rng) for w in VA}, VA)["top1"]
        print(f"C={C:g}: doğrulama top1 = {v:.1f}")
        if best is None or v > best[0]:
            best = (v, C, scorer)
    print(f"Seçilen C = {best[1]:g}")

    # ---- Test: --seeds tekrar ----
    rows = []
    for s in tqdm(range(a.seeds), desc="test tekrarları"):
        ranks = run_scenarios(best[2], F, POS, TE, a.variant, a.k, np.random.default_rng(s))
        pd.DataFrame(ranks, index=pd.Index(TE, name="yazar")).to_csv(
            os.path.join(a.logs, f"ranks_lpq_{a.variant}_s{s}.csv"))
        rows += [{"senaryo": sc, "seed": s, **ev.metrics(r)} for sc, r in ranks.items()]
    R = pd.DataFrame(rows)
    name = "LPQ+SVM (ham yama)" if a.variant == "patch" else "LPQ+SVM (doku bloğu)"
    R.insert(0, "yontem", name)
    R.to_csv(os.path.join(a.out, f"baseline_lpq_{a.variant}_tekrarlar.csv"), index=False)

    S = R.groupby("senaryo")[["top1", "top5", "top10", "mrr"]].agg(["mean", "std"]).round(1)
    S = S.reindex(ev.SCENARIOS)
    S.columns = [f"{m}_{s}" for m, s in S.columns]
    S.insert(0, "yontem", name)
    S.insert(1, "C", best[1])
    path = os.path.join(a.out, f"baseline_lpq_{a.variant}.csv")
    S.to_csv(path)
    print(S.to_string())
    c = S.loc["C_kilik->kilik", "top1_mean"]
    if c > 0:
        print(f"\nA/C oranı: %{100 * S.loc['A_dogal->kilik', 'top1_mean'] / c:.1f}")
    print("Kaydedildi:", path)


if __name__ == "__main__":
    main()
