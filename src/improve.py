"""Rapor 4 – sistem iyileştirme (yeniden eğitim YOK): eğitilmiş modellerle test zamanı yöntemleri.

Yöntemler (A: doğal -> kılıklı ana senaryo; B ve D yan etki kontrolü):
  base          : Rapor 2'deki değerlendirme (sayfa ortalaması + kılık-koşullu kapı).
  undo_pair     : KILIĞI GERİ ALMA. Stil başı sorgu ile aday j arasındaki farkı ölçer (Δ_ij); sorgu sayfası
                  -Δ_ij kadar ters dönüşümle (eğim + yatay/dikey ölçek) düzeltilip yeniden gömülür.
                  (s(T_θ x) ≈ s(x) + θ eşdeğişkenliği nedeniyle θ = s̄_j - s̄_q seçilir.)
  undo_global   : Adaydan bağımsız geri alma: θ = ort_j(s̄_j) - s̄_q (tek düzeltme, demoya uygun).
  tta_mean      : Çoklu deneme (ortalama): sorgunun tüm dönüşümlü hallerinin ortalaması.
  tta_max       : Çoklu deneme (en iyi): her aday için en yüksek benzerlik veren dönüşüm.
  patchw_τ      : Kılığa göre yama ağırlıklandırma: adayın stiline yakın sorgu yamalarına daha çok ağırlık.
  ens_*         : Model birleştirme (benzerlik matrislerinin ortalaması).

Seçim kuralı: yöntem/ayar seçimi YALNIZCA doğrulama yazarlarında (eğitimde görülmeyen 20 yazar) yapılır;
test yazarlarının (148) sonuçları raporlanır ama seçimde kullanılmaz.

Ayrıca adaylardan bağımsız (mutlak) kılık ölçüleri üretir:
  disp  : sayfa içi tutarsızlık = yamaların stil tahminlerinin sayfa ortancasından ortanca uzaklığı
  atyp  : sayfanın stilinin doğal yazı dağılımına göre sıra dışılığı (Mahalanobis)

Kullanım (Colab, GPU):
  python src/improve.py --ckpt_dir /content/drive/MyDrive/rapor2_hibrit/ckpt --out results/improve
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev  # noqa: E402
import hybrid_net as hn  # noqa: E402

SH = np.round(np.linspace(-0.3, 0.3, 7), 3)          # eğim (shear) ızgarası  ≈ -17° .. +17°
LS = np.array([-0.2, 0.0, 0.2])                       # log ölçek ızgarası  ≈ %-18 .. %+22
GRID = np.array([[a, b, c, 0.0] for a in SH for b in LS for c in LS], np.float32)   # 63 dönüşüm
ZERO = int(np.where((GRID[:, :3] == 0).all(1))[0][0])


def autocast(dev):
    return torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


def n_identity(B, dev):
    z = torch.zeros(B, device=dev)
    return dict(rot=z, tx=z, ty=z, con=z, bri=z, strong=False)


@torch.no_grad()
def embed_page(net, d, dev, variants, bs=64):
    """Bir sayfa: yama düzeyi (zc, zg, s) + istenirse her dönüşüm için sayfa ortalamaları (Zc, Zg, S) [G, .]."""
    n = len(d["x"])
    zc_l, zg_l, s_l = [], [], []
    G = len(GRID) if variants else 0
    Zc = torch.zeros(G, 256, device=dev)
    Zg = torch.zeros(G, 256, device=dev)
    Sg = torch.zeros(G, 4, device=dev)
    for i in range(0, n, bs):
        items = [(d, j) for j in range(i, min(n, i + bs))]
        x, nodes, nmask, edges = hn.to_dev(items, dev)
        with autocast(dev):
            zc, zg, s = net.branches(hn.norm(x), nodes, nmask, edges)
        zc_l.append(zc.float()), zg_l.append(zg.float()), s_l.append(s.float())
        for g in range(G):
            th = torch.from_numpy(GRID[g]).to(dev)[None].expand(len(x), 4).contiguous()
            nn_ = n_identity(len(x), dev)
            xg = hn.disguise_image(x, th, nn_)
            gg = hn.disguise_graph(nodes, nmask, edges, th, nn_, 0.0) if net.arch != "cnn" else (nodes, nmask, edges)
            with autocast(dev):
                a, b, c = net.branches(hn.norm(xg), *gg)
            Zc[g] += a.float().sum(0)
            Zg[g] += b.float().sum(0)
            Sg[g] += c.float().sum(0)
    out = dict(zc=torch.cat(zc_l), zg=torch.cat(zg_l), s=torch.cat(s_l))
    if G:
        out.update(Zc=Zc / n, Zg=Zg / n, Sg=Sg / n)
    return out


def page_mean(parts):
    zc = torch.cat([p["zc"] for p in parts]).mean(0)
    zg = torch.cat([p["zg"] for p in parts]).mean(0)
    s = torch.cat([p["s"] for p in parts]).mean(0)
    return zc, zg, s


@torch.no_grad()
def pair_scores(net, Qc, Qg, Qs, Rc, Rg, Rs):
    """Q*: [C, ...] veya [C, C, ...] (aday başına farklı sorgu), R*: [C, ...] -> S [C, C]."""
    C = Rc.shape[0]
    if Qc.dim() == 2:
        Qc, Qg, Qs = Qc[:, None].expand(C, C, -1), Qg[:, None].expand(C, C, -1), Qs[:, None].expand(C, C, -1)
    delta = (Qs - Rs[None]).reshape(-1, 4)
    al = net.alpha(delta).float().view(C, C, -1)
    q = net.fuse(al, Qc, Qg)
    r = net.fuse(al, Rc[None].expand(C, C, -1), Rg[None].expand(C, C, -1))
    return (q * r).sum(-1)


def nearest_grid(theta3):
    """theta3 [..., 3] -> en yakın ızgara indeksi (kırpılmış)."""
    g = torch.from_numpy(GRID[:, :3]).to(theta3.device)
    t = torch.stack([theta3[..., 0].clamp(SH[0], SH[-1]), theta3[..., 1].clamp(LS[0], LS[-1]),
                     theta3[..., 2].clamp(LS[0], LS[-1])], -1)
    return ((t[..., None, :] - g) ** 2).sum(-1).argmin(-1)


@torch.no_grad()
def methods_for_scenario(net, refs, qs, taus):
    """refs/qs: yazar sırasıyla embed_page çıktıları (ref: sayfa listesi, q: tek sayfa). -> {yöntem: S numpy}"""
    R = [page_mean(r) for r in refs]
    Rc, Rg, Rs = (torch.stack([r[k] for r in R]) for k in range(3))
    Q = [page_mean([q]) for q in qs]
    Qc, Qg, Qs = (torch.stack([q[k] for q in Q]) for k in range(3))
    C = len(R)
    out = {"base": pair_scores(net, Qc, Qg, Qs, Rc, Rg, Rs)}

    if "Zc" in qs[0]:
        VZc = torch.stack([q["Zc"] for q in qs])       # [C, G, 256]
        VZg = torch.stack([q["Zg"] for q in qs])
        VS = torch.stack([q["Sg"] for q in qs])        # [C, G, 4]
        ar = torch.arange(C, device=Rc.device)
        # kılığı geri alma, aday başına: θ_ij = s̄_j - s̄_q,i
        gi = nearest_grid((Rs[None, :, :3] - Qs[:, None, :3]))          # [C, C]
        out["undo_pair"] = pair_scores(net, VZc[ar[:, None], gi], VZg[ar[:, None], gi], VS[ar[:, None], gi], Rc, Rg, Rs)
        # adaydan bağımsız geri alma: θ_i = ort(s̄_ref) - s̄_q,i
        g0 = nearest_grid(Rs[:, :3].mean(0)[None] - Qs[:, :3])          # [C]
        out["undo_global"] = pair_scores(net, VZc[ar, g0], VZg[ar, g0], VS[ar, g0], Rc, Rg, Rs)
        # çoklu deneme
        out["tta_mean"] = pair_scores(net, VZc.mean(1), VZg.mean(1), Qs, Rc, Rg, Rs)
        Smax = torch.full((C, C), -9.0, device=Rc.device)
        for g in range(VZc.shape[1]):
            Smax = torch.maximum(Smax, pair_scores(net, VZc[:, g], VZg[:, g], VS[:, g], Rc, Rg, Rs))
        out["tta_max"] = Smax

    # kılığa göre yama ağırlıklandırma (aday başına)
    for tau in taus:
        Pc, Pg, Ps = [], [], []
        for q in qs:
            dist = ((q["s"][None, :, :3] - Rs[:, None, :3]) ** 2).sum(-1)       # [C, n]
            w = torch.softmax(-dist / tau, dim=1)
            Pc.append(w @ q["zc"]), Pg.append(w @ q["zg"]), Ps.append(w @ q["s"])
        out[f"patchw_{tau:g}"] = pair_scores(net, torch.stack(Pc), torch.stack(Pg), torch.stack(Ps), Rc, Rg, Rs)
    return {k: v.cpu().numpy() for k, v in out.items()}


def disguise_absolute(page_emb, ref_s_bar, own):
    """Adaydan bağımsız kılık ölçüleri. page_emb: embed_page çıktısı; ref_s_bar: [C, 4] doğal sayfa stilleri;
    own: yazarın kendi indeksi (sıra dışılık hesabında kendi doğal sayfaları dışarıda bırakılır)."""
    s = page_emb["s"][:, :3].cpu().numpy()
    disp = float(np.median(np.linalg.norm(s - np.median(s, 0), axis=1)))
    others = np.delete(ref_s_bar[:, :3], own, axis=0)
    mu = others.mean(0)
    cov = np.cov(others.T) + 1e-6 * np.eye(3)
    d = s.mean(0) - mu
    atyp = float(np.sqrt(d @ np.linalg.solve(cov, d)))
    return disp, atyp


def boot_mrr(r_a, r_b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = 1.0 / np.asarray(r_a), 1.0 / np.asarray(r_b)
    idx = rng.integers(0, len(a), (n, len(a)))
    diff = (b[idx] - a[idx]).mean(1) * 100
    return float((b - a).mean() * 100), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)), \
        float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--models", default="hib_kapi_kilik_s1,hib_kapi_kilik_s2,hib_cnn_s1,hib_cnn_s2")
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--graphs", default="data/graphs_v1")
    ap.add_argument("--out", default="results/improve")
    ap.add_argument("--taus", default="0.01,0.03,0.1")
    ap.add_argument("--quick", action="store_true", help="deneme: az yazar")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    taus = [float(t) for t in a.taus.split(",")]
    split = ev.load_split(a.patches)
    VA, TE = list(split["val"]), list(split["test"])
    if a.quick:
        VA, TE = VA[:3], TE[:4]
    D = hn.load_all(a.patches, a.graphs, VA + TE, ["p1", "p2", "p3", "p4"])
    print(f"Cihaz: {dev} | doğrulama {len(VA)} yazar, test {len(TE)} yazar | ızgara {len(GRID)} dönüşüm")

    # senaryo: (ref sayfaları, sorgu sayfası, dönüşüm denensin mi)
    SC = {"A_dogal->kilik": (["p1", "p4"], "p3"), "B_p1->p4": (["p1"], "p4"), "D_dogal->buyukharf": (["p1", "p4"], "p2")}
    rows, S_keep, R_keep, absrows = [], {}, {}, []
    for mname in a.models.split(","):
        f = os.path.join(a.ckpt_dir, mname + ".pt")
        if not os.path.exists(f):
            print("YOK, atlandı:", f)
            continue
        arch = re.match(r"hib_(.+)_s\d+", mname).group(1)
        net = hn.HybridNet(arch).to(dev)
        net.load_state_dict(torch.load(f, map_location=dev))
        net.eval()
        t0 = time.time()
        for spl, W in (("val", VA), ("test", TE)):
            E = {}
            for w in W:
                for p in ["p1", "p4", "p2", "p3"]:
                    var = (p == "p3") or (spl == "test" and p in ("p4", "p2"))
                    E[(w, p)] = embed_page(net, D[(w, p)], dev, variants=var)
            for sc, (rp, qp) in SC.items():
                if spl == "val" and sc != "A_dogal->kilik":
                    continue
                Sm = methods_for_scenario(net, [[E[(w, p)] for p in rp] for w in W], [E[(w, qp)] for w in W], taus)
                for meth, S in Sm.items():
                    rk = ev.ranks_from_scores(S)
                    rows.append(dict(model=mname, yontem=meth, bolum=spl, senaryo=sc, **ev.metrics(rk)))
                    S_keep[(mname, meth, spl, sc)] = S
                    R_keep[(mname, meth, spl, sc)] = rk
            if spl == "test" and arch == "kapi_kilik":
                ref_s = np.stack([page_mean([E[(w, "p1")], E[(w, "p4")]])[2].cpu().numpy() for w in W])
                for i, w in enumerate(W):
                    r = dict(model=mname, yazar=w)
                    for p in ("p3", "p4", "p2"):
                        r[f"disp_{p}"], r[f"atyp_{p}"] = disguise_absolute(E[(w, p)], ref_s, i)
                    absrows.append(r)
        print(f"{mname}: {(time.time() - t0) / 60:.1f} dk")
        del net
        torch.cuda.empty_cache() if dev.type == "cuda" else None

    # model birleştirme (benzerlik ortalaması)
    groups = {"ens_kapi": [m for m in a.models.split(",") if "kapi" in m],
              "ens_cnn": [m for m in a.models.split(",") if "cnn" in m],
              "ens_hepsi": a.models.split(",")}
    keys = sorted({(k[1], k[2], k[3]) for k in S_keep})
    for gname, ms in groups.items():
        for meth, spl, sc in keys:
            mats = [S_keep[(m, meth, spl, sc)] for m in ms if (m, meth, spl, sc) in S_keep]
            if len(mats) < 2:
                continue
            S = np.mean(mats, 0)
            rk = ev.ranks_from_scores(S)
            rows.append(dict(model=gname, yontem=meth, bolum=spl, senaryo=sc, **ev.metrics(rk)))
            S_keep[(gname, meth, spl, sc)] = S
            R_keep[(gname, meth, spl, sc)] = rk

    if not rows:
        raise SystemExit("Hiç model bulunamadı: --ckpt_dir yolunu kontrol et (içinde hib_*_s*.pt olmalı)")
    T = pd.DataFrame(rows).round(1)
    T.to_csv(os.path.join(a.out, "iyilestirme_tum.csv"), index=False)

    # ---- SEÇİM: yalnız doğrulama (A, MRR); referans: aynı modelin base'i
    V = T[(T.bolum == "val") & (T.senaryo == "A_dogal->kilik")]
    best = V.sort_values(["mrr", "top10"], ascending=False).iloc[0]
    sel = (best.model, best.yontem)
    print("\n=== DOĞRULAMADA SEÇİLEN (A, MRR):", sel, f"val MRR {best.mrr} | Top-10 {best.top10}")

    # ---- test tablosu: A senaryosu, her model/yöntem
    A = T[(T.bolum == "test") & (T.senaryo == "A_dogal->kilik")].pivot_table(index=["model", "yontem"], values=["top1", "top10", "mrr"])
    A = A[["top1", "top10", "mrr"]].sort_values("mrr", ascending=False)
    A.to_csv(os.path.join(a.out, "test_A_ozet.csv"))
    pd.set_option("display.width", 200)
    print("\n=== TEST, A (doğal -> kılıklı) – tüm yöntemler ===")
    print(A.to_string())

    # ---- yan etki kontrolü (B, D) seçilen yöntem ve base
    for sc in ("B_p1->p4", "D_dogal->buyukharf"):
        for meth in ("base", sel[1]):
            k = (sel[0], meth, "test", sc)
            if k in R_keep:
                print(f"{sc:20s} {sel[0]:18s} {meth:12s}", {m: round(v, 1) for m, v in ev.metrics(R_keep[k]).items()})

    # ---- istatistik: seçilen vs Rapor 2 tek modeli (hib_kapi_kilik_s1 base) ve vs aynı model base
    lines = []
    refs = [("hib_kapi_kilik_s1", "base"), (sel[0], "base"), ("hib_cnn_s1", "base")]
    for rm in refs:
        ka, kb = (rm[0], rm[1], "test", "A_dogal->kilik"), (sel[0], sel[1], "test", "A_dogal->kilik")
        if ka in R_keep and kb in R_keep and ka != kb:
            d, lo, hi, p = boot_mrr(R_keep[ka], R_keep[kb])
            lines.append(f"{sel[0]}/{sel[1]} - {rm[0]}/{rm[1]}: ΔMRR {d:+.1f} [{lo:+.1f}, {hi:+.1f}] p={p:.4f}")
    print("\n=== Eşleştirilmiş bootstrap (A, test, MRR farkı) ===")
    print("\n".join(lines))
    with open(os.path.join(a.out, "secim_ve_test.txt"), "w") as fh:
        fh.write(f"Doğrulamada seçilen: {sel}  (val MRR {best.mrr}, Top-10 {best.top10})\n")
        fh.write("\n".join(lines) + "\n")

    # ---- dosyalar: sıralar ve LR için skor matrisleri
    Rk = pd.DataFrame({f"{m}|{y}": R_keep[(m, y, "test", "A_dogal->kilik")] for (m, y, s, c) in R_keep
                       if s == "test" and c == "A_dogal->kilik"}, index=pd.Index(TE, name="yazar"))
    Rk.to_csv(os.path.join(a.out, "ranks_test_A.csv"))
    for name, key in (("secilen", sel), ("rapor2", ("hib_kapi_kilik_s1", "base"))):
        if (key[0], key[1], "test", "A_dogal->kilik") in S_keep:
            np.savez_compressed(os.path.join(a.out, f"skor_hib_{name}_s0.npz"), yazarlar=np.array(TE),
                                **{sc: S_keep[(key[0], key[1], "test", sc)] for sc in SC if (key[0], key[1], "test", sc) in S_keep})
    if absrows:
        Ab = pd.DataFrame(absrows)
        Ab.to_csv(os.path.join(a.out, "kilik_mutlak.csv"), index=False)
        from sklearn.metrics import roc_auc_score
        for m, g in Ab.groupby("model"):
            for k in ("disp", "atyp"):
                y = np.r_[np.ones(len(g)), np.zeros(len(g))]
                print(f"Kılıklı sayfayı doğal sayfadan ayırma AUC ({m}, {k}): "
                      f"{roc_auc_score(y, np.r_[g[f'{k}_p3'], g[f'{k}_p4']]):.3f}")
    print("\nÇıktılar:", a.out)


if __name__ == "__main__":
    main()
