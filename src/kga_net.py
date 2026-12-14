"""KGA-Net: Kılık Geri Alma Ağı (H3, önerilen model).

Fikir
-----
Mevcut yaklaşımlar kılığa yalnızca "dayanmaya" çalışır. KGA-Net kılığı AÇIKÇA modeller:

1. İki başlı ağ (ortak ResNet18 omurga):
   - yazar başı  z(x) : 256-b, L2-normalize, kılıktan bağımsız yazar gömmesi (SupCon)
   - stil başı   s(x) : 4-b geometrik stil koordinatı (eğim, yatay ölçek, dikey ölçek, kalem kalınlığı)
2. Eşdeğişkenlik (equivariance) kaybı: aynı yamanın iki görünümü T1(x), T2(x) için
       s(T2 x) - s(T1 x) = θ(T2) - θ(T1)
   θ = (eğim, log yatay ölçek, log dikey ölçek, kalınlık). Böylece s, kılık dönüşümlerinin
   TOPLAMSAL olarak etkidiği bir koordinat sistemi öğrenir; iki sayfanın stil ortalamaları
   farkı, aralarındaki göreli kılığı (Δθ) verir. Eğitimde gerçek kılıklı sayfa (p3) YOKTUR;
   kılık, parametresi bilinen benzetimle (eğim/ölçek/kalem/bağlantı kopukluğu) üretilir.
3. Kılık-Koşullu Geri Alma Modülü (KKGM, öğrenilen):
       h' = h + g(h, Δ)
   Omurga özelliğini (h, 512-b) ve göreli kılık vektörünü (Δ, 4-b) alır; FiLM koşullandırmalı
   artık (residual) bir MLP ile kılığı ÖĞRENEREK geri alır. Modül adaya yalnızca 4 sayılık kılık
   farkı üzerinden koşullanır, adayın kimlik bilgisini görmez; dolayısıyla bir sorguyu keyfi
   bir adaya "benzetemez". Eğitim: bozulmuş görünümün geri alınmış gömmesi, aynı yamanın doğal
   görünümünün gömmesine yaklaştırılır (geri alma tutarlılık kaybı) ve SupCon'a katılır.
   Koşul vektörü olarak yarı yarıya gerçek Δθ, yarı yarıya stil başının tahmini kullanılır
   (testte yalnızca tahmin vardır).
4. Test anında kılığı geri alma: sorgu belgesi her aday yazarla karşılaştırılırken
       Δ = s̄(sorgu) - s̄(adayın referansı)
   tahmin edilir, sorgu yamalarına -Δ dönüşümü uygulanır (yani aday "kılık yaptıysa"
   kılığı geri alınır) ve yazar gömmeleri öyle karşılaştırılır. Hesap için -Δ, sabit bir
   ızgaraya yuvarlanır (eğim 7 x dikey ölçek 5 = 35 dönüşüm). Bu "elle geri alma" ablasyondur;
   asıl skor KKGM ile özellik uzayında, aday başına Δ ile hesaplanır.
5. Açıklanabilir çıktı: her test yazarı için tahmini kılık (Δeğim, Δboyut, Δkalınlık)
   kaydedilir; bu tahminler insan etiketleriyle (results/labels) karşılaştırılabilir.

Değerlendirme baseline'larla aynı src/evaluate.py senaryolarıyla yapılır (148 test yazarı);
test edilen model her zaman SON adım modelidir.

Kullanım (Kaggle T4, seed başına ~35-45 dk):
    python src/kga_net.py --patches data/patches_v1 --seeds 0,1,2
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev  # noqa: E402
from train_model import TRAIN_PAGES, make_batch, norm, supcon, val_score  # noqa: E402

HP = dict(steps=4000, P=16, K=9, lr=3e-4, temp=0.1, w_eq=1.0, w_undo=1.0, log_every=1000)
SH_GRID = np.linspace(-0.5, 0.5, 7)          # test anı geri alma ızgarası: eğim
LY_GRID = np.linspace(-0.3, 0.3, 5)          # dikey ölçek (log)
STYLE_NAMES = ["egim", "log_yatay_olcek", "log_dikey_olcek", "kalinlik"]


# ----------------------------------------------------------------------------- model
class UndoModule(nn.Module):
    """KKGM: h' = h + W2 · ReLU( (1+γ(Δ)) ⊙ LN(W1 h) + β(Δ) ).  Son katman sıfırla başlar (başta özdeşlik)."""
    def __init__(self, d=512, hid=512):
        super().__init__()
        self.w1, self.ln = nn.Linear(d, hid), nn.LayerNorm(hid)
        self.film = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2 * hid))
        self.w2 = nn.Linear(hid, d)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, h, delta):
        g, b = self.film(delta).chunk(2, -1)
        return h + self.w2(F.relu((1 + g) * self.ln(self.w1(h)) + b))


class KGANet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = timm.create_model("resnet18", pretrained=True, num_classes=0, in_chans=1)
        self.proj = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256))
        self.style = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 4))
        self.undo = UndoModule()

    def embed_h(self, h):
        return F.normalize(self.proj(h), dim=1)

    def both(self, x):
        h = self.bb(x)
        return self.embed_h(h), self.style(h)

    def all3(self, x):
        h = self.bb(x)
        return h, self.embed_h(h), self.style(h)

    def forward(self, x):                    # train_model.val_score / embed_pages ile uyumlu
        return self.both(x)[0]


# ----------------------------------------------------------------------------- parametreli kılık
def sample_theta(B, strong, dev):
    """θ = (eğim, log sx, log sy, kalınlık∈{-1,0,1}) ve parametre dışı rahatsızlıklar."""
    u = lambda a: (torch.rand(B, device=dev) * 2 - 1) * a
    if strong:
        th = torch.stack([u(0.5), u(0.3), u(0.3),
                          torch.randint(-1, 2, (B,), device=dev).float()], 1)
    else:
        th = torch.stack([u(0.05), u(0.05), u(0.05), torch.zeros(B, device=dev)], 1)
    nuis = dict(rot=u(0.10 if strong else 0.03), tx=u(0.1), ty=u(0.1),
                con=u(0.2), bri=u(0.1), gaps=strong)
    return th, nuis


def warp(x, th, rot=None, tx=None, ty=None):
    """x: (B,1,H,W) [0,1] mürekkep koyu. Geometri + kalem kalınlığı θ'ya göre uygulanır."""
    B, dev = x.shape[0], x.device
    sx, sy, sh = th[:, 1].exp(), th[:, 2].exp(), th[:, 0]
    rot = torch.zeros(B, device=dev) if rot is None else rot
    c, s = torch.cos(rot), torch.sin(rot)
    A = torch.zeros(B, 2, 3, device=dev)
    A[:, 0, 0] = c * sx
    A[:, 0, 1] = c * sh - s * sy
    A[:, 1, 0] = s * sx
    A[:, 1, 1] = s * sh + c * sy
    if tx is not None:
        A[:, 0, 2], A[:, 1, 2] = tx, ty
    ink = F.grid_sample(1 - x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)
    t = th[:, 3].view(B, 1, 1, 1)
    thick, thin = F.max_pool2d(ink, 3, 1, 1), -F.max_pool2d(-ink, 3, 1, 1)
    ink = torch.where(t > 0.5, thick, torch.where(t < -0.5, thin, ink))
    return ink


def disguise(x, strong):
    th, n = sample_theta(x.shape[0], strong, x.device)
    ink = warp(x, th, n["rot"], n["tx"], n["ty"])
    if n["gaps"]:                                    # bağlantı kopukluğu benzetimi: dar dikey boşluklar
        B, _, H, W = ink.shape
        keep = torch.rand(B, 1, 1, device=x.device) < 0.5
        cols = torch.rand(B, 1, W, device=x.device) < 0.025
        cols = cols | torch.roll(cols, 1, 2) | torch.roll(cols, 2, 2)
        ink = ink * (~(cols & keep)).float().unsqueeze(2).expand(B, 1, H, W)
    y = 1 - ink
    y = (y - 0.5) * (1 + n["con"].view(-1, 1, 1, 1)) + 0.5 + n["bri"].view(-1, 1, 1, 1)
    return y.clamp(0, 1), th


# ----------------------------------------------------------------------------- eğitim
def train(seed, data, a, dev):
    cfg = dict(HP)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    Dtr, Dva, Dte, TR, VA, TE = data
    net = KGANet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    log, t0 = [], time.time()
    for step in tqdm(range(1, cfg["steps"] + 1), desc=f"kga_s{seed}"):
        x, yw, _ = make_batch(Dtr, TR, rng, cfg["P"], cfg["K"], dev)
        x1, th1 = disguise(x, strong=False)          # neredeyse doğal görünüm
        x2, th2 = disguise(x, strong=True)           # kılık benzetimi (parametresi bilinen)
        n = len(x)
        with torch.autocast("cuda", dtype=torch.float16):
            h, z, s = net.all3(norm(torch.cat([x1, x2])))
            z, s = z.float(), s.float()
            # KKGM koşulu: yarı gerçek Δθ, yarı stil başının tahmini (testte yalnızca tahmin var)
            d_true, d_est = th2 - th1, (s[n:] - s[:n]).detach()
            use_true = (torch.rand(n, 1, device=dev) < 0.5).float()
            delta = use_true * d_true + (1 - use_true) * d_est
            zu = net.embed_h(net.undo(h[n:].float(), delta)).float()      # geri alınmış kılıklı görünüm
        loss_c = supcon(torch.cat([z, zu]), torch.cat([yw, yw, yw]), cfg["temp"])
        loss_eq = F.smooth_l1_loss(s[n:] - s[:n], d_true, beta=0.05)
        loss_undo = (1 - (zu * z[:n].detach()).sum(1)).mean()          # geri alma tutarlılık kaybı
        loss = loss_c + cfg["w_eq"] * loss_eq + cfg["w_undo"] * loss_undo
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % cfg["log_every"] == 0:
            log.append({"step": step, "loss_c": loss_c.item(), "loss_eq": loss_eq.item(), "loss_undo": loss_undo.item(),
                        "val_mrr": val_score(net, Dva, VA, dev), "eq_hata_val": eq_error(net, Dva, dev),
                        "dk": (time.time() - t0) / 60})
            print(log[-1])
    return net, log


@torch.no_grad()
def eq_error(net, Dva, dev, n=512, seed=7):
    """Doğrulama yamalarında bilinen kılık parametresinin ortalama mutlak tahmin hatası (boyut başına)."""
    net.eval()
    g = np.random.default_rng(seed)
    keys = list(Dva)
    xs = [Dva[keys[g.integers(len(keys))]][0] for _ in range(n)]
    x = torch.from_numpy(np.stack([a[g.integers(len(a))] for a in xs])).to(dev).float().div(255).unsqueeze(1)
    torch.manual_seed(seed)
    x1, t1 = disguise(x, False)
    x2, t2 = disguise(x, True)
    with torch.autocast("cuda", dtype=torch.float16):
        s1, s2 = net.both(norm(x1))[1].float(), net.both(norm(x2))[1].float()
    net.train()
    err = ((s2 - s1) - (t2 - t1)).abs().mean(0).cpu().numpy()
    return {k: round(float(v), 3) for k, v in zip(STYLE_NAMES, err)}


# ----------------------------------------------------------------------------- test (geri almalı)
@torch.no_grad()
def embed_all(net, pages, dev, grid_pages, bs=256):
    """Döner: Z[(w,p)] (n,256), S[(w,p)] (n,4), H[(w,p)] (n,512) omurga özelliği,
    ZG[(w,p)] (G,n,256) yalnızca grid_pages için (elle geri alma ızgarası)."""
    net.eval()
    grid = [(sh, ly) for sh in SH_GRID for ly in LY_GRID]
    Z, S, H, ZG = {}, {}, {}, {}
    for (w, p), (x, _) in tqdm(pages.items(), desc="gömme + geri alma ızgarası"):
        zs, ss, hs, zg = [], [], [], []
        for i in range(0, len(x), bs):
            b = torch.from_numpy(x[i:i + bs]).to(dev).float().div(255).unsqueeze(1)
            with torch.autocast("cuda", dtype=torch.float16):
                h, z, s = net.all3(norm(b))
            zs.append(z.float().cpu())
            ss.append(s.float().cpu())
            hs.append(h.float().cpu())
            if p in grid_pages:
                row = []
                for sh, ly in grid:
                    th = torch.tensor([[sh, 0.0, ly, 0.0]], device=dev).expand(len(b), 4)
                    with torch.autocast("cuda", dtype=torch.float16):
                        row.append(net(norm(1 - warp(b, th))).float().cpu())
                zg.append(torch.stack(row))
        Z[(w, p)], S[(w, p)], H[(w, p)] = torch.cat(zs).numpy(), torch.cat(ss).numpy(), torch.cat(hs).numpy()
        if p in grid_pages:
            ZG[(w, p)] = torch.cat(zg, 1).numpy()
    net.train()
    return Z, S, H, ZG


def nearest_grid(neg_delta):
    """-Δ (eğim, dikey ölçek) -> ızgara indeksi."""
    i = np.abs(SH_GRID[:, None] - np.clip(neg_delta[:, 0], SH_GRID[0], SH_GRID[-1])[None]).argmin(0)
    j = np.abs(LY_GRID[:, None] - np.clip(neg_delta[:, 1], LY_GRID[0], LY_GRID[-1])[None]).argmin(0)
    return i * len(LY_GRID) + j


def l2n(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


@torch.no_grad()
def kga_ranks(net, Z, S, H, ZG, pages, writers, dev):
    """Her senaryo için üç skor:
       'ham'    : geri almasız (yalnızca kılıktan bağımsız gömme)
       'izgara' : elle geri alma (görüntüye aday-özel -Δ geometrik dönüşüm, ızgara)  [ablasyon]
       'kkgm'   : öğrenilen Kılık-Koşullu Geri Alma Modülü ile aday-özel geri alma   [asıl model]"""
    net.eval()
    sets = ev.scenario_sets(pages, writers)
    out = {}
    for sc, d in sets.items():
        cat = lambda D, parts, w: np.concatenate([D[(w, p)][idx] for p, idx in parts])
        Rz = l2n(np.stack([cat(Z, d[w][0], w).mean(0) for w in writers]))
        Rs = np.stack([cat(S, d[w][0], w).mean(0) for w in writers])
        Qz = l2n(np.stack([cat(Z, d[w][1], w).mean(0) for w in writers]))
        Qs = np.stack([cat(S, d[w][1], w).mean(0) for w in writers])
        # Qg[i, g] : i. sorgunun g. ızgara dönüşümüyle geri alınmış sayfa vektörü
        Qg = l2n(np.stack([np.concatenate([ZG[(w, p)][:, idx] for p, idx in d[w][1]], 1).mean(1)
                           for w in writers]))
        S_raw = Qz @ Rz.T
        S_inv = np.zeros_like(S_raw)
        S_mod = np.zeros_like(S_raw)
        Rz_t = torch.from_numpy(Rz).to(dev)
        for i, w in enumerate(writers):
            delta = Qs[i][None] - Rs                                   # (aday, 4): "bu aday yazdıysa kılık"
            g = nearest_grid(-delta[:, [0, 2]])                        # eğim, dikey ölçek
            S_inv[i] = (Qg[i, g] * Rz).sum(1)
            hq = torch.from_numpy(cat(H, d[w][1], w)).to(dev)          # (n, 512) sorgu yamaları
            dt = torch.from_numpy(delta.astype(np.float32)).to(dev)   # (C, 4)
            n, C = len(hq), len(dt)
            hu = net.undo(hq[None].expand(C, n, 512).reshape(-1, 512),
                          dt[:, None].expand(C, n, 4).reshape(-1, 4))
            zu = F.normalize(net.embed_h(hu).view(C, n, -1).mean(1), dim=1)   # aday başına geri alınmış sayfa vektörü
            S_mod[i] = (zu * Rz_t).sum(1).cpu().numpy()
        out[sc] = {"ham": ev.ranks_from_scores(S_raw), "izgara": ev.ranks_from_scores(S_inv),
                   "kkgm": ev.ranks_from_scores(S_mod),
                   "_skor": {"ham": S_raw, "izgara": S_inv, "kkgm": S_mod}}
    net.train()
    return out


@torch.no_grad()
def style_diagnostics(net, pages, writers, dev, n_per=8, seed=11):
    """Stil başının bilinen sentetik kılığı ne kadar doğru ölçtüğü (test yazarlarının DOĞAL sayfaları,
    p3 kullanılmaz): parametre başına MAE ve Pearson korelasyonu."""
    net.eval()
    g = np.random.default_rng(seed)
    xs = []
    for w in writers:
        for p in ("p1", "p4"):
            a = pages[(w, p)][0]
            xs.append(a[g.permutation(len(a))[:n_per // 2]])
    x = torch.from_numpy(np.concatenate(xs)).float().div(255).unsqueeze(1)
    torch.manual_seed(seed)
    P, T = [], []
    for i in range(0, len(x), 256):
        b = x[i:i + 256].to(dev)
        b1, t1 = disguise(b, False)
        b2, t2 = disguise(b, True)
        with torch.autocast("cuda", dtype=torch.float16):
            s1, s2 = net.both(norm(b1))[1].float(), net.both(norm(b2))[1].float()
        P.append((s2 - s1).cpu())
        T.append((t2 - t1).cpu())
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    net.train()
    rows = [{"parametre": k, "MAE": float(np.abs(P[:, j] - T[:, j]).mean()),
             "pearson_r": float(np.corrcoef(P[:, j], T[:, j])[0, 1]), "n_yama": len(P)}
            for j, k in enumerate(STYLE_NAMES)]
    return pd.DataFrame(rows)


def disguise_estimates(S, writers):
    """Her test yazarı için tahmini kılık: s̄(p3) - s̄(p1+p4)."""
    rows = []
    for w in writers:
        nat = np.concatenate([S[(w, "p1")], S[(w, "p4")]]).mean(0)
        dis = S[(w, "p3")].mean(0)
        rows.append({"yazar": w, **{f"d_{k}": float(v) for k, v in zip(STYLE_NAMES, dis - nat)}})
    return pd.DataFrame(rows).set_index("yazar")


# ----------------------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--logs", default="results/logs")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--steps", type=int, default=HP["steps"])
    ap.add_argument("--w_eq", type=float, default=HP["w_eq"])
    ap.add_argument("--w_undo", type=float, default=HP["w_undo"])
    a = ap.parse_args()
    HP["steps"], HP["w_eq"], HP["w_undo"] = a.steps, a.w_eq, a.w_undo
    for d in (a.out, a.logs, a.ckpt):
        os.makedirs(d, exist_ok=True)
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    split = ev.load_split(a.patches)
    TR, VA, TE = split["train"], split["val"], split["test"]
    data = (ev.load_pages(a.patches, TR, TRAIN_PAGES), ev.load_pages(a.patches, VA, TRAIN_PAGES),
            ev.load_pages(a.patches, TE, ["p1", "p2", "p3", "p4"]), TR, VA, TE)
    Dte = data[2]
    print(f"Yazar: eğitim {len(TR)}, doğrulama {len(VA)}, test {len(TE)}")

    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        f = os.path.join(a.logs, f"sonuc_kga_s{seed}.csv")
        if os.path.exists(f):
            print("atlandı (zaten var):", f)
            rows.append(pd.read_csv(f, index_col=0))
            continue
        net, log = train(seed, data, a, dev)
        torch.save(net.state_dict(), os.path.join(a.ckpt, f"kga_s{seed}.pt"))
        pd.DataFrame(log).to_csv(os.path.join(a.logs, f"log_kga_s{seed}.csv"), index=False)

        Z, S, H, ZG = embed_all(net, Dte, dev, grid_pages={"p2", "p3", "p4"})
        R = kga_ranks(net, Z, S, H, ZG, Dte, TE, dev)
        disguise_estimates(S, TE).round(4).to_csv(os.path.join(a.logs, f"kga_kilik_tahmin_s{seed}.csv"))
        diag = style_diagnostics(net, Dte, TE, dev)
        diag.round(4).to_csv(os.path.join(a.logs, f"kga_stil_tani_s{seed}.csv"), index=False)
        print("Stil başı tanılama (sentetik kılık, test yazarlarının doğal sayfaları):\n", diag.round(3).to_string(index=False))
        np.savez_compressed(os.path.join(a.logs, f"kga_skorlar_s{seed}.npz"), yazarlar=np.array(TE),
                            **{f"{sc}|{v}": R[sc]["_skor"][v] for sc in ev.SCENARIOS for v in R[sc]["_skor"]})
        res = []
        for variant, name in [("ham", "kga_ham"), ("izgara", "kga_izgara"), ("kkgm", "kga")]:
            ranks = {sc: R[sc][variant] for sc in ev.SCENARIOS}
            pd.DataFrame(ranks, index=pd.Index(TE, name="yazar")).to_csv(
                os.path.join(a.logs, f"ranks_{name}_s{seed}.csv"))
            df = pd.DataFrame({sc: ev.metrics(r) for sc, r in ranks.items()}).T.round(1)
            df.index.name = "senaryo"
            df.insert(0, "seed", seed)
            df.insert(0, "model", name)
            res.append(df)
        df = pd.concat(res)
        df.to_csv(f)
        print(df.to_string())
        rows.append(df)

    R = pd.concat(rows).reset_index()
    R.to_csv(os.path.join(a.out, "kga_tekrarlar.csv"), index=False)
    agg = R.groupby(["model", "senaryo"])[["top1", "top5", "top10", "mrr"]].agg(["mean", "std"]).round(1)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seed"] = R.groupby(["model", "senaryo"]).size()
    agg.to_csv(os.path.join(a.out, "kga_ozet.csv"))
    print("\n================ KGA-Net ÖZET (ortalama ± std) ================")
    print(agg.to_string())


if __name__ == "__main__":
    main()
