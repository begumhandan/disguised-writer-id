"""Kılık-Koşullu Görsel-Topolojik Füzyon Ağı (H3, önerilen model).

Fikir
-----
Yazıya iki farklı "gözle" bakılır ve iki belge arasındaki kılığa göre hangisine ne kadar
güvenileceği ÖĞRENİLİR:

  Kol 1 - Görsel (CNN, ResNet18): doku, kalem izi, harf şekli. Geometrik kılıkta (eğim/boyut) bozulabilir.
  Kol 2 - Topolojik (GNN): yazının iskelet grafı (build_graphs.py). Düğümler çizgi noktaları, uç ve
          kesişimler; kenarlar gerçek çizgi bağlantıları. Koordinatlar graf içinde merkezlenip ölçeklenir.
          Hipotez: eğim ve boyut kılığı bağlantı yapısını büyük ölçüde korur.
  Stil başı: 4-b kılık koordinatı s = (eğim, log yatay ölçek, log dikey ölçek, kalem), eşdeğişkenlik
          kaybıyla öğrenilir:  s(T2 x) - s(T1 x) = θ2 - θ1  (gerçek kılıklı veri gerekmez).
  Kılık-koşullu kapı: iki belge arasındaki göreli kılık Δ = s̄(sorgu) - s̄(aday) için
          α(Δ) = σ(MLP(Δ)) ∈ (0,1)^256,  z = norm(α ⊙ z_cnn + (1-α) ⊙ z_gnn)
          Aynı α hem sorguya hem adayın referansına uygulanır (karşılaştırma tutarlı kalır).

Eğitimde p3 (kılıklı sayfa) YOKTUR. Her yamanın doğal (T1) ve kılık benzetimli (T2) görünümü
üretilir; graf, görüntüyle AYNI afin dönüşümle taşınır (düğüm koordinatları ve çizgi yönleri),
kılıkta ayrıca %10 kenar düşürülür (bağlantı kopukluğu benzetimi).

Ablasyon (--arch):
  cnn         yalnızca görsel kol
  gnn         yalnızca topolojik kol
  toplam      iki kol, sabit eşit ağırlık
  kapi_sabit  iki kol, öğrenilen ama kılıktan bağımsız ağırlık
  kapi_kilik  iki kol, kılık-koşullu kapı (önerilen)

Kullanım (Kaggle T4):
    python src/hybrid_net.py --patches data/patches_v1 --arch kapi_kilik,cnn,gnn --seeds 0
"""
import argparse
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
import build_graphs as bg  # noqa: E402
from train_model import TRAIN_PAGES, supcon  # noqa: E402

HP = dict(steps=4000, P=16, K=9, lr=3e-4, temp=0.1, w_eq=1.0, w_aux=0.5, log_every=1000, edge_drop=0.1, elastic=0.0)
ARCHS = ["cnn", "gnn", "toplam", "kapi_sabit", "kapi_kilik"]
STYLE_NAMES = ["egim", "log_yatay_olcek", "log_dikey_olcek", "kalinlik"]
P = 224


# ============================================================================ veri
def load_all(patches, graphs, writers, pages):
    """(yazar, sayfa) -> dict(x uint8 [n,224,224], pos, nodes f16 [n,N,8], nmask [n,N], edges int16 [n,E,2])"""
    out = {}
    for w in writers:
        for p in pages:
            z = np.load(os.path.join(patches, f"{w}_{p}.npz"))
            g = np.load(os.path.join(graphs, f"{w}_{p}.npz"))
            out[(w, p)] = dict(x=z["x"], pos=z["pos"], nodes=g["nodes"], nmask=g["nmask"], edges=g["edges"])
    return out


def to_dev(items, dev):
    """Yama listesi [(D, i)] -> GPU tensörleri."""
    x = torch.from_numpy(np.stack([d["x"][i] for d, i in items])).to(dev).float().div(255).unsqueeze(1)
    nodes = torch.from_numpy(np.stack([d["nodes"][i] for d, i in items]).astype(np.float32)).to(dev)
    nmask = torch.from_numpy(np.stack([d["nmask"][i] for d, i in items])).to(dev)
    edges = torch.from_numpy(np.stack([d["edges"][i] for d, i in items]).astype(np.int64)).to(dev)
    return x, nodes, nmask, edges


def make_batch(D, writers, rng, Pn, K, dev):
    ws = rng.choice(writers, Pn, replace=False)
    items, yw = [], []
    for i, w in enumerate(ws):
        for j in range(K):
            d = D[(w, TRAIN_PAGES[j % 3])]
            items.append((d, rng.integers(len(d["x"]))))
            yw.append(i)
    return (*to_dev(items, dev), torch.tensor(yw, device=dev))


# ============================================================================ parametreli kılık (görüntü + graf, aynı dönüşüm)
def sample_theta(B, strong, dev):
    u = lambda a: (torch.rand(B, device=dev) * 2 - 1) * a
    if strong:
        th = torch.stack([u(0.5), u(0.3), u(0.3), torch.randint(-1, 2, (B,), device=dev).float()], 1)
    else:
        th = torch.stack([u(0.05), u(0.05), u(0.05), torch.zeros(B, device=dev)], 1)
    return th, dict(rot=u(0.10 if strong else 0.03), tx=u(0.1), ty=u(0.1), con=u(0.2), bri=u(0.1), strong=strong)


def elastic_field(B, dev, amp, cells=8):
    """Harf biçimi bozması: düzgün (yumuşak) rastgele yer değiştirme alanı [B, P, P, 2], normalize birimde.
    amp: en büyük kayma (normalize; 0.06 ≈ 7 piksel). Harflerin şeklini yerel olarak esnetir."""
    if amp <= 0:
        return None
    f = (torch.rand(B, 2, cells, cells, device=dev) * 2 - 1) * amp
    return F.interpolate(f, size=(P, P), mode="bicubic", align_corners=True).permute(0, 2, 3, 1)


def affine(th, n):
    """grid_sample matrisi: çıktı koordinatı p -> girdi koordinatı A p + t (normalize [-1,1], (x,y) sırası)."""
    B, dev = th.shape[0], th.device
    sx, sy, sh = th[:, 1].exp(), th[:, 2].exp(), th[:, 0]
    c, s = torch.cos(n["rot"]), torch.sin(n["rot"])
    A = torch.zeros(B, 2, 2, device=dev)
    A[:, 0, 0] = c * sx
    A[:, 0, 1] = c * sh - s * sy
    A[:, 1, 0] = s * sx
    A[:, 1, 1] = s * sh + c * sy
    t = torch.stack([n["tx"], n["ty"]], 1)
    return A, t


def disguise_image(x, th, n):
    A, t = affine(th, n)
    M = torch.cat([A, t[:, :, None]], 2)
    grid = F.affine_grid(M, x.shape, align_corners=False)
    if n.get("field") is not None:                          # elastik harf biçimi bozması (yalnız güçlü görünüm)
        grid = grid + n["field"]
    ink = F.grid_sample(1 - x, grid, align_corners=False)
    tk = th[:, 3].view(-1, 1, 1, 1)
    ink = torch.where(tk > 0.5, F.max_pool2d(ink, 3, 1, 1), torch.where(tk < -0.5, -F.max_pool2d(-ink, 3, 1, 1), ink))
    if n["strong"]:                                        # bağlantı kopukluğu: dar dikey boşluklar
        B, _, H, W = ink.shape
        keep = torch.rand(B, 1, 1, device=x.device) < 0.5
        cols = torch.rand(B, 1, W, device=x.device) < 0.025
        cols = cols | torch.roll(cols, 1, 2) | torch.roll(cols, 2, 2)
        ink = ink * (~(cols & keep)).float().unsqueeze(2)
    y = 1 - ink
    y = (y - 0.5) * (1 + n["con"].view(-1, 1, 1, 1)) + 0.5 + n["bri"].view(-1, 1, 1, 1)
    return y.clamp(0, 1)


def disguise_graph(nodes, nmask, edges, th, n, edge_drop):
    """Düğümleri görüntüyle aynı dönüşümle taşır: içerik noktası q -> p = A^{-1}(q - t)."""
    A, t = affine(th, n)
    Ai = torch.linalg.inv(A)
    y, x = nodes[..., 0], nodes[..., 1]
    q = torch.stack([(2 * x + 1) / P - 1, (2 * y + 1) / P - 1], -1) - t[:, None]
    p = torch.einsum("bij,bnj->bni", Ai, q)
    if n.get("field") is not None:                          # elastik alan: p ≈ A^-1(q - t - d(p)), bir sabit nokta adımı
        dfield = F.grid_sample(n["field"].permute(0, 3, 1, 2), p[:, :, None, :], align_corners=False)[..., 0].permute(0, 2, 1)
        p = torch.einsum("bij,bnj->bni", Ai, q - dfield)
    phi = torch.atan2(nodes[..., 6], nodes[..., 5]) / 2                     # çizgi yönü (x,y)
    d = torch.einsum("bij,bnj->bni", Ai, torch.stack([torch.cos(phi), torch.sin(phi)], -1))
    phi2 = 2 * torch.atan2(d[..., 1], d[..., 0])
    out = nodes.clone()
    out[..., 0], out[..., 1] = ((p[..., 1] + 1) * P - 1) / 2, ((p[..., 0] + 1) * P - 1) / 2
    out[..., 5], out[..., 6] = torch.cos(phi2), torch.sin(phi2)
    m = nmask & (p.abs() <= 1).all(-1)                                       # görüntü dışına çıkan düğüm kırpılır
    e = edges.clone()
    if n["strong"] and edge_drop > 0:
        drop = torch.rand(e.shape[:2], device=e.device) < edge_drop
        e[drop] = -1
    return out, m, e


# ============================================================================ model
class GNN(nn.Module):
    """Yoğun komşuluklu, artık bağlantılı mesaj geçirme (GraphSAGE benzeri) + ortalama/maks okuma."""
    def __init__(self, fin=9, hid=128, layers=4, out=256):
        super().__init__()
        self.inp = nn.Linear(fin, hid)
        self.layers = nn.ModuleList([nn.Sequential(nn.LayerNorm(2 * hid), nn.Linear(2 * hid, hid), nn.GELU(),
                                                   nn.Linear(hid, hid)) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(2 * hid, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, out))

    @staticmethod
    def features(nodes, nmask, adj):
        """Ölçekten bağımsız düğüm özellikleri: graf içinde merkezlenmiş/ölçeklenmiş konum + yerel özellikler."""
        m = nmask.float()[..., None]
        cnt = m.sum(1, keepdim=True).clamp(min=1)
        yx = nodes[..., :2]
        mu = (yx * m).sum(1, keepdim=True) / cnt
        sd = (((yx - mu) ** 2 * m).sum((1, 2), keepdim=True) / cnt / 2).sqrt().clamp(min=1.0)
        pos = (yx - mu) / sd
        deg = adj.sum(-1, keepdim=True)
        f = torch.cat([pos, torch.log1p(nodes[..., 2:3]), nodes[..., 3:8], torch.log1p(deg)], -1)
        return f * m

    def forward(self, nodes, nmask, edges):
        B, N, _ = nodes.shape
        adj = torch.zeros(B, N, N, device=nodes.device)
        ok = (edges >= 0).all(-1) & (edges < N).all(-1)
        b = torch.arange(B, device=nodes.device)[:, None].expand_as(edges[..., 0])[ok]
        i, j = edges[..., 0][ok], edges[..., 1][ok]
        adj[b, i, j] = 1
        adj[b, j, i] = 1
        adj = adj * nmask[:, :, None] * nmask[:, None, :]
        h = self.inp(self.features(nodes, nmask, adj))
        norm_adj = adj / adj.sum(-1, keepdim=True).clamp(min=1)
        m = nmask.float()[..., None]
        for L in self.layers:
            h = (h + L(torch.cat([h, norm_adj @ h], -1))) * m
        cnt = m.sum(1).clamp(min=1)
        mean = h.sum(1) / cnt
        mx = h.masked_fill(~nmask[..., None], -1e4).max(1).values
        mx = torch.where(nmask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return F.normalize(self.out(torch.cat([mean, mx], -1)), dim=1)


class HybridNet(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        self.bb = timm.create_model("resnet18", pretrained=True, num_classes=0, in_chans=1)
        self.proj = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256))
        self.style = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 4))
        self.gnn = GNN()
        self.gate_const = nn.Parameter(torch.zeros(256))
        self.gate = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 256))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def branches(self, x, nodes, nmask, edges):
        h = self.bb(x)
        zc = F.normalize(self.proj(h), dim=1)
        s = self.style(h)
        zg = self.gnn(nodes, nmask, edges) if self.arch != "cnn" else torch.zeros_like(zc)
        return zc, zg, s

    def alpha(self, delta):
        """Görsel kolun ağırlığı α ∈ (0,1)^256 (topolojik kol: 1-α)."""
        if self.arch == "cnn":
            return torch.ones(delta.shape[0], 256, device=delta.device)
        if self.arch == "gnn":
            return torch.zeros(delta.shape[0], 256, device=delta.device)
        if self.arch == "toplam":
            return torch.full((delta.shape[0], 256), 0.5, device=delta.device)
        if self.arch == "kapi_sabit":
            return torch.sigmoid(self.gate_const)[None].expand(delta.shape[0], 256)
        return torch.sigmoid(self.gate(delta) + self.gate_const)

    @staticmethod
    def fuse(a, zc, zg):
        return F.normalize(a * zc + (1 - a) * zg, dim=-1)


def norm(x):
    return (x - 0.8) / 0.25


# ============================================================================ eğitim
def train(arch, seed, D, TR, a, dev, Dva=None, VA=None):
    cfg = dict(HP)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = HybridNet(arch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    log, t0 = [], time.time()
    for step in tqdm(range(1, cfg["steps"] + 1), desc=f"{arch}_s{seed}"):
        x, nodes, nmask, edges, yw = make_batch(D, TR, rng, cfg["P"], cfg["K"], dev)
        n = len(x)
        th1, n1 = sample_theta(n, False, dev)
        th2, n2 = sample_theta(n, True, dev)
        n2["field"] = elastic_field(n, dev, cfg["elastic"]) if torch.rand(()) < 0.7 else None
        x1, x2 = disguise_image(x, th1, n1), disguise_image(x, th2, n2)
        g1 = disguise_graph(nodes, nmask, edges, th1, n1, 0.0)
        g2 = disguise_graph(nodes, nmask, edges, th2, n2, cfg["edge_drop"])
        gn = [torch.cat([u, v]) for u, v in zip(g1, g2)]
        with torch.autocast("cuda", dtype=torch.float16):
            zc, zg, s = net.branches(norm(torch.cat([x1, x2])), *gn)
            zc, zg, s = zc.float(), zg.float(), s.float()
            delta = (s[n:] - s[:n]).detach()                       # tahmini göreli kılık (testteki gibi)
            al = net.alpha(delta).float()
            al2 = torch.cat([al, al])
            z = net.fuse(al2, zc, zg)
        y2 = torch.cat([yw, yw])
        loss_f = supcon(z, y2, cfg["temp"])
        loss_aux = torch.zeros((), device=dev)
        if arch not in ("cnn", "gnn"):                              # her kol kendi başına da ayırt edici olsun
            loss_aux = supcon(zc, y2, cfg["temp"]) + supcon(zg, y2, cfg["temp"])
        loss_eq = F.smooth_l1_loss(s[n:] - s[:n], th2 - th1, beta=0.05)
        loss = loss_f + cfg["w_aux"] * loss_aux + cfg["w_eq"] * loss_eq
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % cfg["log_every"] == 0:
            row = {"step": step, "loss_f": loss_f.item(), "loss_aux": loss_aux.item(), "loss_eq": loss_eq.item(),
                   "alfa_ort": al.mean().item(), "dk": (time.time() - t0) / 60}
            if Dva is not None:
                row["val_B_mrr"] = evaluate(net, Dva, VA, dev, val=True)["B_p1->p4"]["mrr"]
            log.append(row)
            print(row)
    return net, log


# ============================================================================ değerlendirme
@torch.no_grad()
def embed_pages(net, D, dev, bs=256):
    """(yazar, sayfa) -> (zc [n,256], zg [n,256], s [n,4]) numpy."""
    net.eval()
    out = {}
    for k, d in D.items():
        zcs, zgs, ss = [], [], []
        n = len(d["x"])
        for i in range(0, n, bs):
            items = [(d, j) for j in range(i, min(n, i + bs))]
            x, nodes, nmask, edges = to_dev(items, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                zc, zg, s = net.branches(norm(x), nodes, nmask, edges)
            zcs.append(zc.float().cpu())
            zgs.append(zg.float().cpu())
            ss.append(s.float().cpu())
        out[k] = tuple(torch.cat(v).numpy() if v else np.zeros((0, 4 if j == 2 else 256), np.float32)
                       for j, v in enumerate((zcs, zgs, ss)))
    net.train()
    return out


def val_sets(writers):
    nat = lambda w: [("p1", None), ("p4", None)]
    return {"B_p1->p4": {w: ([("p1", None)], [("p4", None)]) for w in writers},
            "D_dogal->buyukharf": {w: (nat(w), [("p2", None)]) for w in writers}}


@torch.no_grad()
def evaluate(net, D, writers, dev, val=False, return_extra=False):
    """Kılık-koşullu kapıyla aday başına skor: Δ_ij = s̄(sorgu_i) - s̄(ref_j); α_ij = α(Δ_ij);
    skor = cos(norm(α⊙Zc_i + (1-α)⊙Zg_i), norm(α⊙Zc_j + (1-α)⊙Zg_j)). Zc, Zg: sayfa ortalamaları."""
    E = embed_pages(net, D, dev)
    net.eval()
    sets = val_sets(writers) if val else ev.scenario_sets({k: (d["x"], d["pos"]) for k, d in D.items()}, writers)

    def agg(parts, w):
        idx = lambda p, ix: slice(None) if ix is None else ix
        zc = np.concatenate([E[(w, p)][0][idx(p, ix)] for p, ix in parts])
        zg = np.concatenate([E[(w, p)][1][idx(p, ix)] for p, ix in parts])
        s = np.concatenate([E[(w, p)][2][idx(p, ix)] for p, ix in parts])
        return zc.mean(0), zg.mean(0), s.mean(0)

    res, extra = {}, {}
    for sc, d in sets.items():
        R = [agg(d[w][0], w) for w in writers]
        Q = [agg(d[w][1], w) for w in writers]
        Rc, Rg, Rs = (torch.from_numpy(np.stack([r[k] for r in R])).to(dev) for k in range(3))
        Qc, Qg, Qs = (torch.from_numpy(np.stack([q[k] for q in Q])).to(dev) for k in range(3))
        C = len(writers)
        delta = (Qs[:, None] - Rs[None]).reshape(-1, 4)                     # (i*C + j, 4)
        al = net.alpha(delta).float().view(C, C, -1)
        q = net.fuse(al, Qc[:, None], Qg[:, None])
        r = net.fuse(al, Rc[None], Rg[None])
        S = (q * r).sum(-1).cpu().numpy()
        ranks = ev.ranks_from_scores(S)
        res[sc] = ev.metrics(ranks)
        extra[sc] = dict(ranks=ranks, S=S, alfa_dogru=al[torch.arange(C), torch.arange(C)].mean(-1).cpu().numpy(),
                         delta_dogru=delta.view(C, C, 4)[torch.arange(C), torch.arange(C)].cpu().numpy())
    net.train()
    return (res, extra) if return_extra else res


# ============================================================================ ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--graphs", default="data/graphs_v1", help="yoksa build_graphs ile otomatik üretilir")
    ap.add_argument("--arch", default="kapi_kilik", help=f"virgülle: {','.join(ARCHS)}")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=HP["steps"])
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--logs", default="results/logs")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--elastic", type=float, default=0.0, help="harf biçimi bozması genliği (0 = kapalı; öneri 0.06)")
    a = ap.parse_args()
    HP["steps"] = a.steps
    HP["elastic"] = a.elastic
    for d in (a.out, a.logs, a.ckpt):
        os.makedirs(d, exist_ok=True)
    if not os.path.exists(a.graphs) or len(os.listdir(a.graphs)) < 1000:
        print("Graflar üretiliyor (build_graphs)...")
        os.makedirs(a.graphs, exist_ok=True)
        import glob
        from joblib import Parallel, delayed
        Parallel(n_jobs=-1)(delayed(bg.page_graphs)(f, a.graphs) for f in sorted(glob.glob(os.path.join(a.patches, "*.npz"))))
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    split = ev.load_split(a.patches)
    TR, VA, TE = split["train"], split["val"], split["test"]
    Dtr = load_all(a.patches, a.graphs, TR, TRAIN_PAGES)
    Dva = load_all(a.patches, a.graphs, VA, TRAIN_PAGES)
    Dte = load_all(a.patches, a.graphs, TE, ["p1", "p2", "p3", "p4"])
    print(f"Yazar: eğitim {len(TR)}, doğrulama {len(VA)}, test {len(TE)}")

    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        for arch in a.arch.split(","):
            tag = f"hib_{arch}{'_el' if a.elastic > 0 else ''}_s{seed}"
            f = os.path.join(a.logs, f"sonuc_{tag}.csv")
            if os.path.exists(f):
                print("atlandı (zaten var):", f)
                rows.append(pd.read_csv(f, index_col=0))
                continue
            net, log = train(arch, seed, Dtr, TR, a, dev, Dva, VA)
            torch.save(net.state_dict(), os.path.join(a.ckpt, f"{tag}.pt"))
            pd.DataFrame(log).to_csv(os.path.join(a.logs, f"log_{tag}.csv"), index=False)
            res, extra = evaluate(net, Dte, TE, dev, return_extra=True)
            pd.DataFrame({sc: extra[sc]["ranks"] for sc in ev.SCENARIOS},
                         index=pd.Index(TE, name="yazar")).to_csv(os.path.join(a.logs, f"ranks_{tag}.csv"))
            A = extra["A_dogal->kilik"]
            pd.DataFrame({"alfa_cnn": A["alfa_dogru"], **{f"d_{k}": A["delta_dogru"][:, j] for j, k in enumerate(STYLE_NAMES)}},
                         index=pd.Index(TE, name="yazar")).round(4).to_csv(os.path.join(a.logs, f"kapi_{tag}.csv"))
            np.savez_compressed(os.path.join(a.logs, f"skor_{tag}.npz"), yazarlar=np.array(TE),
                                **{sc: extra[sc]["S"] for sc in ev.SCENARIOS})
            df = pd.DataFrame(res).T.round(1)
            df.index.name = "senaryo"
            df.insert(0, "seed", seed)
            df.insert(0, "model", f"hib_{arch}")
            df.to_csv(f)
            print(df.to_string())
            print(f"A senaryosu, doğru yazar çiftlerinde ortalama görsel kol ağırlığı α = {A['alfa_dogru'].mean():.3f}")
            rows.append(df)

    R = pd.concat(rows).reset_index()
    R.to_csv(os.path.join(a.out, "hibrit_tekrarlar.csv"), index=False)
    agg = R.groupby(["model", "senaryo"])[["top1", "top5", "top10", "mrr"]].agg(["mean", "std"]).round(1)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seed"] = R.groupby(["model", "senaryo"]).size()
    agg.to_csv(os.path.join(a.out, "hibrit_ozet.csv"))
    print("\n================ HİBRİT ÖZET ================")
    print(agg.to_string())


if __name__ == "__main__":
    main()
