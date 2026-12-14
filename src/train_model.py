"""Önerilen model (H3): kılık görmeden eğitilen, stile dayanıklı yazar gömmesi.

Fikir: Eğitimde kılıklı sayfa (p3) HİÇ kullanılmaz. Model aynı yazarın farklı sayfalarındaki
(p1 kopya, p2 büyük harf, p4 doğal) yamaları birbirine yaklaştırmayı öğrenir (SupCon, sayfalar
arası pozitifler). Buna ek olarak "kılık benzetimi" veri artırması (güçlü eğim/ölçek/dönme +
kalın/ince kalem) yazarın kılık sırasında değiştirdiği yüzeysel özelliklere karşı dayanıklılık
kazandırır.

Yapılandırmalar (ablasyon):
  base  SupCon, hafif artırma
  aug   SupCon + kılık benzetimi artırması          (önerilen model)
  full  aug + sayfa türüne karşı GRL (gradyan ters çevirme) başlığı

Model seçimi: doğrulama kümesi yalnızca KAYIT içindir; test edilen model her zaman SON adımdaki
modeldir (doğrulama ölçütü A senaryosuyla iyi ilişkili değildi, bkz. docs/protokol.md).
Değerlendirme, baseline'larla aynı src/evaluate.py modülüyle yapılır (148 test yazarı, A/B/C/D).

Kullanım (GPU gerekir, Kaggle T4'te çalıştırma başına ~15-25 dk):
    python src/train_model.py --patches data/patches_v1 --configs base,aug,full --seeds 0,1,2
Yarıda kalırsa aynı komutla yeniden çalıştırın; biten çalıştırmalar atlanır.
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

TRAIN_PAGES = ["p1", "p2", "p4"]                     # p3 (kılık) eğitimde YOK
CONFIGS = {"base": dict(disguise_aug=False, grl=False),
           "aug": dict(disguise_aug=True, grl=False),
           "full": dict(disguise_aug=True, grl=True)}
HP = dict(steps=4000, P=16, K=9, lr=3e-4, temp=0.1, lam=0.3, log_every=1000)


# ----------------------------------------------------------------------------- model
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Net(nn.Module):
    """ResNet18 (ImageNet, tek kanal) + projeksiyon -> 256 boyutlu L2-normalize gömme."""
    def __init__(self):
        super().__init__()
        self.bb = timm.create_model("resnet18", pretrained=True, num_classes=0, in_chans=1)
        self.proj = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256))
        self.style = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 3))   # sadece GRL için

    def forward(self, x):
        return F.normalize(self.proj(self.bb(x)), dim=1)


def norm(x):
    return (x - 0.8) / 0.25


def augment(x, strong, dev):
    """x: (B,1,H,W) [0,1], mürekkep koyu. strong=True -> kılık benzetimi."""
    B = x.shape[0]

    def r(a):
        return (torch.rand(B, device=dev) * 2 - 1) * a

    if strong:
        sh, sx, sy, rot = r(0.5), 1 + r(0.25), 1 + r(0.25), r(0.10)
    else:
        sh, sx, sy, rot = r(0.05), 1 + r(0.05), 1 + r(0.05), r(0.03)
    A = torch.zeros(B, 2, 3, device=dev)
    A[:, 0, 0] = sx * torch.cos(rot)
    A[:, 0, 1] = -sx * torch.sin(rot) + sh            # eğim (shear)
    A[:, 1, 0] = sy * torch.sin(rot)
    A[:, 1, 1] = sy * torch.cos(rot)
    A[:, :, 2] = r(0.1)[:, None].expand(B, 2)
    y = F.grid_sample(1 - x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)
    if strong:
        k = np.random.randint(3)
        if k == 1:
            y = F.max_pool2d(y, 3, 1, 1)               # kalın kalem
        elif k == 2:
            y = -F.max_pool2d(-y, 3, 1, 1)             # ince kalem
    y = 1 - y
    y = (y - 0.5) * (1 + r(0.2)[:, None, None, None]) + 0.5 + r(0.1)[:, None, None, None]
    return y.clamp(0, 1)


def supcon(z, y, t):
    sim = z @ z.T / t
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos = (y[:, None] == y[None]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


# ----------------------------------------------------------------------------- veri
def make_batch(D, writers, rng, P, K, dev):
    """P yazar x K yama; yamalar p1/p2/p4 arasında dönüşümlü -> pozitifler farklı sayfalardan."""
    ws = rng.choice(writers, P, replace=False)
    xs, yw, ys = [], [], []
    for i, w in enumerate(ws):
        for j in range(K):
            arr = D[(w, TRAIN_PAGES[j % 3])][0]
            xs.append(arr[rng.integers(len(arr))])
            yw.append(i)
            ys.append(j % 3)
    x = torch.from_numpy(np.stack(xs)).to(dev).float().div(255).unsqueeze(1)
    return x, torch.tensor(yw, device=dev), torch.tensor(ys, device=dev)


@torch.no_grad()
def embed_pages(net, pages, dev, bs=256):
    net.eval()
    emb = {}
    for k, (x, _) in pages.items():
        out = []
        for i in range(0, len(x), bs):
            b = torch.from_numpy(x[i:i + bs]).to(dev).float().div(255).unsqueeze(1)
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(net(norm(b)).float().cpu())
        emb[k] = torch.cat(out).numpy() if out else np.zeros((0, 256), np.float32)
    net.train()
    return emb


@torch.no_grad()
def val_score(net, Dva, VA, dev, k=3, reps=20, seed=123):
    """Yalnızca kayıt: p1->p4 ve doğal->p2, sorgu = rastgele 3 yama, 20 tekrar, ortalama MRR."""
    E = embed_pages(net, Dva, dev)
    g = np.random.default_rng(seed)

    def pv(e):
        v = e.mean(0)
        return v / (np.linalg.norm(v) + 1e-12)

    def mrr(gal, qry):
        S = np.stack([qry[w] for w in VA]) @ np.stack([gal[w] for w in VA]).T
        return ev.metrics(ev.ranks_from_scores(S))["mrr"]

    sub = lambda e: pv(e[g.permutation(len(e))[:k]])
    nat = {w: pv(np.concatenate([E[(w, "p1")], E[(w, "p4")]])) for w in VA}
    p1 = {w: pv(E[(w, "p1")]) for w in VA}
    b = np.mean([mrr(p1, {w: sub(E[(w, "p4")]) for w in VA}) for _ in range(reps)])
    d = np.mean([mrr(nat, {w: sub(E[(w, "p2")]) for w in VA}) for _ in range(reps)])
    return (b + d) / 2


# ----------------------------------------------------------------------------- eğitim
def run(name, seed, data, a, dev):
    cfg = {**HP, **CONFIGS[name]}
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    Dtr, Dva, Dte, TR, VA, TE = data

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    log, t0 = [], time.time()
    for step in tqdm(range(1, cfg["steps"] + 1), desc=f"{name}_s{seed}"):
        x, yw, ys = make_batch(Dtr, TR, rng, cfg["P"], cfg["K"], dev)
        x = norm(augment(x, cfg["disguise_aug"], dev))
        lam = cfg["lam"] * (2 / (1 + math.exp(-10 * step / cfg["steps"])) - 1)
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(x)
            loss_c = supcon(z.float(), yw, cfg["temp"])
            loss_s = (F.cross_entropy(net.style(GRL.apply(z, lam)).float(), ys) if cfg["grl"]
                      else torch.zeros((), device=dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss_c + loss_s).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % cfg["log_every"] == 0:
            log.append({"step": step, "loss_c": loss_c.item(), "loss_s": loss_s.item(),
                        "val_mrr": val_score(net, Dva, VA, dev), "dk": (time.time() - t0) / 60})
            print(log[-1])

    tag = f"{name}_s{seed}"
    os.makedirs(a.ckpt, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(a.ckpt, f"model_{tag}.pt"))
    pd.DataFrame(log).to_csv(os.path.join(a.logs, f"log_{tag}.csv"), index=False)

    # SON adım modeli test ediliyor (baseline'larla aynı değerlendirme modülü)
    ranks = ev.embedding_ranks(embed_pages(net, Dte, dev), Dte, TE)
    pd.DataFrame(ranks, index=pd.Index(TE, name="yazar")).to_csv(
        os.path.join(a.logs, f"ranks_{tag}.csv"))
    df = pd.DataFrame({s: ev.metrics(r) for s, r in ranks.items()}).T.round(1)
    df.index.name = "senaryo"
    df.insert(0, "seed", seed)
    df.insert(0, "model", name)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--configs", default="base,aug,full")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--logs", default="results/logs")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--steps", type=int, default=HP["steps"], help="hızlı deneme için küçültün")
    a = ap.parse_args()
    HP["steps"] = a.steps
    for d in (a.out, a.logs):
        os.makedirs(d, exist_ok=True)
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))

    split = ev.load_split(a.patches)
    TR, VA, TE = split["train"], split["val"], split["test"]
    data = (ev.load_pages(a.patches, TR, TRAIN_PAGES), ev.load_pages(a.patches, VA, TRAIN_PAGES),
            ev.load_pages(a.patches, TE, ["p1", "p2", "p3", "p4"]), TR, VA, TE)
    print(f"Yazar: eğitim {len(TR)}, doğrulama {len(VA)}, test {len(TE)}")

    runs = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        for name in a.configs.split(","):
            f = os.path.join(a.logs, f"sonuc_{name}_s{seed}.csv")
            if os.path.exists(f):
                print("atlandı (zaten var):", f)
                runs.append(pd.read_csv(f, index_col=0))
                continue
            df = run(name, seed, data, a, dev)
            df.to_csv(f)
            print(df.to_string())
            runs.append(df)

    R = pd.concat(runs).reset_index()
    R.to_csv(os.path.join(a.out, "model_tekrarlar.csv"), index=False)
    agg = R.groupby(["model", "senaryo"])[["top1", "top5", "top10", "mrr"]].agg(["mean", "std"]).round(1)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seed"] = R.groupby(["model", "senaryo"]).size()
    agg.to_csv(os.path.join(a.out, "model_ozet.csv"))
    print("\n================ ÖZET (ortalama ± std, seed'ler arası) ================")
    print(agg.to_string())


if __name__ == "__main__":
    main()
