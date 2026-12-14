"""Temel yöntem: ImageNet ile önceden eğitilmiş ResNet50, ince ayar YOK.

Her 224x224 yama gri tondan 3 kanala çoğaltılır, ImageNet istatistikleriyle normalize edilir ve
ResNet50'nin son havuzlama katmanının 2048 boyutlu çıktısı gömme olarak kullanılır.
"Derin öğrenme hiçbir uyarlama yapmadan bu problemde ne kadar başarılı?" sorusunun cevabıdır.

Kullanım (GPU önerilir):
    python src/cnn_baseline.py --patches data/patches_v1 --out results/tables
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev  # noqa: E402


@torch.no_grad()
def embed_all(model, pages, dev, bs=128):
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    emb = {}
    for k, (x, _) in tqdm(pages.items(), desc="gömme"):
        out = []
        for i in range(0, len(x), bs):
            b = torch.from_numpy(x[i:i + bs]).to(dev).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            with torch.autocast(dev.type, enabled=dev.type == "cuda", dtype=torch.float16):
                e = model((b - mean) / std)
            out.append(F.normalize(e.float(), dim=1).cpu())
        emb[k] = torch.cat(out).numpy() if out else np.zeros((0, 2048), np.float32)
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--logs", default="results/logs", help="yazar başına sıraların yazılacağı klasör")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.logs, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", dev)

    split = ev.load_split(a.patches)
    TE = split["test"]
    pages = ev.load_pages(a.patches, TE, ["p1", "p2", "p3", "p4"])
    model = timm.create_model("resnet50", pretrained=True, num_classes=0).to(dev).eval()
    emb = embed_all(model, pages, dev)

    ranks = ev.embedding_ranks(emb, pages, TE)
    pd.DataFrame(ranks, index=pd.Index(TE, name="yazar")).to_csv(os.path.join(a.logs, "ranks_resnet50.csv"))
    res = {s: ev.metrics(r) for s, r in ranks.items()}
    df = pd.DataFrame(res).T.round(1)
    df.index.name = "senaryo"
    df.insert(0, "yontem", "ResNet50 (ImageNet, ince ayarsız)")
    path = os.path.join(a.out, "baseline_resnet50.csv")
    df.to_csv(path)
    print(df.to_string())
    if res["C_kilik->kilik"]["top1"] > 0:
        print(f"\nA/C oranı: %{100 * res['A_dogal->kilik']['top1'] / res['C_kilik->kilik']['top1']:.1f}")
    print("Kaydedildi:", path)


if __name__ == "__main__":
    main()
