"""Yazar-ayrık eğitim / doğrulama / test bölmesini oluşturur.

Bertolini vd. (2014) ile aynı oran: 150 test yazarı, 100 eğitim yazarı (80 eğitim + 20 doğrulama).
Bölme sabit tohumla (42) yapılır ve split.json olarak kaydedilir; her deney aynı dosyayı kullanır.
Kılıklı sayfa (p3) eğitimde ve model seçiminde kullanılmaz; bu kural model kodunda uygulanır.

Kullanım:
    python src/make_split.py --patches data/patches_v1
"""
import argparse
import json
import os
import random

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.patches, "meta.csv"), dtype={"writer": str})
    writers = sorted(df.writer.unique())
    assert len(writers) == 250, len(writers)
    rng = random.Random(a.seed)
    rng.shuffle(writers)
    split = {"test": sorted(writers[:150]),
             "train": sorted(writers[150:230]),
             "val": sorted(writers[230:])}
    assert not (set(split["test"]) & set(split["train"]) | set(split["test"]) & set(split["val"])
                | set(split["train"]) & set(split["val"])), "yazar çakışması"

    path = os.path.join(a.patches, "split.json")
    json.dump(split, open(path, "w"), indent=1)
    print({k: len(v) for k, v in split.items()}, "->", path)


if __name__ == "__main__":
    main()
