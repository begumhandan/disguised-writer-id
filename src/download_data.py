"""Firemaker veri setini Zenodo'dan indirir, MD5 ile doğrular ve açar.

Kullanım:
    python src/download_data.py --out data
"""
import argparse
import hashlib
import os
import tarfile
import urllib.request

URL = "https://zenodo.org/records/1194612/files/firemaker.tgz?download=1"
MD5 = "c87527c74e3c5cf75961abedeca4c499"
SIZE = 362_485_462


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="İndirme ve açma klasörü")
    ap.add_argument("--tgz", default=None, help="Önceden indirilmiş firemaker.tgz yolu (varsa indirme atlanır)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tgz = a.tgz or os.path.join(a.out, "firemaker.tgz")
    if not os.path.exists(tgz) or os.path.getsize(tgz) != SIZE:
        print(f"İndiriliyor: {URL}")
        urllib.request.urlretrieve(URL, tgz)

    got = md5sum(tgz)
    print(f"MD5: {got}")
    if got != MD5:
        raise SystemExit(f"HATA: MD5 uyuşmuyor (beklenen {MD5}). Dosya bozuk olabilir.")
    print("MD5 doğrulandı.")

    dest = os.path.join(a.out, "firemaker")
    if not os.path.exists(os.path.join(dest, "firemaker", "300dpi")):
        with tarfile.open(tgz) as t:
            try:
                t.extractall(dest, filter="data")
            except TypeError:  # Python < 3.12
                t.extractall(dest)

    root = os.path.join(dest, "firemaker", "300dpi")
    n = {d: len([f for f in os.listdir(os.path.join(root, d)) if f.endswith(".tif")])
         for d in sorted(os.listdir(root))}
    print("Sayfa klasörleri:", n, "| toplam:", sum(n.values()))
    if sum(n.values()) != 1000:
        raise SystemExit("HATA: 1000 sayfa bekleniyordu.")
    print(f"Hazır: {root}")


if __name__ == "__main__":
    main()
