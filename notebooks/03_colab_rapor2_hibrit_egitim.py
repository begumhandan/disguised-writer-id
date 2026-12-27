# === YZM365 · Rapor 2 · Hibrit model eğitimi, tohum 1 ve 2 (Colab, okul hesabı, GPU: T4) ===
# Aynı eğitim Kaggle'da da kayıtlı sürüm olarak çalıştırıldı (notebooks/README.md).
ZIP = "/content/firemaker.tgz"
from google.colab import drive
drive.mount('/content/drive')
import os, subprocess, getpass, glob, shutil, zipfile
os.chdir("/content")
tok = getpass.getpass("GitHub okuma anahtarı: ").strip()
subprocess.run(["rm", "-rf", "/content/repo"])
r = subprocess.run(["git", "clone", "-q", f"https://x-access-token:{tok}@github.com/begumhandan/disguised-writer-id.git", "/content/repo"],
                   capture_output=True, text=True); del tok
print("Klonlama:", "tamam" if r.returncode == 0 else "HATA")
%cd /content/repo
PATCH = "/content/patches_v1"
OUT   = "/content/drive/MyDrive/rapor2_hibrit"          # sonuçlar + model dosyaları okul Drive'ına
os.makedirs(f"{OUT}/ckpt", exist_ok=True)
!python src/download_data.py --out /content/data --tgz {ZIP}
!python src/preprocess.py --root /content/data/firemaker/firemaker/300dpi --out {PATCH}
shutil.copy("results/split.json", f"{PATCH}/split.json")
print("Yama dosyası:", len(glob.glob(f"{PATCH}/*.npz")), "(1000 olmalı)")
!pip -q install timm
STEPS = 4000
!python src/hybrid_net.py --patches {PATCH} --graphs {OUT}/graphs_v1 --arch kapi_kilik,cnn --seeds 1,2 --steps {STEPS} --out {OUT}/tables --logs {OUT}/logs --ckpt {OUT}/ckpt
!ls -la {OUT}/ckpt
