# === YZM365 · Rapor 3 · Adli doğrulama analizi: LR, EER, Cllr, Tippett (Colab, okul hesabı; GPU gerekmez) ===
import os, getpass, subprocess, glob
from google.colab import drive
drive.mount("/content/drive")
os.chdir("/content")

# 1) Kodu al / güncelle
if not os.path.exists("/content/disguised-writer-id"):
    tok = getpass.getpass("GitHub token: ")
    subprocess.run(["git", "clone", f"https://{tok}@github.com/begumhandan/disguised-writer-id.git"], check=True)
os.chdir("/content/disguised-writer-id")
subprocess.run(["git", "pull"], check=True)
assert os.path.exists("src/lr_analysis.py"), "src/lr_analysis.py depoda yok: önce GitHub'a yükle"

# 2) Drive'daki skor dosyalarını bul (skor_hib_*_s*.npz)
skor = glob.glob("/content/drive/MyDrive/**/skor_hib_*_s*.npz", recursive=True)
klasorler = sorted({os.path.dirname(f) for f in skor})
print(len(skor), "skor dosyası bulundu:", *klasorler, sep="\n  ")
assert skor, "Drive'da skor_hib_*.npz yok: logs zip'ini Drive'a açıp tekrar dene"

# 3) Analiz
subprocess.run(["python", "src/lr_analysis.py", "--logs", *klasorler, "--out", "results/lr"], check=True)

# 4) Sonuçları Drive'a kopyala ve grafiği göster
os.makedirs("/content/drive/MyDrive/rapor3_lr", exist_ok=True)
for f in glob.glob("results/lr/*"):
    subprocess.run(["cp", f, "/content/drive/MyDrive/rapor3_lr/"])
from IPython.display import Image, display
display(Image("results/lr/tippett.png"))
print("Sonuçlar Drive'da: MyDrive/rapor3_lr/")
