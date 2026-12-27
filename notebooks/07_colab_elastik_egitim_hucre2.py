# === YZM365 · Rapor 4 · HÜCRE 2: Harf biçimi (elastik) bozmalı yeniden eğitim — GPU: T4 ===
# 2 model eğitir (yalnız-CNN ve hibrit, tohum 1), sonra iyileştirme değerlendirmesini yeni modellerle de yapar.
# Süre: ~1,5-2,5 saat. Colab'da Hücre 1 bittikten sonra çalıştır (aynı oturum, veri hazır).
# Kaggle'da da çalışır (Drive yerine /kaggle/working kullanır; GitHub token için Kaggle Secrets: GH_TOKEN).
import os, getpass, subprocess, glob, shutil
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ   # yalnız gerçek Kaggle defterinde True
if KAGGLE:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("GH_TOKEN")
    BASE, OUT = "/kaggle/working", "/kaggle/working/rapor4_elastik"
else:
    from google.colab import drive
    drive.mount("/content/drive")
    tok = None
    BASE, OUT = "/content", "/content/drive/MyDrive/rapor4_elastik"
os.chdir(BASE)
if not os.path.exists(f"{BASE}/disguised-writer-id"):
    tok = tok or getpass.getpass("GitHub token: ")
    subprocess.run(["git", "clone", f"https://{tok}@github.com/begumhandan/disguised-writer-id.git"], check=True)
os.chdir(f"{BASE}/disguised-writer-id")
subprocess.run(["git", "pull"], check=True)
subprocess.run("pip -q install timm scikit-image", shell=True, check=True)
if not os.path.exists("data/patches_v1/split.json"):
    subprocess.run("python src/download_data.py --out data", shell=True, check=True)
    subprocess.run("python src/preprocess.py --root data/firemaker/firemaker/300dpi --out data/patches_v1", shell=True, check=True)
    subprocess.run("python src/make_split.py --patches data/patches_v1", shell=True, check=True)
if "excluded" not in open("data/patches_v1/split.json").read():   # kopya p3'lü 2 yazarı testten çıkar (148 yazar)
    subprocess.run("python src/quality_check.py --root data/firemaker/firemaker/300dpi --patches data/patches_v1", shell=True, check=True)
for d in ("ckpt", "logs", "tables"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

# Eğitim: kesilirse aynı hücreyi tekrar çalıştır, biten model atlanır (sonuc_*.csv varsa).
!python src/hybrid_net.py --arch cnn,kapi_kilik --seeds 1 --elastic 0.05 --ckpt {OUT}/ckpt --logs {OUT}/logs --out {OUT}/tables

# Yeni modellerle iyileştirme değerlendirmesi (eski modeller de karşılaştırma için dahil)
if not KAGGLE:
    bul = sorted(glob.glob("/content/drive/MyDrive/**/hib_kapi_kilik_s1.pt", recursive=True))
    bul = [b for b in bul if "rapor4_elastik" not in b]
    if bul:
        for f in glob.glob(os.path.dirname(bul[0]) + "/*_s1.pt"):
            shutil.copy(f, f"{OUT}/ckpt/")
!python src/improve.py --ckpt_dir {OUT}/ckpt --models hib_cnn_el_s1,hib_kapi_kilik_el_s1,hib_cnn_s1,hib_kapi_kilik_s1 --out {OUT}/improve
print("Bitti. Sonuçlar:", OUT)
