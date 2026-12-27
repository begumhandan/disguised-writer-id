# === YZM365 · Rapor 4 · HÜCRE 1: Sistem iyileştirme (yeniden eğitim YOK) — Colab okul hesabı, GPU: T4 ===
# Kılığı geri alma, çoklu deneme, yama ağırlıklandırma, model birleştirme, mutlak kılık ölçüsü.
# Süre: veri hazırsa ~30-40 dk; değilse +15 dk.
import os, getpass, subprocess, glob, shutil
from google.colab import drive
drive.mount("/content/drive")
os.chdir("/content")
if not os.path.exists("/content/disguised-writer-id"):
    tok = getpass.getpass("GitHub token: ")
    subprocess.run(["git", "clone", f"https://{tok}@github.com/begumhandan/disguised-writer-id.git"], check=True)
os.chdir("/content/disguised-writer-id")
subprocess.run(["git", "pull"], check=True)
assert os.path.exists("src/improve.py"), "src/improve.py depoda yok: önce GitHub'a yükle"
subprocess.run("pip -q install timm scikit-image", shell=True, check=True)

if not os.path.exists("data/patches_v1/split.json"):
    subprocess.run("python src/download_data.py --out data", shell=True, check=True)
    subprocess.run("python src/preprocess.py --root data/firemaker/firemaker/300dpi --out data/patches_v1", shell=True, check=True)
    subprocess.run("python src/make_split.py --patches data/patches_v1", shell=True, check=True)
if "excluded" not in open("data/patches_v1/split.json").read():   # kopya p3'lü 2 yazarı testten çıkar (148 yazar)
    subprocess.run("python src/quality_check.py --root data/firemaker/firemaker/300dpi --patches data/patches_v1", shell=True, check=True)
if not os.path.exists("data/graphs_v1") or len(os.listdir("data/graphs_v1")) < 1000:
    subprocess.run("python src/build_graphs.py --patches data/patches_v1 --out data/graphs_v1 --check ''", shell=True, check=True)

bul = sorted(glob.glob("/content/drive/MyDrive/**/hib_kapi_kilik_s1.pt", recursive=True))
print("Bulunan model dosyaları:", bul)
assert bul, "Drive'da hib_kapi_kilik_s1.pt bulunamadı: Colab'da okul hesabının Drive'ı mı bağlı?"
CKPT = os.path.dirname(bul[0])
print("Model klasörü:", CKPT, "->", sorted(os.path.basename(f) for f in glob.glob(CKPT + "/*.pt")))
!python src/improve.py --ckpt_dir {CKPT} --out results/improve

OUT = "/content/drive/MyDrive/rapor4_iyilestirme"
os.makedirs(OUT, exist_ok=True)
for f in glob.glob("results/improve/*"):
    shutil.copy(f, OUT)
print("Sonuçlar Drive'da:", OUT)
