# === YZM365 · Final demo (Colab, okul hesabı, GPU: T4) ===
# Final sistem: iki görsel model + stil başıyla kılık geri alma. İki sekme: şüpheli sıralama, doğrulama (LR).
import os, getpass, subprocess, glob
from google.colab import drive
drive.mount("/content/drive")
os.chdir("/content")
if not os.path.exists("/content/disguised-writer-id"):
    tok = getpass.getpass("GitHub token: ")
    subprocess.run(["git", "clone", f"https://{tok}@github.com/begumhandan/disguised-writer-id.git"], check=True)
os.chdir("/content/disguised-writer-id")
subprocess.run(["git", "pull"], check=True)
for f in ("src/demo.py", "src/improve.py"):
    assert os.path.exists(f), f + " depoda yok: önce GitHub'a yükle"
subprocess.run("pip -q install gradio timm scikit-image", shell=True, check=True)

if not os.path.exists("data/patches_v1/split.json"):
    subprocess.run("python src/download_data.py --out data", shell=True, check=True)
    subprocess.run("python src/preprocess.py --root data/firemaker/firemaker/300dpi --out data/patches_v1", shell=True, check=True)
    subprocess.run("python src/make_split.py --patches data/patches_v1", shell=True, check=True)
if "excluded" not in open("data/patches_v1/split.json").read():   # kopya p3'lü 2 yazarı testten çıkar (148 yazar)
    subprocess.run("python src/quality_check.py --root data/firemaker/firemaker/300dpi --patches data/patches_v1", shell=True, check=True)
if not os.path.exists("data/graphs_v1") or len(os.listdir("data/graphs_v1")) < 1000:
    subprocess.run("python src/build_graphs.py --patches data/patches_v1 --out data/graphs_v1 --check ''", shell=True, check=True)

CKPT = "/content/drive/MyDrive/rapor4_elastik/ckpt"   # hib_cnn_s1.pt + hib_cnn_el_s1.pt (final sistem)
assert os.path.exists(f"{CKPT}/hib_cnn_el_s1.pt"), "Elastik model yok: önce 07 numaralı hücreyi çalıştır"
print("Model klasörü:", CKPT)
!python src/demo.py --ckpt_dir {CKPT} --selftest 152
!python src/demo.py --ckpt_dir {CKPT} --share
