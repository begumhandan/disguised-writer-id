# === YZM365 · Final demo (KAGGLE) ===
# Ön koşullar: Settings → Accelerator: GPU T4 x2 (ya da P100) · Internet: On
# Add-ons → Secrets → GH_TOKEN (GitHub token) · Sağda "Add Input" → yüklediğin model veri seti (hib_cnn_s1.pt ve hib_cnn_el_s1.pt — ikisi aynı veri setinde)
import os, subprocess, glob
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GH_TOKEN")
os.chdir("/kaggle/working")
if not os.path.exists("disguised-writer-id"):
    subprocess.run(["git", "clone", f"https://{tok}@github.com/begumhandan/disguised-writer-id.git"], check=True)
os.chdir("/kaggle/working/disguised-writer-id")
subprocess.run(["git", "pull"], check=True)
subprocess.run("pip -q install gradio timm scikit-image", shell=True, check=True)

if not os.path.exists("data/patches_v1/split.json"):
    subprocess.run("python src/download_data.py --out data", shell=True, check=True)
    subprocess.run("python src/preprocess.py --root data/firemaker/firemaker/300dpi --out data/patches_v1", shell=True, check=True)
    subprocess.run("python src/make_split.py --patches data/patches_v1", shell=True, check=True)
if "excluded" not in open("data/patches_v1/split.json").read():
    subprocess.run("python src/quality_check.py --root data/firemaker/firemaker/300dpi --patches data/patches_v1", shell=True, check=True)
if not os.path.exists("data/graphs_v1") or len(os.listdir("data/graphs_v1")) < 1000:
    subprocess.run("python src/build_graphs.py --patches data/patches_v1 --out data/graphs_v1 --check ''", shell=True, check=True)

bul = glob.glob("/kaggle/input/**/hib_cnn_s1.pt", recursive=True)
assert bul, "Model bulunamadı: sağdaki 'Add Input' ile model veri setini ekle"
CKPT = os.path.dirname(bul[0])
print("Model klasörü:", CKPT)
!python src/demo.py --ckpt_dir {CKPT} --selftest 152
!python src/demo.py --ckpt_dir {CKPT} --share
