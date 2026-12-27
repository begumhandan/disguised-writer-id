# === YZM365 · Kappa için etiketleme sayfaları (Colab, okul hesabı; GPU gerekmez) ===
# 30 yazar için solda normal yazı (p1), sağda kılıklı yazı (p3) olan bir PDF üretir ve Drive'a kaydeder.
import os, sys
from google.colab import drive
drive.mount("/content/drive")
os.chdir("/content/disguised-writer-id")          # dünkü demo hücresinin klonladığı depo
if not os.path.exists("data/firemaker/firemaker/300dpi"):
    os.system("python src/download_data.py --out data")
sys.path.insert(0, "src")
import preprocess as pp
from PIL import Image, ImageDraw, ImageFont

ROOT = "data/firemaker/firemaker/300dpi"
YAZARLAR = "480,402,411,564,575,573,435,519,219,556,300,450,377,496,449,581,158,427,587,432,171,499,439,431,578,557,397,517,281,313".split(",")
def sayfa(w, klasor):
    f = [x for x in sorted(os.listdir(os.path.join(ROOT, klasor))) if x.startswith(w)][0]
    return Image.fromarray(pp.body(os.path.join(ROOT, klasor, f))).convert("RGB")

import matplotlib
font = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf"), 40)
pages = []
for i, w in enumerate(YAZARLAR, 1):
    a, b = sayfa(w, "p1-copy-normal"), sayfa(w, "p3-copy-forged")
    h = 1100
    a = a.resize((int(a.width * h / a.height), h)); b = b.resize((int(b.width * h / b.height), h))
    P = Image.new("RGB", (a.width + b.width + 90, h + 130), "white")
    P.paste(a, (30, 110)); P.paste(b, (a.width + 60, 110))
    d = ImageDraw.Draw(P)
    d.text((30, 25), f"Sıra {i}  ·  Yazar {w}", fill="black", font=font)
    d.text((30, 75), "NORMAL yazı", fill=(31, 58, 95), font=font)
    d.text((a.width + 60, 75), "KILIKLI yazı", fill=(160, 40, 40), font=font)
    d.line([(a.width + 45, 100), (a.width + 45, h + 120)], fill="gray", width=3)
    pages.append(P)
out = "/content/drive/MyDrive/kappa_etiketleme_sayfalari.pdf"
pages[0].save(out, save_all=True, append_images=pages[1:], resolution=100)
print("Hazır:", out, "|", len(pages), "sayfa")
