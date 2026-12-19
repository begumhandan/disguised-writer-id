"""Adli karar destek demosu (H5): kılıklı bir el yazısı sayfası için şüpheli sıralaması + tahmini kılık + uyarı.

Ne yapar
--------
1. Galeri: test yazarlarının (148 kişi) DOĞAL sayfaları (p1 + p4) referans olarak gömülür (bir kez, önbelleğe alınır).
2. Sorgu: kullanıcı bir sayfa yükler ya da test yazarlarından birinin sayfasını seçer (ör. kılıklı p3).
   Sayfa, eğitimdeki ile aynı biçimde yamalara bölünür, her yama için iskelet grafı çıkarılır.
3. Kılık-Koşullu Görsel-Topolojik Füzyon Ağı her aday için göreli kılığı (Δ = sorgu - aday) tahmin eder,
   kapı α(Δ) ile görsel ve topolojik kolu birleştirir ve benzerliği hesaplar.
4. Çıktı: ilk 10 şüpheli, en olası adaya göre tahmini kılık (eğim, boyut, kalem) ve kılık şiddetine göre uyarı.

Bu bir KARAR DESTEK aracıdır: kesin kimlik tespiti yapmaz. Gerçekçi kılıklı senaryoda (A) doğru yazar
ilk 10'da yaklaşık %45 oranında yer alır; sonuç uzman incelemesinin yerine geçmez.

Kullanım (Colab, GPU önerilir ama CPU'da da çalışır):
    python src/demo.py --ckpt /content/drive/MyDrive/rapor2_hibrit/ckpt/hib_kapi_kilik_s1.pt \
        --patches data/patches_v1 --graphs data/graphs_v1 --root data/firemaker/firemaker/300dpi --share
"""
import argparse
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import build_graphs as bg  # noqa: E402
import evaluate as ev  # noqa: E402
import preprocess as pp  # noqa: E402
from hybrid_net import HybridNet, load_all, norm, to_dev  # noqa: E402

PAGE_DIR = {"p1": "p1-copy-normal", "p2": "p2-copy-upper", "p3": "p3-copy-forged", "p4": "p4-self-natural"}
PAGE_NAME = {"p3": "p3 – kılıklı (sahte) yazı", "p2": "p2 – büyük harf", "p4": "p4 – doğal serbest yazı",
             "p1": "p1 – normal kopya"}
# Kılık şiddeti eşikleri: stil başının |Δ| büyüklüğünün insan etiketleriyle karşılaştırılmasından
# (ortalama |Δ|: Az 0,17 / Orta 0,22 / Çok 0,27; Rapor 3).
ESIK_ORTA, ESIK_YUKSEK = 0.19, 0.25


# ----------------------------------------------------------------------------- yardımcılar
def autocast(dev):
    return torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def embed_patches(net, d, dev, bs=128):
    """Bir sayfanın yamaları -> (zc ort, zg ort, s ort)."""
    zcs, zgs, ss = [], [], []
    n = len(d["x"])
    for i in range(0, n, bs):
        items = [(d, j) for j in range(i, min(n, i + bs))]
        x, nodes, nmask, edges = to_dev(items, dev)
        with autocast(dev):
            zc, zg, s = net.branches(norm(x), nodes, nmask, edges)
        zcs.append(zc.float().cpu())
        zgs.append(zg.float().cpu())
        ss.append(s.float().cpu())
    return tuple(torch.cat(v).mean(0).numpy() for v in (zcs, zgs, ss))


def page_from_array(a):
    """Gri sayfa dizisi -> yama + graf sözlüğü (eğitimdeki ön işlemle aynı)."""
    x, pos = pp.to_patches(a)
    if len(x) == 0:
        raise ValueError("Sayfada yeterli mürekkep bulunamadı.")
    n = len(x)
    nodes = np.zeros((n, bg.NMAX, bg.NF), np.float16)
    nmask = np.zeros((n, bg.NMAX), bool)
    edges = -np.ones((n, bg.EMAX, 2), np.int16)
    for i in range(n):
        f, e, _ = bg.patch_graph(x[i])
        nodes[i, :len(f)] = f
        nmask[i, :len(f)] = True
        edges[i, :len(e)] = e
    return dict(x=x, pos=pos, nodes=nodes, nmask=nmask, edges=edges)


def upload_to_array(path, firemaker_form):
    if firemaker_form:
        return pp.body(path)                                        # Firemaker form kırpması + 0,5 ölçek
    g = Image.open(path).convert("L")
    if max(g.size) > 2600:                                          # 300 dpi taramayı eğitim ölçeğine indir
        g = g.resize((int(g.width * pp.SCALE), int(g.height * pp.SCALE)), Image.LANCZOS)
    a = np.array(g)
    ink = a < pp.INK_THR
    rows, cols = np.where(ink.sum(1) > 15)[0], np.where(ink.sum(0) > 15)[0]
    if len(rows) and len(cols):
        a = a[max(rows[0] - 10, 0):rows[-1] + 10, max(cols[0] - 10, 0):cols[-1] + 10]
    return a


def page_file(root, w, p):
    d = os.path.join(root, PAGE_DIR[p])
    for f in sorted(os.listdir(d)):
        if f.startswith(w) and f.endswith(".tif"):
            return os.path.join(d, f)
    return None


def thumb(a, width=700):
    im = Image.fromarray(a)
    return im.resize((width, int(im.height * width / im.width)))


def kilik_metni(dl):
    """Δ (sorgu - aday) -> okunur kılık tahmini."""
    # s, içerik küçüldükçe artar (eşdeğişkenlik: büyük ölçek parametresi = daha küçük yazı),
    # bu yüzden sorgunun adaya göre boyut değişimi exp(-Δ) - 1 (eksi = küçülme).
    egim = math.degrees(math.atan(dl[0]))
    yatay, dikey = (math.exp(-dl[1]) - 1) * 100, (math.exp(-dl[2]) - 1) * 100
    kalem = "kalınlaşmış" if dl[3] > 0.33 else "incelmiş" if dl[3] < -0.33 else "benzer"
    return egim, yatay, dikey, kalem


# ----------------------------------------------------------------------------- model + galeri
class Demo:
    def __init__(self, a):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.root = a.root
        self.net = HybridNet("kapi_kilik").to(self.dev)
        self.net.load_state_dict(torch.load(a.ckpt, map_location=self.dev))
        self.net.eval()
        split = ev.load_split(a.patches)
        self.writers = list(split["test"])
        cache = a.cache or os.path.join(os.path.dirname(a.ckpt), "demo_galeri_" + os.path.basename(a.ckpt) + ".npz")
        if os.path.exists(cache):
            z = np.load(cache)
            self.G = (z["zc"], z["zg"], z["s"])
            self.Qcache = {k: z[k] for k in z.files if k.startswith("q_")}
            print("Galeri önbellekten yüklendi:", cache)
        else:
            print("Galeri hazırlanıyor (148 yazar × p1+p4, bir kez)...")
            D = load_all(a.patches, a.graphs, self.writers, ["p1", "p2", "p3", "p4"])
            R, Q = [], {}
            for w in self.writers:
                nat = {k: np.concatenate([D[(w, "p1")][k], D[(w, "p4")][k]]) for k in ("x", "nodes", "nmask", "edges")}
                R.append(embed_patches(self.net, nat, self.dev))
                for p in ("p2", "p3", "p4"):                           # hazır sorgular (hızlı seçim için)
                    zc, zg, s = embed_patches(self.net, D[(w, p)], self.dev)
                    Q[f"q_{w}_{p}"] = np.concatenate([zc, zg, s])
            self.G = tuple(np.stack([r[k] for r in R]) for k in range(3))
            self.Qcache = Q
            np.savez_compressed(cache, zc=self.G[0], zg=self.G[1], s=self.G[2], **Q)
            print("Galeri kaydedildi:", cache)

    @torch.no_grad()
    def rank(self, q):
        qc, qg, qs = (torch.from_numpy(v).to(self.dev)[None] for v in q)
        Rc, Rg, Rs = (torch.from_numpy(v).to(self.dev) for v in self.G)
        delta = qs - Rs                                                     # her aday için göreli kılık
        al = self.net.alpha(delta).float()
        zq = self.net.fuse(al, qc.expand_as(Rc), qg.expand_as(Rg))
        zr = self.net.fuse(al, Rc, Rg)
        S = (zq * zr).sum(-1).cpu().numpy()
        return S, al.mean(-1).cpu().numpy(), delta.cpu().numpy()

    def run(self, mode, writer, page, upload, firemaker_form):
        if mode == "Veri setinden seç":
            if writer not in self.writers:
                raise ValueError(f"{writer} test kümesinde değil; test yazarlarından birini seçin (ör. {self.writers[0]}).")
            v = self.Qcache[f"q_{writer}_{page}"]
            q = (v[:256], v[256:512], v[512:])
            pf = page_file(self.root, writer, page)
            qimg = thumb(pp.body(pf)) if pf else None
            gercek = writer
        else:
            if upload is None:
                raise ValueError("Bir sayfa görüntüsü yükleyin.")
            a = upload_to_array(upload, firemaker_form)
            q = embed_patches(self.net, page_from_array(a), self.dev)
            qimg, gercek = thumb(a), None

        S, al, delta = self.rank(q)
        order = np.argsort(-S)
        rows = []
        for r, j in enumerate(order[:10], 1):
            eg, ya, di, ka = kilik_metni(delta[j])
            rows.append({"Sıra": r, "Yazar": self.writers[j], "Benzerlik": round(float(S[j]), 3),
                         "Görsel kol ağırlığı α": round(float(al[j]), 2), "Eğim farkı (°)": round(eg, 1),
                         "Genişlik değişimi (%)": round(ya, 0), "Yükseklik değişimi (%)": round(di, 0), "Kalem": ka})
        tab = pd.DataFrame(rows)

        top = order[:10]                                                    # gerçek yazar bilinmediği için
        dmed = np.median(delta[top], 0)                                     # ilk 10 adaya göre ortanca kılık
        eg, ya, di, ka = kilik_metni(dmed)
        siddet = float(np.median(np.linalg.norm(delta[top][:, :3], axis=1)))
        amed = float(np.median(al[top]))
        if siddet >= ESIK_YUKSEK:
            seviye, uyari = "YÜKSEK", ("⚠️ **Yüksek kılık tahmini.** Yazı biçimi doğal örneklerden belirgin biçimde "
                                      "değiştirilmiş görünüyor; bu düzeyde kılıkta sistemin isabeti düşer. "
                                      "Sıralamayı yalnızca inceleme önceliği olarak kullanın, uzman karşılaştırması şarttır.")
        elif siddet >= ESIK_ORTA:
            seviye, uyari = "ORTA", ("⚠️ **Orta düzey kılık tahmini.** İlk 10 aday birlikte incelenmeli; "
                                    "tek bir adaya dayanarak karar verilmemeli.")
        else:
            seviye, uyari = "DÜŞÜK", ("ℹ️ **Düşük kılık tahmini.** Yazı doğal örneklere yakın görünüyor; "
                                     "sıralama daha güvenilirdir ancak yine de uzman doğrulaması gerekir.")
        md = [f"### Tahmini kılık (ilk 10 adaya göre ortanca): **{seviye}**  (|Δ| = {siddet:.2f})",
              f"- **Eğim farkı:** {eg:+.1f}°  ·  **Genişlik:** {ya:+.0f}%  ·  **Yükseklik:** {di:+.0f}%  ·  **Kalem:** {ka}"
              "  _(eksi = sorgudaki yazı küçülmüş)_",
              f"- Kapı görsel kola ortanca **α = {amed:.2f}**, iskelet (topolojik) kola **{1 - amed:.2f}** ağırlık verdi.",
              "", uyari]
        if gercek is not None:
            rk = int(np.where(order == self.writers.index(gercek))[0][0]) + 1
            jg = self.writers.index(gercek)
            g_eg, g_ya, g_di, _ = kilik_metni(delta[jg])
            md += ["", f"**Doğrulama (gerçek yazar {gercek}):** sıralamada **{rk}.** sırada"
                   + (" ✅" if rk <= 10 else " ❌ (ilk 10'da değil)"),
                   f"- Gerçek yazara göre tahmini kılık: eğim {g_eg:+.1f}°, genişlik {g_ya:+.0f}%, yükseklik {g_di:+.0f}% "
                   f"(|Δ| = {float(np.linalg.norm(delta[jg][:3])):.2f})"]
        md += ["", "_Karar destek çıktısıdır; kesin kimlik tespiti değildir. Gerçekçi kılıklı senaryoda doğru yazar "
               "ilk 10'da yaklaşık %45 oranında yer alır._"]

        cands = []
        for j in order[:3]:
            pf = page_file(self.root, self.writers[j], "p4")
            if pf:
                cands.append((thumb(pp.body(pf), 500), f"{self.writers[j]} – doğal yazı (p4), benzerlik {S[j]:.3f}"))
        return qimg, "\n".join(md), tab, cands


# ----------------------------------------------------------------------------- arayüz
def build_ui(demo):
    import gradio as gr
    with gr.Blocks(title="Kılıklı El Yazısında Yazar Tanıma – Karar Destek") as ui:
        gr.Markdown("# Kılıklı El Yazısında Yazar Tanıma – Adli Karar Destek Demosu\n"
                    "Kılık-Koşullu Görsel-Topolojik Füzyon Ağı · YZM365 Adli Bilişim · Begüm Handan Demir\n\n"
                    "Sorgu sayfası, 148 test yazarının **doğal** yazı örnekleriyle karşılaştırılır. "
                    "Model kılıklı yazı görmeden eğitildi.")
        with gr.Row():
            with gr.Column(scale=1):
                mode = gr.Radio(["Veri setinden seç", "Görüntü yükle"], value="Veri setinden seç", label="Sorgu kaynağı")
                writer = gr.Dropdown(demo.writers, value=demo.writers[0], label="Yazar (test kümesi)")
                page = gr.Dropdown([(PAGE_NAME[p], p) for p in ("p3", "p2", "p4")], value="p3", label="Sayfa")
                upload = gr.Image(type="filepath", label="Sayfa görüntüsü (tif/png/jpg)", visible=False)
                fm = gr.Checkbox(value=True, label="Firemaker formu (üst/alt kenar kırpması uygula)", visible=False)
                btn = gr.Button("Şüphelileri sırala", variant="primary")
            with gr.Column(scale=2):
                qimg = gr.Image(label="Sorgu sayfası", interactive=False)
                info = gr.Markdown()
        tab = gr.Dataframe(label="İlk 10 şüpheli (göreli kılık: sorgu − aday)", wrap=True)
        gal = gr.Gallery(label="İlk 3 adayın doğal yazısı", columns=3, height="auto")

        def toggle(m):
            sel = m == "Veri setinden seç"
            return (gr.update(visible=sel), gr.update(visible=sel), gr.update(visible=not sel), gr.update(visible=not sel))
        mode.change(toggle, mode, [writer, page, upload, fm])
        btn.click(demo.run, [mode, writer, page, upload, fm], [qimg, info, tab, gal])
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="hib_kapi_kilik_s*.pt")
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--graphs", default="data/graphs_v1")
    ap.add_argument("--root", default="data/firemaker/firemaker/300dpi")
    ap.add_argument("--cache", default=None, help="galeri önbelleği (.npz)")
    ap.add_argument("--share", action="store_true", help="herkese açık geçici bağlantı (Colab için)")
    ap.add_argument("--selftest", default=None, help="arayüzsüz deneme: yazar kimliği (ör. 001)")
    a = ap.parse_args()
    demo = Demo(a)
    if a.selftest:
        if a.selftest not in demo.writers:
            print(f"{a.selftest} test kümesinde değil; {demo.writers[0]} ile deneniyor.")
            a.selftest = demo.writers[0]
        _, md, tab, _ = demo.run("Veri setinden seç", a.selftest, "p3", None, True)
        print(md)
        print(tab.to_string(index=False))
        return
    build_ui(demo).launch(share=a.share)


if __name__ == "__main__":
    main()
