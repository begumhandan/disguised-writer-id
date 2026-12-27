"""Adli karar destek demosu (final sistem): kılıklı bir el yazısı sayfası için
  (1) şüpheli sıralaması + tahmini kılık + uyarı,
  (2) doğrulama: "bu yazı bu kişiye mi ait?" sorusuna olabilirlik oranı (LR) ile cevap.

Final sistem (doğrulama kümesinde seçildi): iki görsel modelin birleşimi (hib_cnn_s1 + hib_cnn_el_s1)
+ stil başıyla adaydan bağımsız kılık geri alma (sorgu sayfası, galerinin ortalama stiline doğru ters dönüşümle
düzeltilir). İstenirse --ckpts ile hibrit modeller de verilebilir.

Bu bir KARAR DESTEK aracıdır, kesin kimlik tespiti yapmaz. Gerçekçi kılıklı senaryoda doğru yazar ilk 10'da
yaklaşık %47 oranında yer alır; LR'ler kılıklı yazıda yanıltıcı olabilir (Rapor 3). Sonuç uzman incelemesinin
yerine geçmez.

Kullanım (Colab, GPU önerilir):
    python src/demo.py --ckpt_dir /content/drive/MyDrive/rapor2_hibrit/ckpt --share
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(__file__))
import build_graphs as bg  # noqa: E402
import evaluate as ev  # noqa: E402
import hybrid_net as hn  # noqa: E402
import preprocess as pp  # noqa: E402
from improve import GRID, autocast, n_identity, nearest_grid  # noqa: E402

PAGE_DIR = {"p1": "p1-copy-normal", "p2": "p2-copy-upper", "p3": "p3-copy-forged", "p4": "p4-self-natural"}
PAGE_NAME = {"p3": "p3 – kılıklı (sahte) yazı", "p2": "p2 – büyük harf", "p4": "p4 – doğal serbest yazı",
             "p1": "p1 – normal kopya"}
# Kılık şiddeti eşikleri: stil başının |Δ| büyüklüğü ile insan etiketlerinin karşılaştırılmasından
# (ortalama |Δ|: Az 0,17 / Orta 0,23 / Çok 0,27; Rapor 3).
ESIK_ORTA, ESIK_YUKSEK = 0.19, 0.25


# ----------------------------------------------------------------------------- gömme
@torch.no_grad()
def embed(net, d, dev, theta=None, bs=128):
    """Sayfa yamaları -> sayfa ortalaması (zc, zg, s). theta verilirse yamalar önce o dönüşümle düzeltilir."""
    n = len(d["x"])
    zc_s, zg_s, s_s = 0, 0, 0
    for i in range(0, n, bs):
        items = [(d, j) for j in range(i, min(n, i + bs))]
        x, nodes, nmask, edges = hn.to_dev(items, dev)
        if theta is not None:
            th = torch.as_tensor(theta, device=dev, dtype=torch.float32)[None].expand(len(x), 4).contiguous()
            nn_ = n_identity(len(x), dev)
            x = hn.disguise_image(x, th, nn_)
            if net.arch != "cnn":
                nodes, nmask, edges = hn.disguise_graph(nodes, nmask, edges, th, nn_, 0.0)
        with autocast(dev):
            zc, zg, s = net.branches(hn.norm(x), nodes, nmask, edges)
        zc_s, zg_s, s_s = zc_s + zc.float().sum(0), zg_s + zg.float().sum(0), s_s + s.float().sum(0)
    return zc_s / n, zg_s / n, s_s / n


def merge(dicts):
    return {k: np.concatenate([d[k] for d in dicts]) for k in ("x", "nodes", "nmask", "edges")}


def page_from_array(a, need_graph):
    """Gri sayfa dizisi -> yama (+ graf) sözlüğü (eğitimdeki ön işlemle aynı)."""
    x, pos = pp.to_patches(a)
    if len(x) == 0:
        raise ValueError("Sayfada yeterli mürekkep bulunamadı.")
    n = len(x)
    nodes = np.zeros((n, bg.NMAX, bg.NF), np.float16)
    nmask = np.zeros((n, bg.NMAX), bool)
    edges = -np.ones((n, bg.EMAX, 2), np.int16)
    if need_graph:
        for i in range(n):
            f, e, _ = bg.patch_graph(x[i])
            nodes[i, :len(f)] = f
            nmask[i, :len(f)] = True
            edges[i, :len(e)] = e
    else:
        nmask[:, 0] = True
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
    """Δ (sorgu - aday) -> okunur kılık. s, içerik küçüldükçe artar: boyut değişimi exp(-Δ) - 1 (eksi = küçülme)."""
    egim = math.degrees(math.atan(dl[0]))
    yatay, dikey = (math.exp(-dl[1]) - 1) * 100, (math.exp(-dl[2]) - 1) * 100
    kalem = "kalınlaşmış" if dl[3] > 0.33 else "incelmiş" if dl[3] < -0.33 else "benzer"
    return egim, yatay, dikey, kalem


def lr_sozel(l10):
    """ENFSI tarzı sözel ölçek (log10 LR)."""
    a = abs(l10)
    if a < 0.3:
        return "Kanıt iki hipotezi ayırt etmiyor (LR ≈ 1)"
    g = "zayıf" if a < 1 else "orta" if a < 2 else "orta-güçlü" if a < 3 else "güçlü"
    yon = "aynı yazar" if l10 > 0 else "farklı yazar"
    return f"**{g}** destek: “{yon}” hipotezi"


# ----------------------------------------------------------------------------- sistem
class System:
    def __init__(self, a):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.root = a.root
        self.nets = []
        for c in a.ckpts.split(","):
            arch = c.replace("hib_", "").rsplit("_s", 1)[0].replace("_el", "")
            net = hn.HybridNet(arch).to(self.dev)
            net.load_state_dict(torch.load(os.path.join(a.ckpt_dir, c + ".pt"), map_location=self.dev))
            net.eval()
            self.nets.append(net)
        self.need_graph = any(n.arch != "cnn" for n in self.nets)
        self.names = a.ckpts
        split = ev.load_split(a.patches)
        self.writers = list(split["test"])
        self.val = list(split["val"])
        print(f"Modeller: {a.ckpts} | test yazarı {len(self.writers)} | yamalar yükleniyor...")
        self.D = hn.load_all(a.patches, a.graphs, self.writers, ["p1", "p2", "p3", "p4"])
        Dv = hn.load_all(a.patches, a.graphs, self.val, ["p1", "p3", "p4"])
        # galeri: her model için test yazarlarının doğal sayfaları (p1 + p4)
        self.G = [self._gallery(net, self.D, self.writers) for net in self.nets]
        # LR kalibrasyonu: YALNIZ doğrulama yazarlarıyla (test yazarları kullanılmaz)
        self.cal = {}
        for name, qp, refp in (("normal", "p4", ("p1",)), ("kilikli", "p3", ("p1", "p4"))):
            Gq = [self._gallery(net, Dv, self.val, pages=refp) for net in self.nets]
            S = np.stack([self._scores(Dv[(w, qp)], Gq, True)[0] for w in self.val])
            y = np.eye(len(self.val), dtype=bool)
            m = LogisticRegression(class_weight="balanced", C=1e4).fit(S.reshape(-1, 1), y.ravel())
            self.cal[name] = (m.intercept_[0] / np.log(10), m.coef_[0, 0] / np.log(10))
        print("Hazır. LR kalibrasyonu (doğrulama yazarları):", {k: tuple(round(v, 2) for v in c) for k, c in self.cal.items()})

    def _gallery(self, net, D, W, pages=("p1", "p4")):
        R = [embed(net, merge([D[(w, p)] for p in pages]), self.dev) for w in W]
        return tuple(torch.stack([r[k] for r in R]) for k in range(3)) + (net,)

    @torch.no_grad()
    def _scores(self, d, G, undo):
        """Bir sorgu sayfası -> (benzerlik [C], ortalama Δ [C, 4], ortalama α [C])."""
        S, Dl, Al = 0, 0, 0
        for Rc, Rg, Rs, net in G:
            qc, qg, qs = embed(net, d, self.dev)
            if undo:                                                   # adaydan bağımsız kılık geri alma
                g0 = int(nearest_grid((Rs[:, :3].mean(0) - qs[:3])[None])[0])
                qc, qg, _ = embed(net, d, self.dev, theta=GRID[g0])
            C = Rc.shape[0]
            delta = qs[None] - Rs
            al = net.alpha(delta).float()
            q = net.fuse(al, qc[None].expand(C, -1), qg[None].expand(C, -1))
            r = net.fuse(al, Rc, Rg)
            S, Dl, Al = S + (q * r).sum(-1), Dl + delta, Al + al.mean(-1)
        k = len(G)
        return (S / k).cpu().numpy(), (Dl / k).cpu().numpy(), (Al / k).cpu().numpy()

    def _query(self, mode, writer, page, upload, firemaker_form):
        if mode == "Veri setinden seç":
            if writer not in self.writers:
                raise ValueError(f"{writer} test kümesinde değil; test yazarlarından birini seçin.")
            pf = page_file(self.root, writer, page)
            return self.D[(writer, page)], (thumb(pp.body(pf)) if pf else None), writer
        if upload is None:
            raise ValueError("Bir sayfa görüntüsü yükleyin.")
        a = upload_to_array(upload, firemaker_form)
        return page_from_array(a, self.need_graph), thumb(a), None

    def lr(self, s, which):
        b0, b1 = self.cal[which]
        return b0 + b1 * s

    # ------------------------------------------------------------- sekme 1: sıralama
    def run(self, mode, writer, page, upload, firemaker_form, undo):
        d, qimg, gercek = self._query(mode, writer, page, upload, firemaker_form)
        S, delta, al = self._scores(d, self.G, undo)
        order = np.argsort(-S)
        rows = []
        for r, j in enumerate(order[:10], 1):
            eg, ya, di, ka = kilik_metni(delta[j])
            rows.append({"Sıra": r, "Yazar": self.writers[j], "Benzerlik": round(float(S[j]), 3),
                         "LR (normal ayarlı)": f"{10 ** self.lr(S[j], 'normal'):.2g}",
                         "Eğim farkı (°)": round(eg, 1), "Genişlik (%)": round(ya, 0), "Yükseklik (%)": round(di, 0),
                         "Kalem": ka})
        tab = pd.DataFrame(rows)
        top = order[:10]
        eg, ya, di, ka = kilik_metni(np.median(delta[top], 0))
        siddet = float(np.median(np.linalg.norm(delta[top][:, :3], axis=1)))
        if siddet >= ESIK_YUKSEK:
            seviye, uyari = "YÜKSEK", ("⚠️ **Yüksek kılık tahmini.** Bu düzeyde kılıkta sistemin isabeti belirgin düşer "
                                      "(doğru yazar ilk 10'da ≈ %20). Sıralamayı yalnızca inceleme önceliği olarak kullanın.")
        elif siddet >= ESIK_ORTA:
            seviye, uyari = "ORTA", "⚠️ **Orta düzey kılık tahmini.** İlk 10 aday birlikte incelenmeli."
        else:
            seviye, uyari = "DÜŞÜK", ("ℹ️ **Düşük kılık tahmini** (ilk 10 adaya göre). Not: başarılı bir kılıkta adaylar da "
                                     "kılıklı yazıya benzediği için kılık olduğundan düşük görünebilir (Rapor 3, sınırlılık).")
        md = [f"### Tahmini kılık (ilk 10 adaya göre ortanca): **{seviye}**  (|Δ| = {siddet:.2f})",
              f"- **Eğim farkı:** {eg:+.1f}°  ·  **Genişlik:** {ya:+.0f}%  ·  **Yükseklik:** {di:+.0f}%  ·  **Kalem:** {ka}"
              "  _(eksi = sorgudaki yazı küçülmüş)_",
              f"- Sistem: {self.names}  ·  kılık geri alma: **{'açık' if undo else 'kapalı'}**", "", uyari]
        if gercek is not None:
            jg = self.writers.index(gercek)
            rk = int(np.where(order == jg)[0][0]) + 1
            g_eg, g_ya, g_di, _ = kilik_metni(delta[jg])
            md += ["", f"**Doğrulama (gerçek yazar {gercek}):** sıralamada **{rk}.** sırada"
                   + (" ✅" if rk <= 10 else " ❌ (ilk 10'da değil)"),
                   f"- Gerçek yazara göre tahmini kılık: eğim {g_eg:+.1f}°, genişlik {g_ya:+.0f}%, yükseklik {g_di:+.0f}% "
                   f"(|Δ| = {float(np.linalg.norm(delta[jg][:3])):.2f})"]
        md += ["", "_Karar destek çıktısıdır; kesin kimlik tespiti değildir._"]
        cands = []
        for j in order[:3]:
            pf = page_file(self.root, self.writers[j], "p4")
            if pf:
                cands.append((thumb(pp.body(pf), 500), f"{self.writers[j]} – doğal yazı (p4), benzerlik {S[j]:.3f}"))
        return qimg, "\n".join(md), tab, cands

    # ------------------------------------------------------------- sekme 2: doğrulama (LR)
    def verify(self, aday, mode, writer, page, upload, firemaker_form, undo):
        if aday not in self.writers:
            raise ValueError("Bir aday (şüpheli) yazar seçin.")
        d, qimg, gercek = self._query(mode, writer, page, upload, firemaker_form)
        S, delta, _ = self._scores(d, self.G, undo)
        j = self.writers.index(aday)
        s = float(S[j])
        l_n, l_k = self.lr(s, "normal"), self.lr(s, "kilikli")
        siddet = float(np.linalg.norm(delta[j][:3]))
        eg, ya, di, ka = kilik_metni(delta[j])
        rk = int((S > s).sum()) + 1
        md = [f"### Soru: Bu yazı **{aday}** numaralı kişiye mi ait?",
              f"- Benzerlik: **{s:.3f}**  ({len(self.writers)} aday içinde {rk}. sırada)",
              f"- **LR (normal yazıyla ayarlı):** {10 ** l_n:.3g}  (log10 = {l_n:+.2f}) → {lr_sozel(l_n)}",
              f"- **LR (kılıklı yazıyla ayarlı):** {10 ** l_k:.3g}  (log10 = {l_k:+.2f}) → {lr_sozel(l_k)}",
              f"- Bu adaya göre tahmini kılık: eğim {eg:+.1f}°, genişlik {ya:+.0f}%, yükseklik {di:+.0f}%, kalem {ka} "
              f"(|Δ| = {siddet:.2f})", ""]
        if siddet >= ESIK_ORTA:
            md.append("⚠️ **Kılık tespit edildi.** Kılıklı yazıda normal ayarlı LR, gerçek yazarı **aklama** yönünde "
                      "yanıltabilir (Rapor 3: gerçek yazarların %74'ünde LR < 1). Bu durumda LR tek başına kanıt olarak "
                      "sunulmamalı; kılıklı ayarlı LR de yalnızca 20 doğrulama yazarıyla kalibre edilmiştir.")
        else:
            md.append("ℹ️ Belirgin kılık tespit edilmedi; LR yine de uzman değerlendirmesiyle birlikte yorumlanmalı.")
        if gercek is not None:
            md += ["", f"_Gerçek yazar: {gercek} → hipotez {'DOĞRU (aynı kişi)' if gercek == aday else 'YANLIŞ (farklı kişi)'}_"]
        pf = page_file(self.root, aday, "p4")
        return qimg, (thumb(pp.body(pf)) if pf else None), "\n".join(md)


# ----------------------------------------------------------------------------- arayüz
def build_ui(sysm):
    import gradio as gr

    def q_inputs():
        mode = gr.Radio(["Veri setinden seç", "Görüntü yükle"], value="Veri setinden seç", label="Sorgu kaynağı")
        writer = gr.Dropdown(sysm.writers, value=sysm.writers[0], label="Sorgu yazısının sahibi (test kümesi)")
        page = gr.Dropdown([(PAGE_NAME[p], p) for p in ("p3", "p2", "p4")], value="p3", label="Sayfa")
        upload = gr.Image(type="filepath", label="Sayfa görüntüsü (tif/png/jpg)", visible=False)
        fm = gr.Checkbox(value=True, label="Firemaker formu (üst/alt kenar kırpması)", visible=False)
        undo = gr.Checkbox(value=True, label="Kılığı geri al (stil başıyla düzeltme – final sistem)")

        def toggle(m):
            sel = m == "Veri setinden seç"
            return gr.update(visible=sel), gr.update(visible=sel), gr.update(visible=not sel), gr.update(visible=not sel)
        mode.change(toggle, mode, [writer, page, upload, fm])
        return mode, writer, page, upload, fm, undo

    with gr.Blocks(title="Kılıklı El Yazısında Yazar Tanıma – Karar Destek") as ui:
        gr.Markdown("# Kılıklı El Yazısında Yazar Tanıma – Adli Karar Destek Demosu\n"
                    "YZM365 Adli Bilişim · Begüm Handan Demir · Firemaker veri seti (148 test yazarı, eğitimde görülmedi)\n\n"
                    "Model kılıklı yazı görmeden eğitildi. Stil başı, sorgu ile aday arasındaki kılığı (eğim, boyut, kalem) ölçer.")
        with gr.Tab("1 · Şüpheli sıralama"):
            with gr.Row():
                with gr.Column(scale=1):
                    i1 = q_inputs()
                    b1 = gr.Button("Şüphelileri sırala", variant="primary")
                with gr.Column(scale=2):
                    qimg = gr.Image(label="Sorgu sayfası", interactive=False)
                    info = gr.Markdown()
            tab = gr.Dataframe(label="İlk 10 şüpheli (göreli kılık: sorgu − aday)", wrap=True)
            gal = gr.Gallery(label="İlk 3 adayın doğal yazısı", columns=3, height="auto", object_fit="contain")
            b1.click(sysm.run, list(i1), [qimg, info, tab, gal])
        with gr.Tab("2 · Doğrulama (aynı kişi mi? – LR)"):
            with gr.Row():
                with gr.Column(scale=1):
                    aday = gr.Dropdown(sysm.writers, value=sysm.writers[0], label="Şüpheli (aday) yazar")
                    i2 = q_inputs()
                    b2 = gr.Button("Karşılaştır", variant="primary")
                with gr.Column(scale=2):
                    with gr.Row():
                        qi2 = gr.Image(label="Sorgu (şüpheli belge)", interactive=False)
                        ai2 = gr.Image(label="Adayın doğal yazısı", interactive=False)
                    info2 = gr.Markdown()
            b2.click(sysm.verify, [aday] + list(i2), [qi2, ai2, info2])
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--ckpts", default="hib_cnn_s1,hib_cnn_el_s1", help="final sistem: iki görsel model (biri elastik)")
    ap.add_argument("--patches", default="data/patches_v1")
    ap.add_argument("--graphs", default="data/graphs_v1")
    ap.add_argument("--root", default="data/firemaker/firemaker/300dpi")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--selftest", default=None, help="arayüzsüz deneme: yazar kimliği (ör. 152)")
    a = ap.parse_args()
    sysm = System(a)
    if a.selftest:
        w = a.selftest if a.selftest in sysm.writers else sysm.writers[0]
        _, md, tab, _ = sysm.run("Veri setinden seç", w, "p3", None, True, True)
        print(md)
        print(tab.to_string(index=False))
        _, _, md2 = sysm.verify(w, "Veri setinden seç", w, "p3", None, True, True)
        print("\n" + md2)
        return
    build_ui(sysm).launch(share=a.share)


if __name__ == "__main__":
    main()
