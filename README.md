# Kılık Değiştirilmiş El Yazısında Gerçekçi Adli Senaryo

**Doğal Yazı Örneklerinden Stile Dayanıklı Yazar Tanıma**

*A Realistic Forensic Scenario for Disguised Handwriting: Style-Robust Writer Identification from Natural Handwriting Samples*

YZM365 Adli Bilişim dersi dönem projesi — Samsun Üniversitesi, 2026-2027 Güz
Öğrenci: Begüm Handan Demir · Danışman: Doç. Dr. Muammer Türkoğlu

Final raporu: [`docs/raporlar/YZM365_Final_Raporu_Begum_Demir.pdf`](docs/raporlar/YZM365_Final_Raporu_Begum_Demir.pdf)

---

## Problem

Adli el yazısı incelemesinde en zor vakalar, yazarın tanınmamak için yazısını bilerek değiştirdiği
(**kılık değiştirdiği**) belgelerdir. Gerçek bir vakada uzmanın elinde şüphelinin yalnızca **doğal**
yazı örnekleri bulunur; sorgulanan belge ise kılıklıdır.

Bu proje:

1. Gerçek adli durumu (**doğal referans → kılıklı sorgu**) yazar-ayrık ve sızıntısız bir değerlendirme
   protokolü olarak tanımlar,
2. Yayımlanmış yöntemleri bu senaryoda sınar,
3. Kılıklı yazıyı eğitimde **hiç görmeden** kılığa dayanıklı ve kılığı **ölçen** bir model önerir,
4. Sistemin ürettiği kanıtın (olabilirlik oranı, LR) kılıklı yazıda yanıltıcı olup olmadığını inceler.

Sistem karar vermez; adli belge uzmanına **sıralı aday listesi ve kılık uyarısı** sunan bir karar destek aracıdır.

## Değerlendirme senaryoları

| Senaryo | Referans | Sorgu | Anlamı |
|---|---|---|---|
| **A** (ana) | p1 + p4 (doğal) | p3 (kılıklı) | Gerçek adli durum |
| B | p1 | p4 | Kılıksız kontrol |
| C | p3 üst yarı | p3 alt yarı | Kılık içi kontrol (kılık → kılık) |
| D | p1 + p4 | p2 (büyük harf) | Başka bir stil değişimi |

Firemaker sayfaları: p1 normal kopya · p2 büyük harf kopya · p3 kılıklı kopya · p4 serbest doğal metin.
Ayrıntılar: [`docs/protokol.md`](docs/protokol.md)

## Önerilen model: Kılık-Koşullu Görsel-Topolojik Füzyon Ağı

![Model şeması](results/figures/model_semasi.png)

- **Görsel kol:** ResNet18 (ImageNet ön eğitimli), yama görüntüsünden 256 boyutlu temsil.
- **Topolojik kol:** yazı iskeletinden çıkarılan graf (uç, kesişim ve aralıklı noktalar) üzerinde GraphSAGE benzeri GNN.
- **Stil başı:** eğim, genişlik, yükseklik ve kalem kalınlığını ölçer; yalnızca yapay dönüşümlerle (eşdeğişkenlik kaybı) eğitilir.
- **Kılık-koşullu kapı:** sorgu ile aday arasındaki ölçülen kılık farkına göre iki kolun ağırlığını belirler.
- **Eğitim:** SupCon kaybı; kılık eğitimde yalnızca yapay olarak benzetilir (eğim, ölçek, kalem, boşluk, elastik bükme). Kılıklı sayfa eğitimde hiç kullanılmaz.

**Final sistem** (doğrulama kümesinde seçildi): iki görsel model (`hib_cnn_s1` + `hib_cnn_el_s1`) +
stil başıyla adaydan bağımsız kılık geri alma. Hibrit model (kapı + GNN) ablasyon ve kılık ölçümü için korunmuştur.

## Sonuçlar (148 test yazarı, eğitimde hiç görülmedi)

| Yöntem | A: Top-1 | A: Top-10 | A: MRR | B: Top-1 |
|---|---|---|---|---|
| LPQ + SVM (ham yama) | 7,2 | 29,5 | 14,9 | 63,1 |
| ResNet50 (ince ayarsız) | 6,1 | 33,1 | 15,5 | 27,0 |
| Hibrit model, M5 (3 tohum) | 11,7 | 45,5 | 21,8 | 91,4 |
| Görsel kol, M1 (3 tohum) | 13,3 | 49,1 | 24,6 | 90,5 |
| **Final sistem** | **14,2** | 47,3 | 24,2 | 88,5 |

![Karşılaştırma](results/figures/final_karsilastirma.png)

Diğer bulgular:

- **Kapı:** eşit birleştirmeye göre Top-10 +5,4 puan (ablasyon: `results/tables/ablasyon_*.csv`).
- **Kılık ölçümü:** stil başının ölçtüğü eğim farkı insan etiketleriyle uyumlu (AUC 0,77; iki etiketleyicinin hemfikir olduğu yazarlarda 0,88) → `results/figures/kilik_dogrulama.png`.
- **Etiket güvenilirliği:** iki etiketleyici arasında kappa düşük (eğim 0,31; kılık derecesi −0,05) → `results/labels/`.
- **Adli kanıt değeri:** yalnızca doğal yazıyla kalibre edilen sistem, kılıklı belgede gerçek yazarların %74'ünde LR < 1 üretir (yanıltıcı, yazarın lehine) → `results/figures/tippett.png`.

## Depo yapısı

```
src/                     Python kaynak kodu
  download_data.py       Firemaker'ı Zenodo'dan indirir, MD5 ile doğrular
  preprocess.py          Başlık/alt bilgi kırpma, 224×224 yamalar
  make_split.py          Yazar-ayrık bölme (80 / 20 / 150, tohum 42)
  quality_check.py       Kopya sayfa denetimi (293 ve 295 testten çıkarılır → 148)
  build_graphs.py        Yazı iskeleti → graf
  evaluate.py            Senaryolar (A/B/C/D), sıralama, Top-k / MRR
  compare.py             Eşleştirilmiş bootstrap ile yöntem karşılaştırma
  lpq_baseline.py        Temel yöntem: LPQ + benzemezlik SVM
  cnn_baseline.py        Temel yöntem: ince ayarsız ResNet50
  hybrid_net.py          Önerilen model, kılık benzetimi, eğitim, ablasyon (--arch)
  improve.py             Final aşaması: kılık geri alma, çoklu deneme, model birleştirme, doğrulama ile seçim
  lr_analysis.py         Olabilirlik oranı, EER, Cllr, Tippett
  demo.py                İki sekmeli adli karar destek demosu (Gradio)
  train_model.py, kga_net.py   Rapor 2 başındaki ara sürümler (final sonuçlarda kullanılmadı)
notebooks/               Colab / Kaggle hücreleri ve hangi aşamanın nerede çalıştığı (notebooks/README.md)
results/tables/          Sonuç tabloları (temel yöntemler, ablasyon, iyileştirme, LR)
results/figures/         Şekiller
results/labels/          Kılık etiketleri (150 yazar) ve ikinci etiketleyici formu (30 yazar)
docs/                    Protokol ve final raporu
```

## Veri

Proje, açık erişimli **Firemaker** veri setini kullanır. Veri seti lisans gereği bu depoda **yer almaz**;
indirme talimatı için bkz. [`DATA.md`](DATA.md). Eğitilmiş model dosyaları da depoda bulunmaz.

## Çalıştırma

```bash
pip install -r requirements.txt
python src/download_data.py --out data
python src/preprocess.py --root data/firemaker/firemaker/300dpi --out data/patches_v1
python src/make_split.py --patches data/patches_v1
python src/quality_check.py --root data/firemaker/firemaker/300dpi --patches data/patches_v1
python src/build_graphs.py --patches data/patches_v1 --out data/graphs_v1
python src/hybrid_net.py --arch cnn,gnn,toplam,kapi_sabit,kapi_kilik --seeds 0,1,2
python src/improve.py --ckpt_dir <model klasörü>
python src/demo.py --ckpt_dir <model klasörü> --share
```

Deneyler Google Colab ve Kaggle (NVIDIA T4 GPU) üzerinde çalıştırılmıştır; hangi aşamanın nerede
çalıştırıldığı [`notebooks/README.md`](notebooks/README.md) dosyasındadır.

## Etik ve gizlilik

- Veri setindeki yazarlar anonim numaralarla temsil edilir.
- Sayfa başlıklarındaki elle yazılmış kişisel bilgiler (doğum tarihi vb.) modele girmeden kırpılır.
- Sistem kesin karar üretmez; sonuçlar yalnızca uzman incelemesine yardımcı olacak şekilde sunulur.

## Kaynak gösterme

Veri seti:

> L. Schomaker ve L. Vuurpijl, "Firemaker image collection for benchmarking forensic writer
> identification using image-based pattern recognition," Zenodo, 2000,
> doi: 10.5281/zenodo.1194612.
