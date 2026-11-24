# Kılık Değiştirilmiş El Yazısında Gerçekçi Adli Senaryo

**Doğal Yazı Örneklerinden Stile Dayanıklı Yazar Tanıma**

*A Realistic Forensic Scenario for Disguised Handwriting: Style-Robust Writer Identification from Natural Handwriting Samples*

YZM365 Adli Bilişim dersi dönem projesi — Samsun Üniversitesi, 2026-2027 Güz
Öğrenci: Begüm Handan Demir · Danışman: Doç. Dr. Muammer Türkoğlu

---

## Problem

Adli el yazısı incelemesinde en zor vakalar, yazarın kimliğini gizlemek için yazısını kasıtlı
olarak değiştirdiği (kılık değiştirdiği) belgelerdir. Gerçek bir vakada uzmanın elinde
şüphelinin yalnızca **doğal** yazı örnekleri bulunur. Literatürde kılık değiştirilmiş yazı için
bildirilen yüksek doğruluklar ise referans ve sorgunun **aynı kılıklı sayfadan** alındığı bir
protokole dayanır.

Bu proje:

1. Gerçek adli senaryoyu (**doğal referans → kılıklı sorgu**) yazar-ayrık ve sızıntısız bir
   değerlendirme protokolü olarak tanımlar,
2. Yayımlanmış yöntemleri bu senaryoda sınar,
3. Kılıklı yazı görmeden stil değişimine dayanıklı temsil öğrenen bir model önerir,
4. Hangi kılık stratejilerinin otomatik sistemleri yanılttığını analiz eder.

Sistem karar vermez; adli belge uzmanına **sıralı aday listesi** sunan bir karar destek aracıdır.

## Değerlendirme senaryoları

| Senaryo | Referans | Sorgu | Anlamı |
|---|---|---|---|
| **A** (ana) | p1 + p4 (doğal) | p3 (kılıklı) | Gerçek adli durum |
| B | p1 | p4 | Kılıksız kontrol |
| C | p3 üst yarı | p3 alt yarı | Literatürdeki protokol (kılık → kılık) |
| D | p1 + p4 | p2 (büyük harf) | Başka bir stil değişimi |

Ayrıntılar: [`docs/protokol.md`](docs/protokol.md)

## Depo yapısı

```
src/          Python kaynak kodu (indirme, ön işleme, bölme, kalite kontrol, modeller)
notebooks/    Colab / Kaggle not defterleri
results/      Tablolar (tables/) ve figürler (figures/)
docs/         Protokol, haftalık raporlar
```

## Veri

Proje, açık erişimli **Firemaker** veri setini kullanır. Veri seti lisans gereği bu depoda
**yer almaz**; indirme talimatı için bkz. [`DATA.md`](DATA.md).

## Kurulum

```bash
pip install -r requirements.txt
```

Deneyler Google Colab ve Kaggle (NVIDIA T4 GPU) üzerinde çalıştırılmıştır.

## Etik ve gizlilik

- Veri setindeki yazarlar anonim numaralarla temsil edilir.
- Sayfa başlıklarındaki elle yazılmış kişisel bilgiler (doğum tarihi vb.) modele girmeden kırpılır.
- Sistem kesin karar üretmez; sonuçlar yalnızca uzman incelemesine yardımcı olacak şekilde sunulur.

## Kaynak gösterme

Veri seti:

> L. Schomaker ve L. Vuurpijl, "Firemaker image collection for benchmarking forensic writer
> identification using image-based pattern recognition," Zenodo, 2000,
> doi: 10.5281/zenodo.1194612.
