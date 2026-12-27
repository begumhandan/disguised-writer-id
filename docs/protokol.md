# Değerlendirme Protokolü

Bu belge, projede kullanılan veri hazırlama adımlarını, yazar bölmesini, değerlendirme
senaryolarını, başarı ölçütlerini ve veri sızıntısına karşı alınan önlemleri tanımlar.
Tüm adımlar `src/` altındaki scriptlerle sabit parametre ve sabit tohumla uygulanır;
böylece bağımsız bir çalıştırmada aynı çıktılar elde edilir.

## 1. Veri

**Firemaker** veri seti [1]: 250 yazar × 4 sayfa, 300 dpi gri tonlu tarama (ayrıntılar: [`DATA.md`](../DATA.md)).

| Sayfa | İçerik | Projedeki rolü |
|---|---|---|
| p1 | Verilen metnin normal yazıyla kopyası | Doğal yazı (referans, eğitim) |
| p2 | Aynı metnin büyük harfle kopyası | Farklı stil (eğitim, D senaryosu sorgusu) |
| p3 | **Kılık değiştirilmiş yazı** | **Yalnızca test sorgusu** |
| p4 | Serbest, doğal metin | Doğal yazı (referans, eğitim) |

Terim notu: Veri setinde p3 klasörü "forged" olarak adlandırılmıştır. Ancak yazarlar
başkasını taklit etmemiş, kendi yazılarını gizlemiştir. Adli bilimdeki doğru terim
**kılık değiştirilmiş yazı** (disguised handwriting) olduğundan bu belgede bu terim kullanılır.

## 2. Ön işleme (`src/preprocess.py`)

1. **Başlık kırpma (sayfanın üst %21'i):** Başlıkta yazarın elle yazdığı doğum tarihi,
   cinsiyet ve el tercihi kutuları bulunur. Bu bilgiler yazarın dört sayfasında da aynı
   olduğundan, kırpılmazsa model yazarı el yazısından değil bu bilgilerden tanıyabilir
   (veri sızıntısı). Ayrıca kişisel veridir (KVKK). Bu bölge modele hiç girmez.
2. **Alt bilgi kırpma (alt %10):** Matbu form numarası ve sayfa kutucukları atılır.
3. **Kenar kırpma (sol/sağ %3):** Tarama kenarındaki koyu çizgiler atılır.
4. **Ölçekleme:** 300 dpi → 150 dpi (Lanczos).
5. **Yama çıkarma:** 224 × 224 piksel, 112 piksel adımla (%50 örtüşme). Mürekkep oranı
   %2'nin altındaki (boş) yamalar atılır.

Kırpma sınırı, kırpma çizgisine en yakın yerde en çok mürekkep bulunan 20 sayfa üzerinde
görsel olarak doğrulanmıştır (`results/figures/kirpma_riskli20.png`).

## 3. Yazar bölmesi (`src/make_split.py`)

Bölme **yazar-ayrıktır**: bir yazarın hiçbir sayfası birden fazla kümede yer almaz.

| Küme | Yazar sayısı | Kullanım |
|---|---|---|
| Eğitim | 80 | Model eğitimi (yalnızca p1, p2, p4) |
| Doğrulama | 20 | Hiperparametre / model seçimi (p1, p2, p4). Final aşamasında ayrıca test zamanı yönteminin seçimi ve kılıklı veriyle LR kalibrasyonu için bu 20 yazarın p3 sayfası |
| Test | 150 → 148 | Yalnızca nihai değerlendirme |

Oran, karşılaştırılan çalışmalarla [2], [3] aynıdır (100 eğitim / 150 test yazarı).
Bölme sabit tohumla (42) yapılır ve `results/split.json` dosyasına kaydedilir.

## 4. Veri kalitesi denetimi (`src/quality_check.py`)

Her yazarın dört sayfası ikişer ikişer karşılaştırılır (MD5 ve normalize görüntü
korelasyonu). Korelasyonu 0,8'i aşan çiftler kopya sayfa kabul edilir.

**Bulgu:** 293 ve 295 numaralı yazarların kılıklı sayfa dosyası (p3), serbest metin
sayfasının (p4) kopyasıdır (r = 0,97 ve 1,00; diğer tüm çiftlerde r ≤ 0,45). Bu yazarlarda
A senaryosunun sorgusu referansta da bulunacağından, ikisi gerekçesiyle test kümesinden
çıkarılmıştır (`split.json` → `excluded`). Test kümesi 148 yazardır.

## 5. Değerlendirme senaryoları

| Senaryo | Referans (galeri) | Sorgu | Anlamı |
|---|---|---|---|
| **A (ana)** | p1 + p4 | p3 | **Gerçek adli durum:** elde doğal yazı var, belge kılıklı |
| B | p1 | p4 | Kılıksız kontrol: yöntemin genel yazar tanıma gücü |
| C | p3 üst yarı | p3 alt yarı | Kılık içi kontrol (kılık → kılık) |
| D | p1 + p4 | p2 | Kılıktan farklı bir stil değişimi (büyük harf) |

**C senaryosu:** kılıklı yazının kendi içinde ne kadar tutarlı olduğunu gösteren kolay bir
kontrol senaryosudur. Firemaker'ın kılıklı metni için literatürde bildirilen sonuçlar [2], [3]
kılıklı metin üzerinden elde edilmiştir; doğal referanstan kılıklı sorguya eşleştirmenin
(A senaryosu) bu veri setinde ayrı bir senaryo olarak raporlandığı bir çalışmaya
rastlanmamıştır.

C senaryosunda iki yarı **tek bir piksel bile paylaşmaz:** üst yarıya yalnızca tamamen
ortanın üstünde kalan, alt yarıya yalnızca tamamen ortanın altında kalan yamalar alınır.

## 6. Tanıma ve ölçütler

Her test yazarının sorgusu, 148 yazarın tamamının referansıyla karşılaştırılır ve
yazarlar benzerliğe göre sıralanır. Sistem karar vermez; **sıralı aday listesi** üretir.

| Ölçüt | Tanım | Adli anlamı |
|---|---|---|
| Top-1 | Doğru yazarın 1. sırada olma oranı | Kesin tanıma |
| Top-5, Top-10 | Doğru yazarın ilk 5 / 10 aday içinde olma oranı | Uzmana verilen kısa listenin işe yararlığı |
| MRR | Doğru yazarın sırasının tersinin ortalaması | Sıralamanın genel kalitesi |

Rastgele tahminde Top-1 ≈ %0,7, Top-10 ≈ %6,8'dir (148 aday).

Ek ölçüt: **Kılıkta korunan başarı oranı (A/C).** Kılık yokken (C) elde edilen başarının
gerçek senaryoda (A) ne kadarının korunduğunu gösterir. Payda küçük olduğunda yanıltıcı
olabileceğinden yalnızca C başarısı benzer yöntemler arasında karşılaştırılır.

## 7. Sızıntı önlemleri (özet)

1. Kılıklı sayfa (p3) **model eğitiminde hiç kullanılmaz**. Test yazarlarının p3 sayfası yalnızca test sorgusudur.
2. Bölme yazar-ayrıktır; test yazarları eğitimde hiç görülmez.
3. Kişisel bilgi içeren başlık bölgesi kırpılır.
4. A, B, D senaryolarında referans ve sorgu farklı sayfalardan gelir; C'de iki yarı örtüşmez.
5. Model ve yöntem seçimi yalnızca doğrulama yazarlarında yapılır. Rapor 2'de seçim kılık
   içermeyen senaryolarla yapılmıştır; final aşamasında test zamanı yönteminin seçimi ve kılıklı
   veriyle LR kalibrasyonu 20 doğrulama yazarının p3 sayfasıyla yapılmıştır. Test sonuçları hiçbir
   ayar veya seçim kararında kullanılmaz; seçilen sistem testte bir kez değerlendirilir.
6. Normalizasyon istatistikleri test verisinden hesaplanmaz.
7. Kopya sayfa içeren yazarlar gerekçesiyle dışlanır.

## 8. Tekrarlanabilirlik ve istatistik

- Öğrenme tabanlı yöntemler **3 farklı tohumla** eğitilir; sonuçlar ortalama ± standart sapma olarak verilir.
- Rastgele örnekleme içeren yöntemler (ör. yazar başına 9 blok seçen LPQ) çok sayıda tekrarla raporlanır.
- Yöntemler arası farklar, aynı yazarlar üzerinde **eşleştirilmiş bootstrap** ile sınanır;
  çoklu karşılaştırma için düzeltme uygulanır.

## Kaynaklar

[1] L. Schomaker ve L. Vuurpijl, "Firemaker image collection for benchmarking forensic writer identification using image-based pattern recognition," Zenodo, 2000, doi: 10.5281/zenodo.1194612.
[2] L. Schomaker, K. Franke ve M. Bulacu, "Using codebooks of fragmented connected-component contours in forensic and historic writer identification," Pattern Recognition Letters, cilt. 28, no. 6, ss. 719–727, 2007, doi: 10.1016/j.patrec.2006.08.005.
[3] D. Bertolini, L. S. Oliveira, E. J. R. Justino ve R. Sabourin, "Assessing textural features for writer identification on different writing styles and forgeries," 22nd Int. Conf. on Pattern Recognition (ICPR), Stockholm, 2014, ss. 268–272, doi: 10.1109/ICPR.2014.55.
[4] D. Bertolini Gonçalves, "Identificação e verificação de escritores usando características texturais e dissimilaridade," Doktora tezi, Universidade Federal do Paraná, Curitiba, 2014.
