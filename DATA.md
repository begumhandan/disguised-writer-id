# Veri Seti: Firemaker

Bu proje **Firemaker** el yazısı veri setini kullanır. Veri seti bu depoya **eklenmemiştir**.
Lütfen veri setini aşağıdaki resmi kaynaktan kendiniz indirin.

## Kaynak

- Zenodo kaydı: https://zenodo.org/records/1194612
- DOI: 10.5281/zenodo.1194612
- Dosya: `firemaker.tgz` (362.485.462 bayt)
- MD5: `c87527c74e3c5cf75961abedeca4c499`

## İçerik

250 yazar × 4 sayfa = 1000 gri tonlu tarama (300 dpi, 2480 × 3507 piksel):

| Klasör | Sayfa | İçerik |
|---|---|---|
| `p1-copy-normal` | p1 | Verilen metnin normal yazıyla kopyası |
| `p2-copy-upper` | p2 | Aynı metnin büyük harfle kopyası |
| `p3-copy-forged` | p3 | Kılık değiştirilmiş yazı (yazar kendi stilini gizlemiştir) |
| `p4-self-natural` | p4 | Serbest, doğal metin |

Dosya adı biçimi: `WWW0P.tif` → `WWW` yazar numarası, `P` sayfa numarası (örn. `40802.tif`).

## Kullanım koşulları

Veri setinin README dosyasına göre veri **araştırma amaçlı** kullanıma açıktır; **ticari
kullanım yasaktır**. Bu nedenle ham görüntüler ve onlardan türetilen yama dosyaları bu depoda
paylaşılmaz. Yayınlarda yukarıdaki DOI ile kaynak gösterilmelidir.

## İndirme

```bash
wget -c "https://zenodo.org/records/1194612/files/firemaker.tgz?download=1" -O firemaker.tgz
md5sum firemaker.tgz   # c87527c74e3c5cf75961abedeca4c499 olmalı
mkdir -p data/firemaker && tar -xzf firemaker.tgz -C data/firemaker
```

`data/` klasörü `.gitignore` ile depodan hariç tutulmuştur.
