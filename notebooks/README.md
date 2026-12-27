# Not defterleri: hangi aşama nerede çalıştırıldı?

Kod tek yerde: `src/`. Bu klasördeki hücreler kodu **Google Colab** veya **Kaggle** üzerinde (NVIDIA T4 GPU)
çalıştırmak için kullanıldı. Colab GPU kotası dolduğunda aynı iş Kaggle'da yapıldı; kod her seferinde
GitHub'dan çekilir, Firemaker resmi kaynaktan (Zenodo) yeniden indirilir.

| Sıra | Aşama | Ortam | Dosya / defter | Çıktı |
|---|---|---|---|---|
| 01 | Rapor 1 – hazır yöntemler (ResNet50, LPQ+SVM) | Kaggle | Kaggle defteri (`cnn_baseline.py`, `lpq_baseline.py`) | `results/tables/baseline_*.csv` |
| 02 | Rapor 2 – iskelet grafı kontrolü | Kaggle | Kaggle defteri (`build_graphs.py`) | graf kontrol görseli |
| 02b | Rapor 2 – ablasyon (5 model, tohum 0) + tohum 1, 2 | Kaggle | Kaggle defteri (`hybrid_net.py --arch kapi_kilik,cnn,gnn,toplam,kapi_sabit --seeds 0`) | `results/tables/ablasyon_*.csv` |
| 03 | Rapor 2 – hibrit + görsel kol, tohum 1, 2 | Colab | `03_colab_rapor2_hibrit_egitim.py` | Drive `rapor2_hibrit/ckpt/*.pt` |
| 04 | Kappa için etiketleme sayfaları (30 yazar) | Colab (GPU gerekmez) | `04_colab_kappa_sayfalari.py` | `results/labels/` |
| 05 | LR analizi (EER, Cllr, Tippett) | Colab (GPU gerekmez) | `05_colab_lr_analizi.py` | `results/tables/lr_*.csv`, `results/figures/tippett.png` |
| 06 | Final – test zamanı iyileştirmeleri | Colab | `06_colab_iyilestirme_hucre1.py` | Drive `rapor4_iyilestirme/` |
| 07 | Final – elastik eğitim + doğrulama ile final sistem seçimi | Colab | `07_colab_elastik_egitim_hucre2.py` | `results/tables/iyilestirme_tum.csv`, Drive `rapor4_elastik/` |
| 08 | Final demo (Gradio) | Kaggle | `08_kaggle_final_demo.py` | `gradio.live` bağlantısı |
| 08b | Final demo, Colab sürümü | Colab | `08b_colab_final_demo.py` | `gradio.live` bağlantısı |

Eğitilmiş model dosyaları (`.pt`) ve Firemaker verisi lisans ve boyut nedeniyle depoda yoktur.
Final sistem: `hib_cnn_s1.pt` + `hib_cnn_el_s1.pt` (iki görsel model) + stil başıyla kılık geri alma.
