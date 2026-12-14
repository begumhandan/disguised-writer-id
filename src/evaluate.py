"""Ortak değerlendirme modülü: senaryolar, sıralama ve ölçütler.

Senaryolar (docs/protokol.md):
  A  referans p1+p4  -> sorgu p3            (gerçek adli durum)
  B  referans p1     -> sorgu p4            (kılıksız kontrol)
  C  referans p3 üst -> sorgu p3 alt        (literatür protokolü, kılık -> kılık)
  D  referans p1+p4  -> sorgu p2            (büyük harf)

Her test yazarının sorgusu tüm test yazarlarının referansıyla karşılaştırılır; doğru yazarın
sırası (1 = en iyi) üzerinden Top-k ve MRR hesaplanır.
"""
import json
import os

import numpy as np

P = 224
SCENARIOS = ["A_dogal->kilik", "B_p1->p4", "C_kilik->kilik", "D_dogal->buyukharf"]


def load_split(patches):
    return json.load(open(os.path.join(patches, "split.json")))


def load_pages(patches, writers, pages):
    """(yazar, sayfa) -> (yamalar uint8 [n,224,224], konumlar int [n,2])"""
    out = {}
    for w in writers:
        for p in pages:
            z = np.load(os.path.join(patches, f"{w}_{p}.npz"))
            out[(w, p)] = (z["x"], z["pos"])
    return out


def p3_halves(pos):
    """C senaryosu için p3'ü üst/alt yarıya böler; iki yarı tek piksel bile paylaşmaz.
    Döner: (üst indeksleri, alt indeksleri)."""
    ymid = np.median(pos[:, 0])
    top = np.where(pos[:, 0] + P <= ymid + P // 2)[0]
    bot = np.where(pos[:, 0] >= ymid + P // 2)[0]
    if len(top) == 0 or len(bot) == 0:          # çok kısa sayfa: sırayla ikiye böl
        n = len(pos) // 2
        return np.arange(n), np.arange(n, len(pos))
    return top, bot


def ranks_from_scores(S):
    """S[i, j]: i. yazarın sorgusu ile j. yazarın referansı arasındaki benzerlik.
    Doğru eşleşme köşegendedir. Döner: her sorgu için doğru yazarın sırası.
    Eşitlikler kötümser çözülür (doğru yazarla aynı skoru alan her aday onun önünde sayılır);
    böylece çökmüş, sabit çıktılı bir model yapay olarak %100 alamaz."""
    S = np.asarray(S, dtype=np.float64)
    return (S >= np.diag(S)[:, None]).sum(1)


def metrics(ranks):
    r = np.asarray(ranks, dtype=np.float64)
    return {"top1": (r <= 1).mean() * 100, "top5": (r <= 5).mean() * 100,
            "top10": (r <= 10).mean() * 100, "mrr": (1.0 / r).mean() * 100}


def scenario_sets(pages, writers):
    """Her senaryo için (referans, sorgu) yama indeks kümeleri.
    Döner: {senaryo: {yazar: ((sayfa, indeksler) listesi referans, (sayfa, indeksler) listesi sorgu)}}"""
    out = {s: {} for s in SCENARIOS}
    for w in writers:
        n = {p: len(pages[(w, p)][0]) for p in ["p1", "p2", "p3", "p4"]}
        allp = lambda p: [(p, np.arange(n[p]))]
        top, bot = p3_halves(pages[(w, "p3")][1])
        out["A_dogal->kilik"][w] = (allp("p1") + allp("p4"), allp("p3"))
        out["B_p1->p4"][w] = (allp("p1"), allp("p4"))
        out["C_kilik->kilik"][w] = ([("p3", top)], [("p3", bot)])
        out["D_dogal->buyukharf"][w] = (allp("p1") + allp("p4"), allp("p2"))
    return out


def embedding_ranks(emb, pages, writers):
    """Gömme (embedding) tabanlı yöntemler için her senaryoda yazar başına doğru sıra.
    Her sayfa kümesi, yama gömmelerinin L2-normalize ortalamasıyla temsil edilir; benzerlik = kosinüs.
    emb: (yazar, sayfa) -> L2-normalize gömmeler [n, d] (numpy).
    Döner: {senaryo: sıralar [len(writers)]} (eşleştirilmiş istatistik testleri için)."""
    def vec(parts, w):
        e = np.concatenate([emb[(w, p)][idx] for p, idx in parts])
        v = e.mean(0)
        return v / (np.linalg.norm(v) + 1e-12)

    out = {}
    for s, d in scenario_sets(pages, writers).items():
        G = np.stack([vec(d[w][0], w) for w in writers])
        Q = np.stack([vec(d[w][1], w) for w in writers])
        out[s] = ranks_from_scores(Q @ G.T)
    return out


def evaluate_embeddings(emb, pages, writers):
    """embedding_ranks sonuçlarından Top-k ve MRR."""
    return {s: metrics(r) for s, r in embedding_ranks(emb, pages, writers).items()}
