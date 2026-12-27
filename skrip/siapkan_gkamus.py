"""Mengunduh kamus gkamus-id-en (proposal 3.3) dan membersihkannya menjadi data/asli/gkamus_bersih.tsv.

  python skrip/siapkan_gkamus.py

Halaman datasetnya tidak mencantumkan lisensi, jadi kedua berkas gkamus tidak dimasukkan ke git; jalankan skrip ini di
tiap komputer yang melatih model. Aplikasi tidak memerlukannya karena kamus sudah tersimpan di dalam model.
"""
import gzip
import io
import os
import re
import sys
import urllib.request
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mt_transfer import clean_gkamus_entry

URL = ("https://huggingface.co/datasets/yudhaht/gkamus-id-en/resolve/7c4c65ccd4c4bf74b700eef8318207a85a24fece/"
       "data/train-00000-of-00001.parquet")
MAKS_ARTI, MAKS_KATA, MIN_FREK = 4, 3, 3
MAKS_LATIH = 10          # muncul >= 10 kali di data latih Tatoeba: tidak diambil dari gkamus


def unduh(tujuan):
    import pandas as pd
    with urllib.request.urlopen(URL, timeout=60) as r:
        d = pd.read_parquet(io.BytesIO(r.read())).dropna()
    with open(tujuan, "w", encoding="utf-8") as f:
        for w, arti in zip(d["id"], d["en"]):
            f.write("%s\t%s\n" % (" ".join(w.split()), " ".join(arti.split())))


def kelas_dari_imbuhan(w):
    if re.match(r"(me|di)[a-z]{4,}", w) and re.search(r"(kan|i)$", w) or re.match(r"(meng|mem|men|meny)[a-z]{3,}", w):
        return "V"
    if re.match(r"(pe|ke|per)[a-z]{3,}an$", w) or re.match(r"(peng|pem|pen)[a-z]{3,}", w):
        return "N"
    return "?"


def bersihkan(data):
    frek = Counter()                                        # arti harus berupa kata Inggris yang memang dipakai
    for n in ("tatoeba_en_lm.txt.gz", "formal_en_lm.txt.gz"):
        with gzip.open(os.path.join(data, "asli", n), "rt", encoding="utf-8") as f:
            for l in f:
                frek.update(l.lower().split())
    kelas, wordnet = defaultdict(set), defaultdict(set)     # kelas kata dari WordNet Bahasa
    with open(os.path.join(data, "kamus_besar.tsv"), encoding="utf-8") as f:
        for l in f:
            k = l.rstrip("\n").split("\t")
            if len(k) >= 3 and not l.startswith("#"):
                kelas[k[0]].add(k[2])
                wordnet[(k[0], k[1])].add(k[2])
    mentah = defaultdict(list)
    with open(os.path.join(data, "asli", "gkamus_id_en.tsv"), encoding="utf-8") as f:
        for l in f:
            w, arti = l.rstrip("\n").split("\t", 1)
            mentah[w.lower().strip()].append(arti)

    def arti_kata(w, dalam=0):
        hasil = []
        for t in mentah.get(w, ()):
            r = re.match(r"^\s*(?:\([^)]*\)\s*)*see\s+([A-Z-]{2,})", t)
            if r and dalam < 2:                             # rujukan silang: ambil arti kata yang dirujuk
                hasil += arti_kata(r.group(1).lower(), dalam + 1)
            else:
                hasil += clean_gkamus_entry(t, w)
        return list(dict.fromkeys(hasil))

    latih = Counter()                                       # kata yang sering di data latih lebih baik dipelajari dari data
    with open(os.path.join(data, "asli", "tatoeba_latih.tsv"), encoding="utf-8") as f:
        for l in f:
            latih.update(re.findall(r"[a-z]+(?:-[a-z]+)*", l.split("\t")[0].lower()))

    keluar = {}
    for w in mentah:
        if latih[w] >= MAKS_LATIH:
            continue
        if not re.fullmatch(r"[a-z]{3,}(?:-[a-z]+)?", w):
            continue
        baik = [(c, p) for c, p in arti_kata(w)
                if len(c.split()) <= MAKS_KATA and all(frek[x] >= MIN_FREK for x in c.split()) and re.fullmatch(r"[a-z' -]+", c)]
        if frek[w] >= MIN_FREK and w not in {c for c, _ in baik}:       # nama atau kata Inggris (Bilal, Karam): jangan diterjemahkan
            continue
        baik.sort(key=lambda x: (w, x[0]) not in wordnet)   # arti yang juga ada di WordNet didahulukan
        per_kelas = defaultdict(list)
        for c, p in baik[:MAKS_ARTI]:
            k = wordnet.get((w, c)) or kelas.get(w) or set()
            if p == "?":
                p = next(iter(k)) if len(k) == 1 else kelas_dari_imbuhan(w)
            per_kelas[p].append(c)
        if per_kelas:
            keluar[w] = per_kelas
    return keluar, len(mentah)


def siapkan(data):
    mentah = os.path.join(data, "asli", "gkamus_id_en.tsv")
    if not os.path.exists(mentah):
        unduh(mentah)
    kamus, n = bersihkan(data)
    with open(os.path.join(data, "asli", "gkamus_bersih.tsv"), "w", encoding="utf-8") as f:
        for w in sorted(kamus):
            for p, arti in kamus[w].items():
                f.write("%s\t%s\t%s\n" % (w, "|".join(arti), p))
    print("gkamus: %d kata, %d dipakai setelah dibersihkan" % (n, len(kamus)))


if __name__ == "__main__":
    siapkan(os.path.join(ROOT, "data"))
