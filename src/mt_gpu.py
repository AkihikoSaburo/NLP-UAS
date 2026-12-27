# -*- coding: utf-8 -*-
"""
mt_gpu.py -- pelatihan EM penjajaran kata dengan larik; memakai GPU NVIDIA (CuPy) bila ada, CPU (NumPy) bila tidak.

  * perangkat()   : (modul larik, nama perangkat). Setel MT_PERANGKAT=cpu untuk memaksa CPU.
  * em_ibm1()     : IBM Model 1 (Brown dkk., 1993), dipakai IBMModel1.fit
  * jajarkan()    : EM + prior diagonal (Dyer dkk., 2013) dan penjajaran terbaik, dipakai PhraseTable.fit

Hanya pelatihan yang memakai GPU. Model tersimpan berisi dict biasa, jadi aplikasi tidak memerlukan CuPy.
"""
import os

import numpy as np

_PERANGKAT = None


def perangkat():
    global _PERANGKAT
    if os.environ.get("MT_PERANGKAT", "").lower() == "cpu":
        return np, "CPU (NumPy)"
    if _PERANGKAT is None:
        try:
            import cupy as cp
            nama = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
            float(cp.bincount(cp.arange(3), weights=cp.ones(3)).sum())      # pastikan benar-benar bisa menghitung
            _PERANGKAT = cp, "GPU (%s)" % nama
        except Exception:                                                   # tanpa CuPy, tanpa GPU, atau driver bermasalah
            _PERANGKAT = np, "CPU (NumPy)"
    return _PERANGKAT


def _jalankan(fungsi, *arg):
    """Jalankan di GPU; ulangi di CPU bila GPU gagal (misalnya memori habis)."""
    xp, nama = perangkat()
    if xp is np:
        return fungsi(np, *arg)
    try:
        return fungsi(xp, *arg)
    except Exception as e:
        print("GPU gagal (%s: %s); dilanjutkan di CPU" % (type(e).__name__, str(e)[:100]))
        return fungsi(np, *arg)
    finally:
        xp.get_default_memory_pool().free_all_blocks()


def _ke_cpu(x):
    return x if isinstance(x, np.ndarray) else x.get()


def _nomori(kalimat):
    """Token -> nomor. Mengembalikan (larik datar, panjang tiap kalimat, daftar kata)."""
    kamus = {}
    datar = np.fromiter((kamus.setdefault(w, len(kamus)) for k in kalimat for w in k), np.int64)
    return datar, np.fromiter(map(len, kalimat), np.int64, len(kalimat)), list(kamus)


class _Sel:
    """Semua sel (kata sumber i, kata sasaran j) dari semua pasangan kalimat, berurutan per kata sasaran.
    kelompok: nomor kata sasaran; pasang: nomor pasangan kata unik (f, e); posisi: letak kata sumber (0 = NULL)."""

    def __init__(self, xp, F, pf, E, pe, n_e):
        F, pf, E, pe = (xp.asarray(x) for x in (F, pf, E, pe))
        ulang = lambda n: self._ulang(xp, n)
        kal = ulang(pe)                                          # nomor kalimat tiap kata sasaran
        awal_f, awal_e = xp.cumsum(pf) - pf, xp.cumsum(pe) - pe
        lebar = pf[kal]
        self.awal = xp.cumsum(lebar) - lebar
        self.kelompok = ulang(lebar)
        self.n_kel, g = len(E), self.kelompok
        self.posisi = xp.arange(len(g)) - self.awal[g]
        self.lebar, self.m, self.n = lebar, pf[kal][g] - 1, pe[kal][g]
        self.j = (xp.arange(len(E)) - awal_e[kal])[g]
        kunci = F[awal_f[kal][g] + self.posisi] * n_e + E[g]
        unik, self.pasang = xp.unique(kunci, return_inverse=True)
        self.f, self.e = unik // n_e, unik % n_e

    @staticmethod
    def _ulang(xp, n):
        """[2, 0, 3] -> [0, 0, 2, 2, 2]"""
        batas = xp.zeros(int(n.sum()) + 1, dtype=np.int64)
        xp.add.at(batas, xp.cumsum(n), 1)
        return xp.cumsum(batas)[:-1]


def _ibm1(xp, F, pf, E, pe, n_f, n_e, iterasi):
    s = _Sel(xp, F, pf, E, pe, n_e)
    t, riwayat = xp.full(len(s.f), 1.0 / max(1, n_e)), []
    for _ in range(iterasi):
        v = t[s.pasang]
        z = xp.bincount(s.kelompok, weights=v, minlength=s.n_kel)
        riwayat.append(float(xp.log(z / s.lebar).sum()))
        c = xp.bincount(s.pasang, weights=v / z[s.kelompok], minlength=len(t))
        t = c / xp.bincount(s.f, weights=c, minlength=n_f)[s.f]
    pasang = _ke_cpu(s.pasang)
    pertama = np.empty(len(t), dtype=np.int64)
    pertama[pasang[::-1]] = np.arange(len(pasang) - 1, -1, -1)   # urutan kemunculan, supaya seri diputus sama seperti dict
    urut = np.argsort(pertama)
    return tuple(_ke_cpu(x)[urut].tolist() for x in (s.f, s.e, t)) + (riwayat,)


def em_ibm1(pairs, null, iterasi=10):
    """pairs: [(token f, token e)] -> ({f: {e: peluang}}, [log-likelihood tiap iterasi])."""
    F, pf, kata_f = _nomori([[null] + list(f) for f, _ in pairs])
    E, pe, kata_e = _nomori([e for _, e in pairs])
    if not len(E):
        return {}, [0.0] * iterasi
    f, e, p, riwayat = _jalankan(_ibm1, F, pf, E, pe, len(kata_f), len(kata_e), iterasi)
    t = {}
    for a, b, v in zip(f, e, p):
        t.setdefault(kata_f[a], {})[kata_e[b]] = v
    return t, riwayat


def _diagonal(xp, F, pf, E, pe, n_f, n_e, sama, iterasi, tension, p0):
    s = _Sel(xp, F, pf, E, pe, n_e)
    null = s.posisi == 0
    w = xp.exp(-tension * xp.abs((s.posisi - .5) / xp.maximum(s.m, 1) - (s.j + .5) / s.n))
    w[null] = 0.0
    z = xp.bincount(s.kelompok, weights=w, minlength=s.n_kel)
    prior = (1 - p0) * w / z[s.kelompok]
    prior[null] = p0
    del w, z
    banyak = xp.bincount(s.f, minlength=n_f)                     # jumlah padanan berbeda tiap kata sumber
    t = 1.0 / banyak[s.f]
    if sama is not None:
        t = xp.where(xp.asarray(sama)[s.f] == s.e, 50 * t, t)
    for _ in range(iterasi):
        v = t[s.pasang] * prior
        z = xp.bincount(s.kelompok, weights=v, minlength=s.n_kel)
        c = xp.bincount(s.pasang, weights=v / z[s.kelompok], minlength=len(t))
        t = (c + 0.01) / (xp.bincount(s.f, weights=c, minlength=n_f) + 0.01 * banyak)[s.f]
    # pencarian nilai terbesar di CPU: cupy.maximum.at membulatkan float64 lewat float32
    v, kelompok, posisi = (_ke_cpu(x) for x in (t[s.pasang] * prior, s.kelompok, s.posisi))
    puncak = np.maximum.reduceat(v, _ke_cpu(s.awal))
    calon = np.nonzero(v >= puncak[kelompok] * (1 - 1e-12))[0]   # toleransi: beda pembulatan GPU/CPU dianggap seri
    hasil = np.zeros(s.n_kel, dtype=np.int64)
    hasil[kelompok[calon][::-1]] = posisi[calon][::-1]           # bila seri, ambil kata sumber paling depan
    return hasil


def jajarkan(pairs, iterasi=5, same=False, tension=4.0, p0=0.08):
    """Latih penjajar pada pairs, lalu kembalikan [{(i sumber, j sasaran)}] untuk tiap pasangan."""
    F, pf, kata_f = _nomori([[None] + list(f) for f, _ in pairs])
    E, pe, kata_e = _nomori([e for _, e in pairs])
    if not len(E):
        return [set() for _ in pairs]
    sama = None
    if same:
        nomor = {w: i for i, w in enumerate(kata_e)}
        sama = np.array([nomor.get(w, -1) for w in kata_f])
    hasil = _jalankan(_diagonal, F, pf, E, pe, len(kata_f), len(kata_e), sama, iterasi, tension, p0).tolist()
    out, a = [], 0
    for n in pe.tolist():
        out.append({(i - 1, j) for j, i in enumerate(hasil[a:a + n]) if i})
        a += n
    return out
