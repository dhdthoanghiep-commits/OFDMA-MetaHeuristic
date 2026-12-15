"""Thuật toán L-SHADE trên biểu diễn khóa ngẫu nhiên (L-SHADE-SPA, mục 3.6.5)."""
import numpy as np


def lshade(bt, rng, N_init=100, N_min=4, H=6, p=0.11, ty_le_kho=2.6):
    K, Nsc = bt.K, bt.N
    D = K * Nsc
    NG = N_init
    X = rng.random((NG, D))
    f = bt.danh_gia(bt.giai_ma(X))
    M_CR = np.full(H, 0.5)
    M_F = np.full(H, 0.5)
    ket_thuc = np.zeros(H, dtype=bool)
    kho = np.empty((0, D))
    k_mem = 0
    max_nfe = bt.ngan_sach
    while bt.con():
        NG = X.shape[0]
        ri = rng.integers(0, H, size=NG)
        CR = np.where(ket_thuc[ri], 0.0, np.clip(rng.normal(M_CR[ri], 0.1), 0.0, 1.0))
        F = M_F[ri] + 0.1 * np.tan(np.pi * (rng.random(NG) - 0.5))
        while np.any(F <= 0):
            bad = F <= 0
            F[bad] = M_F[ri[bad]] + 0.1 * np.tan(np.pi * (rng.random(bad.sum()) - 0.5))
        F = np.minimum(F, 1.0)
        # current-to-pbest/1
        so_top = max(2, int(round(p * NG)))
        thu_tu = np.argsort(-f)
        pb = thu_tu[rng.integers(0, so_top, size=NG)]
        r1 = np.array([rng.choice(np.delete(np.arange(NG), i)) for i in range(NG)])
        hop = np.vstack([X, kho]) if kho.size else X
        tong = hop.shape[0]
        r2 = rng.integers(0, tong, size=NG)
        trung = (r2 == np.arange(NG)) | (r2 == r1)
        while trung.any():
            r2[trung] = rng.integers(0, tong, size=trung.sum())
            trung = (r2 == np.arange(NG)) | (r2 == r1)
        V = X + F[:, None] * (X[pb] - X) + F[:, None] * (X[r1] - hop[r2])
        V = np.where(V < 0, X / 2.0, V)
        V = np.where(V > 1, (1.0 + X) / 2.0, V)
        # lai ghép nhị thức
        j_rand = rng.integers(0, D, size=NG)
        mask = rng.random((NG, D)) <= CR[:, None]
        mask[np.arange(NG), j_rand] = True
        U = np.where(mask, V, X)
        m = min(NG, bt.con_lai())
        fu = bt.danh_gia(bt.giai_ma(U[:m]))
        fu = np.concatenate([fu, np.full(NG - m, -np.inf)])
        tot_hon = fu > f
        thay = fu >= f
        if tot_hon.any():
            kho = np.vstack([kho, X[tot_hon]]) if kho.size else X[tot_hon].copy()
            S_CR = CR[tot_hon]; S_F = F[tot_hon]
            dfit = fu[tot_hon] - f[tot_hon]
            wgt = dfit / dfit.sum()
            if ket_thuc[k_mem] or S_CR.max() == 0:
                ket_thuc[k_mem] = True
            else:
                M_CR[k_mem] = np.sum(wgt * S_CR ** 2) / np.sum(wgt * S_CR)
            M_F[k_mem] = np.sum(wgt * S_F ** 2) / np.sum(wgt * S_F)
            k_mem = (k_mem + 1) % H
        X = np.where(thay[:, None], U, X)
        f = np.where(thay, fu, f)
        # LPSR
        N_moi = int(round((N_min - N_init) / max_nfe * bt.nfe + N_init))
        N_moi = max(N_min, N_moi)
        if N_moi < X.shape[0]:
            giu = np.argsort(-f)[:N_moi]
            X, f = X[giu], f[giu]
        kich_kho = int(round(ty_le_kho * X.shape[0]))
        if kho.shape[0] > kich_kho:
            kho = kho[rng.choice(kho.shape[0], size=kich_kho, replace=False)]
    return bt.ket_qua()
