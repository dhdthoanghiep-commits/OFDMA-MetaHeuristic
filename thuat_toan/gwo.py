"""Thuật toán tối ưu sói xám trên biểu diễn khóa ngẫu nhiên (GWO-SPA, mục 3.6.6)."""
import numpy as np


def _cap_nhat_dau_dan(Xd, fd, X, f):
    hop_X = np.vstack([Xd, X])
    hop_f = np.concatenate([fd, f])
    idx = np.argsort(-hop_f)[:3]
    return hop_X[idx].copy(), hop_f[idx].copy()


def gwo(bt, rng, so_soi=20):
    K, N = bt.K, bt.N
    D = K * N
    X = rng.random((so_soi, D))
    f = bt.danh_gia(bt.giai_ma(X))
    Xd, fd = _cap_nhat_dau_dan(np.empty((0, D)), np.empty(0), X, f)
    while bt.con():
        a = 2.0 * (1.0 - bt.nfe / bt.ngan_sach)
        Xmoi = np.zeros_like(X)
        for j in range(3):
            r1 = rng.random((so_soi, D)); r2 = rng.random((so_soi, D))
            Acoef = 2.0 * a * r1 - a
            Ccoef = 2.0 * r2
            Dist = np.abs(Ccoef * Xd[j] - X)
            Xmoi += Xd[j] - Acoef * Dist
        X = np.clip(Xmoi / 3.0, 0.0, 1.0)
        m = min(so_soi, bt.con_lai())
        f = bt.danh_gia(bt.giai_ma(X[:m]))
        Xd, fd = _cap_nhat_dau_dan(Xd, fd, X[:m], f[:m])
    return bt.ket_qua()
