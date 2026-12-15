"""Hệ đàn kiến MAX-MIN (MMAS-SPA, mục 3.6.4)."""
import numpy as np


def mmas(bt, rng, so_kien=20, alpha=1.0, beta=1.0, rho=0.02, p_best=0.05, chu_ky_gb=5):
    K, N = bt.K, bt.N
    eta = bt.H / bt.H.max(axis=1, keepdims=True)
    tau_max = 1.0 / rho
    pd = p_best ** (1.0 / N)
    tau_min = tau_max * (1 - pd) / ((K - 1) * pd)
    tau = np.full((K, N), tau_max)
    eb = eta ** beta
    vong = 0
    while bt.con():
        m = min(so_kien, bt.con_lai())
        w = (tau ** alpha) * eb
        cdf = np.cumsum(w / w.sum(axis=0, keepdims=True), axis=0)
        u = rng.random((m, 1, N))
        A = (cdf[None, :, :] < u).sum(axis=1)
        A = np.minimum(A, K - 1)
        A = bt.sua(A)
        f = bt.danh_gia(A)
        vong += 1
        i = int(np.argmax(f))
        if vong % chu_ky_gb == 0 and bt.A_tot_nhat is not None:
            s, fs = bt.A_tot_nhat, bt.tot_nhat
        else:
            s, fs = A[i], f[i]
        tau *= (1.0 - rho)
        tau[s, np.arange(N)] += fs / bt.tot_nhat
        np.clip(tau, tau_min, tau_max, out=tau)
    return bt.ket_qua()
