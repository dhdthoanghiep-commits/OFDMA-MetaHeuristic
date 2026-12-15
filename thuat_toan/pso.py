"""Tối ưu bầy đàn trên biểu diễn khóa ngẫu nhiên (PSO-SPA, mục 3.6.3)."""
import numpy as np


def pso(bt, rng, so_hat=20, w_dau=0.9, w_cuoi=0.4, c1=2.0, c2=2.0, vmax=0.2):
    K, N = bt.K, bt.N
    D = K * N
    X = rng.random((so_hat, D))
    V = rng.uniform(-vmax, vmax, size=(so_hat, D))
    f = bt.danh_gia(bt.giai_ma(X))
    pbest, fp = X.copy(), f.copy()
    g = int(np.argmax(fp))
    while bt.con():
        w = w_dau - (w_dau - w_cuoi) * bt.nfe / bt.ngan_sach
        r1 = rng.random((so_hat, D)); r2 = rng.random((so_hat, D))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (pbest[g] - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, 0.0, 1.0)
        f = bt.danh_gia(bt.giai_ma(X))
        tot_hon = f > fp
        pbest[tot_hon] = X[tot_hon]
        fp[tot_hon] = f[tot_hon]
        g = int(np.argmax(fp))
    return bt.ket_qua()
