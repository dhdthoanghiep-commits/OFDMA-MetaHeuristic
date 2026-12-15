"""Tìm kiếm vét cạn nghiệm tối ưu cho hệ thống nhỏ (mục 3.7.2)."""
import numpy as np
from spa import spa_lo


def vet_can(th, lo=50000):
    H, phi, P, B = th.H, th.phi, th.P, th.B
    K, N = H.shape
    tong = K ** N
    mu = K ** np.arange(N - 1, -1, -1)
    tot = -np.inf
    A_tot = None
    so_hop_le = 0
    s = float(np.sum(phi))
    for bat_dau in range(0, tong, lo):
        idx = np.arange(bat_dau, min(tong, bat_dau + lo))
        A = (idx[:, None] // mu[None, :]) % K
        dem = np.zeros((A.shape[0], K), dtype=np.int64)
        np.add.at(dem, (np.arange(A.shape[0])[:, None].repeat(N, 1), A), 1)
        hop_le = (dem > 0).all(axis=1)
        A = A[hop_le]
        if A.shape[0] == 0:
            continue
        so_hop_le += A.shape[0]
        G = H[A, np.arange(N)[None, :]]
        f = spa_lo(G, A, phi, P, B, K=K) * s
        i = int(np.argmax(f))
        if f[i] > tot:
            tot, A_tot = float(f[i]), A[i].copy()
    return dict(tong_toc_do=tot, A=A_tot, so_phep_gan=so_hop_le)
