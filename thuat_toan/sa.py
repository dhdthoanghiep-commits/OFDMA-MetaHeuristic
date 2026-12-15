"""Thuật toán luyện kim mô phỏng (SA-SPA, mục 3.6.2)."""
import numpy as np


class _MotThe:

    def __init__(self, bt):
        self.bt, self.R, self.K, self.N = bt, 1, bt.K, bt.N
        self.ngan_sach = bt.ngan_sach

    @property
    def nfe(self):
        return self.bt.nfe

    def con(self):
        return self.bt.con()

    def sua(self, A):
        return self.bt.sua(A)

    def danh_gia(self, A):
        return self.bt.danh_gia(A)


def _buoc_di(rng, cur, dem, K):
    R, N = cur.shape
    moi = cur.copy()
    hoan_doi = rng.random(R) < 0.5
    rows = np.arange(R)
    dem_chu = np.take_along_axis(dem, cur, axis=1)
    duoc = dem_chu >= 2
    w = rng.random((R, N)) * duoc
    n = np.argmax(w, axis=1)
    k_moi = (cur[rows, n] + rng.integers(1, K, size=R)) % K
    n1 = rng.integers(0, N, size=R)
    khac = cur != cur[rows, n1][:, None]
    n2 = np.argmax(rng.random((R, N)) * khac, axis=1)
    co_khac = khac.any(axis=1)
    chuyen = (~hoan_doi) & duoc.any(axis=1)
    hd = hoan_doi & co_khac
    moi[rows[chuyen], n[chuyen]] = k_moi[chuyen]
    a1 = cur[rows, n1]; a2 = cur[rows, n2]
    moi[rows[hd], n1[hd]] = a2[hd]
    moi[rows[hd], n2[hd]] = a1[hd]
    return moi


def sa(bt, rng, L=100, ty_le_cuoi=1e-3, p_nhan_dau=0.5, n_mau=None):
    lo = bt if hasattr(bt, 'R') else _MotThe(bt)
    R, K, N = lo.R, lo.K, lo.N
    cur = lo.sua(rng.integers(0, K, size=(R, N)))
    fcur = lo.danh_gia(cur)
    dem = np.zeros((R, K), dtype=np.int64)
    np.add.at(dem, (np.arange(R)[:, None].repeat(N, 1), cur), 1)
    # ước lượng T0 từ n_mau bước thử đầu
    n_mau = max(20, lo.ngan_sach // 100) if n_mau is None else n_mau
    xau = [[] for _ in range(R)]
    for _ in range(n_mau):
        if not lo.con():
            break
        cand = _buoc_di(rng, cur, dem, K)
        f = lo.danh_gia(cand)
        d = fcur - f
        for r in np.where(d > 0)[0]:
            xau[r].append(d[r])
    T0 = np.array([np.mean(x) / -np.log(p_nhan_dau) if len(x) else 1.0 for x in xau])
    so_muc = max(1, (lo.ngan_sach - lo.nfe) // L)
    alpha_T = ty_le_cuoi ** (1.0 / so_muc)
    T = T0.copy()
    buoc = 0
    while lo.con():
        cand = _buoc_di(rng, cur, dem, K)
        f = lo.danh_gia(cand)
        delta = f - fcur
        nhan = (delta >= 0) | (rng.random(R) < np.exp(np.minimum(delta, 0) / T))
        if nhan.any():
            cur[nhan] = cand[nhan]
            fcur[nhan] = f[nhan]
            dem[nhan] = 0
            np.add.at(dem, (np.where(nhan)[0][:, None].repeat(N, 1), cur[nhan]), 1)
        buoc += 1
        if buoc % L == 0:
            T = T * alpha_T
    return lo.bt.ket_qua() if isinstance(lo, _MotThe) else None
