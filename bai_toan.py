"""Khung tối ưu hai tầng: hàm đánh giá SPA, bộ đếm NFE, giải mã khóa và sửa phép gán."""
import time
import numpy as np
from spa import spa_lo, danh_gia as spa_danh_gia


def sua_phep_gan(A, H, Hmax=None):
    """Sửa tham lam để mọi người dùng có ít nhất một sóng mang con (mục 3.5.3)."""
    A = np.array(A, copy=True)
    mot = A.ndim == 1
    if mot:
        A = A[None, :]
    M, N = A.shape
    nhieu_bo = H.ndim == 3
    K = H.shape[-2]
    if Hmax is None:
        Hmax = H.max(axis=-1)
    rows_all = np.arange(M)
    dem = np.zeros((M, K), dtype=np.int64)
    np.add.at(dem, (rows_all[:, None].repeat(N, 1), A), 1)
    for _ in range(K):
        rong = dem == 0
        co = rong.any(axis=1)
        if not co.any():
            break
        r = np.where(co)[0]
        hm = Hmax[r] if nhieu_bo else np.broadcast_to(Hmax, (r.size, K))
        k = np.argmin(np.where(rong[r], hm, np.inf), axis=1)  # xét người dùng rỗng có kênh cực đại yếu nhất trước
        dem_chu = np.take_along_axis(dem[r], A[r], axis=1)
        hk = H[r, k, :] if nhieu_bo else H[k, :]
        val = np.where(dem_chu >= 2, hk, -np.inf)
        n = np.argmax(val, axis=1)
        cu = A[r, n]
        A[r, n] = k
        dem[r, cu] -= 1
        dem[r, k] += 1
    return A[0] if mot else A


def giai_ma_khoa(X, H, Hn=None):
    """Giải mã ma trận khóa K x N sang phép gán (3.21), phá hòa theo độ lợi kênh."""
    K, N = H.shape
    if Hn is None:
        Hn = H / H.max(axis=0, keepdims=True)
    X = X.reshape(-1, K, N)
    return np.argmax(X + 1e-9 * Hn[None, :, :], axis=1)


class BaiToan:

    def __init__(self, th, ngan_sach, ghi_lich_su=True):
        self.th = th
        self.H = th.H
        self.phi = th.phi
        self.K, self.N = th.H.shape
        self.P = th.P
        self.B = th.B
        self.tong_phi = float(np.sum(th.phi))
        self.Hmax = th.H.max(axis=1)
        self.Hn = th.H / th.H.max(axis=0, keepdims=True)
        self.ngan_sach = int(ngan_sach)
        self.nfe = 0
        self.tot_nhat = -np.inf
        self.A_tot_nhat = None
        self.lich_su = np.full(self.ngan_sach, np.nan) if ghi_lich_su else None
        self.t0 = time.perf_counter()

    def con(self):
        return self.nfe < self.ngan_sach

    def con_lai(self):
        return self.ngan_sach - self.nfe

    def sua(self, A):
        return sua_phep_gan(A, self.H, self.Hmax)

    def giai_ma(self, X):
        return self.sua(giai_ma_khoa(X, self.H, self.Hn))

    def danh_gia(self, A):
        """Đánh giá lô phép gán A trong giới hạn ngân sách NFE."""
        A = np.atleast_2d(A)
        M = A.shape[0]
        m = min(M, self.ngan_sach - self.nfe)
        f = np.full(M, -np.inf)
        if m <= 0:
            return f
        G = self.H[A[:m], np.arange(self.N)[None, :]]
        f[:m] = spa_lo(G, A[:m], self.phi, self.P, self.B, K=self.K) * self.tong_phi
        tot = np.maximum.accumulate(np.concatenate([[self.tot_nhat], f[:m]]))[1:]
        if self.lich_su is not None:
            self.lich_su[self.nfe:self.nfe + m] = tot
        i = int(np.argmax(f[:m]))
        if f[i] > self.tot_nhat:
            self.tot_nhat = float(f[i])
            self.A_tot_nhat = A[i].copy()
        self.nfe += m
        return f

    def ket_qua(self):
        return dict(tong_toc_do=self.tot_nhat, A=self.A_tot_nhat, nfe=self.nfe,
                    thoi_gian=time.perf_counter() - self.t0, lich_su=self.lich_su)


class BaiToanLo:
    """Đánh giá đồng thời R bộ kênh độc lập theo từng bước NFE (dùng cho SA)."""

    def __init__(self, ds_the_hien, ngan_sach, ghi_lich_su=True):
        self.ds = ds_the_hien
        self.R = len(ds_the_hien)
        self.H = np.stack([t.H for t in ds_the_hien])
        self.phi = np.stack([t.phi for t in ds_the_hien])
        self.P = np.array([t.P for t in ds_the_hien])
        self.B = ds_the_hien[0].B
        self.R_, self.K, self.N = self.H.shape
        self.tong_phi = self.phi.sum(axis=1)
        self.Hmax = self.H.max(axis=2)
        self.ngan_sach = int(ngan_sach)
        self.nfe = 0
        self.tot_nhat = np.full(self.R, -np.inf)
        self.A_tot_nhat = np.zeros((self.R, self.N), dtype=np.int64)
        self.lich_su = np.full((self.R, self.ngan_sach), np.nan) if ghi_lich_su else None
        self.t0 = time.perf_counter()

    def con(self):
        return self.nfe < self.ngan_sach

    def sua(self, A):
        return sua_phep_gan(A, self.H, self.Hmax)

    def danh_gia(self, A):
        if self.nfe >= self.ngan_sach:
            return np.full(self.R, -np.inf)
        r = np.arange(self.R)[:, None]
        G = self.H[r, A, np.arange(self.N)[None, :]]
        f = spa_lo(G, A, self.phi, self.P, self.B, K=self.K) * self.tong_phi
        tot = np.maximum(self.tot_nhat, f)
        cai_thien = f > self.tot_nhat
        self.A_tot_nhat[cai_thien] = A[cai_thien]
        self.tot_nhat = tot
        if self.lich_su is not None:
            self.lich_su[:, self.nfe] = tot
        self.nfe += 1
        return f
