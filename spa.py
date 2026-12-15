"""Thuật toán phân bổ công suất SPA có ngưỡng không âm (mục 3.3)."""
import numpy as np

SO_VONG_CHIA_DOI = 45
_OFF = 65536.0  # độ lệch khóa để tìm nhị phân theo lô


class ChuanBiSPA:
    """Tiền xử lý sắp xếp độ lợi và ngưỡng kích hoạt T_{k,m} theo lô."""

    def __init__(self, G, A, K):
        M, N = A.shape
        self.M, self.N, self.K = M, N, K
        L = np.log2(G)
        order = np.argsort(A * 4096.0 - L, axis=1, kind='stable')  # sắp tăng theo người dùng, giảm theo độ lợi
        rows = np.arange(M)[:, None]
        U = A[rows, order]
        Ls = L[rows, order]
        invG = 1.0 / G[rows, order]
        gid = rows * K + U
        Nk = np.bincount(gid.ravel(), minlength=M * K).reshape(M, K)
        start = np.cumsum(Nk, axis=1) - Nk
        st_e = np.take_along_axis(start, U, axis=1)
        pos = np.arange(N)[None, :] - st_e + 1
        cs = np.cumsum(Ls, axis=1)
        ci = np.cumsum(invG, axis=1)
        prev = np.maximum(st_e - 1, 0)
        S = cs - np.where(st_e > 0, np.take_along_axis(cs, prev, axis=1), 0.0)
        C = ci - np.where(st_e > 0, np.take_along_axis(ci, prev, axis=1), 0.0)
        T = S - pos * Ls  # ngưỡng kích hoạt (3.11)
        self.order, self.U, self.invG, self.Nk = order, U, invG, Nk
        self.rong = (Nk == 0).any(axis=1)
        self.Tkey = (gid * _OFF + np.minimum(T, _OFF / 4)).ravel()
        self.Sflat = S.ravel()
        self.Cflat = C.ravel()
        self.gstart = (rows * N + start).astype(np.int64)
        self.gidK = (rows * K + np.arange(K)[None, :]) * _OFF
        self._Ls = Ls

    def cong_suat(self, r):
        """Tính P_k(x) và mức nước mu_k từ tốc độ chuẩn hóa r = R_k / (B/N)."""
        q = self.gidK + np.clip(r, 0.0, _OFF / 2)
        m = np.searchsorted(self.Tkey, q.ravel(), side='left').reshape(self.M, self.K) - self.gstart
        m = np.maximum(m, 1)
        idx = self.gstart + m - 1
        idx = np.minimum(idx, self.M * self.N - 1)
        S_m = self.Sflat[idx]
        C_m = self.Cflat[idx]
        with np.errstate(over='ignore', invalid='ignore'):
            w = np.exp2((r - S_m) / m)
            Pk = m * w - C_m
        return Pk, w


def spa_lo(G, A, phi, P, B, K=None, tra_ve_cong_suat=False, so_vong_chia_doi=8, chi_chia_doi=False,
           so_vong=SO_VONG_CHIA_DOI):
    """Giải F(x) = 0 bằng chia đôi kết hợp lặp Newton từ cận phải cho lô M phép gán."""
    A = np.asarray(A)
    G = np.asarray(G, dtype=float)
    if A.ndim == 1:
        A = A[None, :]
        G = G[None, :]
    M, N = A.shape
    phi = np.asarray(phi, dtype=float)
    K = phi.shape[-1] if K is None else K
    phi2 = np.broadcast_to(phi, (M, K))
    P = np.broadcast_to(np.asarray(P, dtype=float), (M,))
    pr = ChuanBiSPA(G, A, K)
    c = N / B
    gidf = (np.arange(M)[:, None] * K + pr.U).ravel()
    mk = np.maximum(pr.Nk, 1)
    # cận dưới x_Left (3.17) và cận trên x_Right (3.18)
    r_epa = np.bincount(gidf, weights=np.log2(1.0 + (P[:, None] / N) / pr.invG).ravel(),
                        minlength=M * K).reshape(M, K)
    gmax = np.zeros(M * K)
    np.maximum.at(gmax, gidf, (1.0 / pr.invG).ravel())
    gmax = gmax.reshape(M, K)
    r_max = mk * np.log2(1.0 + P[:, None] * gmax / mk)
    with np.errstate(divide='ignore', invalid='ignore'):
        lo = np.min(r_epa / (c * phi2), axis=1)
        hi = np.min(r_max / (c * phi2), axis=1) * (1 + 1e-12)
    lo = np.where(pr.rong, 0.0, lo)
    hi = np.where(pr.rong, 0.0, hi)
    n_cd = so_vong if chi_chia_doi else so_vong_chia_doi
    for _ in range(n_cd):
        mid = 0.5 * (lo + hi)
        Pk, _ = pr.cong_suat(c * phi2 * mid[:, None])
        du = np.sum(Pk, axis=1) > P
        hi = np.where(du, mid, hi)
        lo = np.where(du, lo, mid)
    if chi_chia_doi:
        x = lo
    else:
        x = hi.copy()
        for _ in range(60):
            Pk, w = pr.cong_suat(c * phi2 * x[:, None])
            F = np.sum(Pk, axis=1) - P
            dF = np.log(2.0) * c * np.sum(phi2 * w, axis=1)  # F'(x) theo (3.16)
            with np.errstate(divide='ignore', invalid='ignore'):
                dx = np.where(dF > 0, F / dF, 0.0)
            dx = np.clip(dx, 0.0, None)
            x_moi = np.maximum(x - dx, lo)
            xong = np.all(dx <= 1e-13 * np.maximum(x, 1e-300))
            x = x_moi
            if xong:
                break
        x = np.where(pr.rong, 0.0, x)
    if not tra_ve_cong_suat:
        return x
    _, w = pr.cong_suat(c * phi2 * x[:, None])
    wj = np.take_along_axis(w, pr.U, axis=1)
    ps = np.maximum(wj - pr.invG, 0.0)
    ps = np.where(pr.rong[:, None], 0.0, ps)
    p = np.empty_like(ps)
    np.put_along_axis(p, pr.order, ps, axis=1)
    return x, p


def danh_gia(H, phi, P, B, A, tra_ve_cong_suat=False):
    """Tính tổng tốc độ [bit/s] bằng SPA cho lô phép gán A trên bộ kênh H."""
    A = np.atleast_2d(A)
    K, N = H.shape
    G = H[A, np.arange(N)[None, :]]
    out = spa_lo(G, A, phi, P, B, K=K, tra_ve_cong_suat=tra_ve_cong_suat)
    s = float(np.sum(phi))
    if tra_ve_cong_suat:
        x, p = out
        return x * s, p
    return out * s


def toc_do_nguoi_dung(H, A, p, B):
    """Tốc độ từng người dùng R_k [bit/s] theo (2.12)."""
    K, N = H.shape
    r = (B / N) * np.log2(1.0 + p * H[A, np.arange(N)])
    return np.bincount(A, weights=r, minlength=K)


def spa_loai_dan(H, A, phi, P, B, tol=1e-13):
    """SPA đối chứng theo thủ tục loại dần sóng mang có công suất âm [32, 43]."""
    from scipy.optimize import brentq
    K, N = H.shape
    A = np.asarray(A)
    tich_cuc = np.ones(N, dtype=bool)
    so_lan = 0
    for _ in range(N + 1):
        so_lan += 1
        a = np.zeros(K); b = np.zeros(K); tong_nghich = 0.0
        for k in range(K):
            idx = np.where((A == k) & tich_cuc)[0]
            Nk = idx.size
            if Nk == 0:
                raise ValueError('người dùng không có sóng mang con')
            h = H[k, idx]
            a[k] = Nk * np.exp2(-np.mean(np.log2(h)))
            b[k] = N * phi[k] / (B * Nk)
            tong_nghich += np.sum(1.0 / h)
        f = lambda x: np.sum(a * np.exp2(b * x)) - tong_nghich - P
        hi = 1.0
        while f(hi) < 0:
            hi *= 2
        x = brentq(f, 0.0, hi, xtol=tol * hi, rtol=1e-15, maxiter=1000)
        p = np.zeros(N)
        am = False
        for k in range(K):
            idx = np.where((A == k) & tich_cuc)[0]
            h = H[k, idx]
            w = a[k] / idx.size * np.exp2(b[k] * x)
            pk = w - 1.0 / h
            p[idx] = pk
            xau = pk < -1e-12 * w
            if np.any(xau):
                am = True
                tich_cuc[idx[xau]] = False
        if not am:
            return x, np.maximum(p, 0.0), so_lan
    raise RuntimeError('không hội tụ')
