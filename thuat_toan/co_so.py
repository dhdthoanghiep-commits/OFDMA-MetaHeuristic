"""Các phương pháp đối chứng và chỉ số đánh giá công bằng (mục 2.4.4, 3.7.1)."""
import numpy as np
from spa import danh_gia as spa_danh_gia, toc_do_nguoi_dung
from bai_toan import sua_phep_gan


def chi_so_jain(R, phi):
    """Chỉ số công bằng Jain theo (2.15)."""
    x = np.asarray(R, float) / phi
    s2 = np.sum(x ** 2)
    return float(np.sum(x) ** 2 / (len(x) * s2)) if s2 > 0 else 0.0


def do_lech_ty_le(R, phi):
    """Độ lệch tỷ lệ tốc độ D theo (2.16a)."""
    R = np.asarray(R, float)
    if R.sum() <= 0:
        return 1.0
    Rh = R / R.sum()
    ph = phi / phi.sum()
    return float(np.sum(np.abs(Rh - ph)) / (2 - 2 * ph.min()))


def ngau_nhien_spa(bt, rng):
    A = bt.sua(rng.integers(0, bt.K, size=(1, bt.N)))
    bt.danh_gia(A)
    return bt.ket_qua()


def tim_ngau_nhien(bt, rng, lo=100):
    while bt.con():
        A = bt.sua(rng.integers(0, bt.K, size=(min(lo, bt.con_lai()), bt.N)))
        bt.danh_gia(A)
    return bt.ket_qua()


def kenh_tot_nhat_epa(th):
    """Gán kênh tốt nhất kết hợp chia đều công suất (BC-EPA) [15]."""
    K, N = th.H.shape
    A = np.argmax(th.H, axis=0)
    p = np.full(N, th.P / N)
    R = toc_do_nguoi_dung(th.H, A, p, th.B)
    return dict(tong_toc_do=float(R.sum()), R=R, A=A, jain=chi_so_jain(R, th.phi),
                D=do_lech_ty_le(R, th.phi), so_nguoi_khong_co=int(np.sum(np.bincount(A, minlength=K) == 0)))


def gan_shen(H, phi, P, B):
    """Gán sóng mang con tham lam theo Shen [32]."""
    K, N = H.shape
    con = np.ones(N, dtype=bool)
    A = np.full(N, -1)
    R = np.zeros(K)
    r = (B / N) * np.log2(1.0 + (P / N) * H)
    for k in range(K):
        n = int(np.argmax(np.where(con, H[k], -np.inf)))
        A[n] = k; con[n] = False; R[k] += r[k, n]
    while con.any():
        k = int(np.argmin(R / phi))
        n = int(np.argmax(np.where(con, H[k], -np.inf)))
        A[n] = k; con[n] = False; R[k] += r[k, n]
    return A


def shen_spa(th):
    A = gan_shen(th.H, th.phi, th.P, th.B)
    f, p = spa_danh_gia(th.H, th.phi, th.P, th.B, A[None, :], tra_ve_cong_suat=True)
    return dict(tong_toc_do=float(f[0]), A=A, p=p[0])


def aco_spa(th, rng, so_kien=10, so_vong=100, q0=0.9, alpha=1.0, beta=2.0, rho=0.1, tau0=1.0,
            tau_min=0.01, tau_max=10.0, ngan_sach=None, ghi_lich_su=False):
    """Thuật toán ACO-SPA cài đặt theo mô tả của Yin [43]."""
    H, phi, P, B = th.H, th.phi, th.P, th.B
    K, N = H.shape
    if ngan_sach is not None:
        so_vong = max(1, ngan_sach // so_kien)
    rbit = np.log2(1.0 + (P / N) * H)
    tau = np.full((K, N), tau0)
    R_best = -np.inf
    A_best = None
    lich_su = []
    ar = np.arange(so_kien)
    for it in range(so_vong):
        A = np.zeros((so_kien, N), dtype=np.int64)
        Rk = np.zeros((so_kien, K))
        for n in range(N):
            Xc = (Rk[:, None, :] + np.eye(K)[None, :, :] * rbit[:, n][None, :, None]) / phi
            s1 = Xc.sum(axis=2); s2 = (Xc ** 2).sum(axis=2)
            J = np.where(s2 > 0, s1 ** 2 / (K * np.maximum(s2, 1e-300)), 0.0)
            eta = np.log2(1.0 + rbit[:, n][None, :] / np.maximum(1.0 - J, 1e-12))
            eta = eta / eta.sum(axis=1, keepdims=True)
            w = (tau[:, n][None, :] ** alpha) * (eta ** beta)
            khai_thac = rng.random(so_kien) <= q0
            k_max = np.argmax(w, axis=1)
            pr = w / w.sum(axis=1, keepdims=True)
            k_ng = (pr.cumsum(axis=1) > rng.random(so_kien)[:, None]).argmax(axis=1)
            k = np.where(khai_thac, k_max, k_ng)
            A[:, n] = k
            Rk[ar, k] += rbit[k, n]
        R_epa = (B / N) * Rk.sum(axis=1)
        i = int(np.argmax(R_epa))
        if R_epa[i] > R_best:
            R_best = float(R_epa[i]); A_best = A[i].copy()
        lich_su.append(R_best)
        tau = (1 - rho) * tau
        tau[A_best, np.arange(N)] += 1.0 / (R_best / B)
        tau = np.clip(tau, tau_min, tau_max)
    A_sua = sua_phep_gan(A_best, H)
    f, p = spa_danh_gia(H, phi, P, B, A_sua[None, :], tra_ve_cong_suat=True)
    return dict(tong_toc_do=float(f[0]), A=A_sua, p=p[0], R_epa_tot_nhat=R_best,
                so_nguoi_duoc_sua=int(np.sum(np.bincount(A_best, minlength=K) == 0)),
                nfe=so_vong * so_kien, lich_su_epa=np.array(lich_su))


def _cong_suat_trong_nguoi_dung(Hk, Pk):
    """Đổ nước trong phạm vi một người dùng với công suất Pk cho trước."""
    h = np.sort(Hk)[::-1]
    inv = 1.0 / h
    for m in range(len(h), 0, -1):
        w = (Pk + inv[:m].sum()) / m
        if w > inv[m - 1]:
            break
    p_sorted = np.maximum(w - inv, 0.0)
    p_sorted[m:] = 0.0
    order = np.argsort(-Hk, kind='stable')
    p = np.empty_like(p_sorted)
    p[order] = p_sorted
    return p


def _toc_do_tu_Pk(H, A, Pk_vec, B):
    K, N = H.shape
    p = np.zeros(N)
    for k in range(K):
        idx = np.where(A == k)[0]
        if idx.size:
            p[idx] = _cong_suat_trong_nguoi_dung(H[k, idx], max(Pk_vec[k], 0.0))
    return toc_do_nguoi_dung(H, A, p, B), p


def _VW(H, A, K):
    Nk = np.zeros(K); V = np.zeros(K); W = np.zeros(K); H1 = np.zeros(K)
    for k in range(K):
        h = np.sort(H[k, A == k])
        Nk[k] = h.size
        H1[k] = h[0]
        V[k] = np.sum((h[1:] - h[0]) / (h[1:] * h[0]))
        W[k] = np.prod(h[1:] / h[0]) ** (1.0 / h.size)
    return Nk, V, W, H1


def shen_tim_nghiem(th):
    """Phương pháp tìm nghiệm của Shen [32] dùng để đối chiếu ở TN1."""
    from scipy.optimize import brentq
    H, phi, P, B = th.H, th.phi, th.P, th.B
    K, N = H.shape
    A = gan_shen(H, phi, P, B)
    Nk, V, W, H1 = _VW(H, A, K)
    g = phi
    c = np.ones(K); dd = np.ones(K)
    for k in range(1, K):
        c[k] = (Nk[k] / H1[k] / W[k]) * (H1[0] * W[0] / Nk[0]) ** (Nk[0] * g[k] / (Nk[k] * g[0]))
        dd[k] = Nk[0] * g[k] / (Nk[k] * g[0])
    f = lambda P1: np.sum(c * P1 ** dd) - P
    P1 = brentq(f, 0.0, P)
    Pk = c * P1 ** dd
    R, p = _toc_do_tu_Pk(H, A, Pk, B)
    return dict(tong_toc_do=float(R.sum()), R=R, A=A, jain=chi_so_jain(R, phi), D=do_lech_ty_le(R, phi))


def wong_tuyen_tinh(th):
    """Phương pháp tuyến tính của Wong [41] dùng để đối chiếu ở TN1."""
    H, phi, P, B = th.H, th.phi, th.P, th.B
    K, N = H.shape
    ph = phi / phi.sum()
    Nk0 = np.floor(ph * N).astype(int)
    Nk0 = np.maximum(Nk0, 1)
    while Nk0.sum() > N:
        Nk0[np.argmax(Nk0)] -= 1
    Nstar = N - Nk0.sum()
    con = np.ones(N, dtype=bool); A = np.full(N, -1); R = np.zeros(K)
    han = Nk0.copy()
    r = (B / N) * np.log2(1.0 + (P / N) * H)
    for k in range(K):
        n = int(np.argmax(np.where(con, H[k], -np.inf)))
        A[n] = k; con[n] = False; R[k] += r[k, n]; han[k] -= 1
    tap = np.ones(K, dtype=bool)
    while con.sum() > Nstar and tap.any():
        k = int(np.argmin(np.where(tap, R / ph, np.inf)))
        if han[k] > 0:
            n = int(np.argmax(np.where(con, H[k], -np.inf)))
            A[n] = k; con[n] = False; R[k] += r[k, n]; han[k] -= 1
        else:
            tap[k] = False
    tap = np.ones(K, dtype=bool)
    for n in np.where(con)[0]:
        k = int(np.argmax(np.where(tap, H[:, n], -np.inf)))
        A[n] = k; con[n] = False; tap[k] = False
        if not tap.any():
            tap[:] = True
    Nk, V, W, H1 = _VW(H, A, K)
    akk = np.zeros(K); bk = np.zeros(K)
    for k in range(1, K):
        akk[k] = -(Nk[0] * H1[k] * W[k]) / (Nk[k] * H1[0] * W[0])
        bk[k] = (Nk[0] / H1[0]) * (W[k] - W[0] + (H1[0] * V[0] * W[0]) / Nk[0] - (H1[k] * V[k] * W[k]) / Nk[k]) / W[0]
    s1 = np.sum(bk[1:] / akk[1:]); s2 = np.sum(1.0 / akk[1:])
    P1 = (P - s1) / (1 - s2)
    Pk = np.zeros(K); Pk[0] = P1
    Pk[1:] = (bk[1:] - P1) / akk[1:]
    Pk = np.maximum(Pk, 0.0)
    Pk = Pk * P / Pk.sum()
    R, p = _toc_do_tu_Pk(H, A, Pk, B)
    return dict(tong_toc_do=float(R.sum()), R=R, A=A, jain=chi_so_jain(R, phi), D=do_lech_ty_le(R, phi))
