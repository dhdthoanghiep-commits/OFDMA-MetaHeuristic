"""Tính cận trên tổng tốc độ qua bài toán đối ngẫu Lagrange (mục 3.7.3, Phụ lục C)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _v(w, H):
    """Hàm thành phần chi_{k,n}(mu_k) và đạo hàm theo (3.27)."""
    z = w[:, None] * H
    ln = np.log(np.maximum(z, 1e-300))
    act = z > 1.0
    v = np.where(act, w[:, None] * ln - w[:, None] + 1.0 / H, 0.0)
    dv = np.where(act, ln, 0.0)
    return v, dv


def g_chinh_xac(w, H, phi, P, B):
    K, N = H.shape
    v, _ = _v(w, H)
    so_tu = P + np.sum(np.maximum(0.0, v.max(axis=0)))
    return (B / N) * so_tu / (np.log(2.0) * np.dot(phi, w))


def _g_tron(u, H, phi, P, B, tau):
    """Hàm đối ngẫu làm trơn bằng log-sum-exp với nhiệt độ tau để giải L-BFGS-B."""
    K, N = H.shape
    w = np.exp(u)
    v, dv = _v(w, H)
    vv = np.vstack([np.zeros((1, N)), v]) / tau
    lse = logsumexp(vv, axis=0)
    SM = tau * lse
    pi = np.exp(vv[1:] - lse[None, :])
    so_tu = P + SM.sum()
    mau = np.dot(phi, w)
    c = (B / N) / np.log(2.0)
    g = c * so_tu / mau
    dnum = np.sum(pi * dv, axis=1)
    dg_dw = c * (dnum * mau - so_tu * phi) / mau ** 2
    return g, dg_dw * w


def can_tren(th, tau_dau=None, so_giai_doan=9, he_so=0.1):
    H, phi, P, B = th.H, th.phi, th.P, th.B
    K, N = H.shape
    w0 = P / N + 1.0 / H.max(axis=1)
    u = np.log(w0)
    tau = (P / N) if tau_dau is None else tau_dau
    g_tot = g_chinh_xac(np.exp(u), H, phi, P, B)
    w_tot = np.exp(u)
    for _ in range(so_giai_doan):
        res = minimize(_g_tron, u, args=(H, phi, P, B, tau), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=2000, ftol=1e-15, gtol=1e-12))
        u = res.x
        g = g_chinh_xac(np.exp(u), H, phi, P, B)
        if g < g_tot:
            g_tot, w_tot = g, np.exp(u)
        tau *= he_so
    tong_phi = float(np.sum(phi))
    v, _ = _v(w_tot, H)
    A_doi_ngau = np.argmax(v, axis=0)  # phép gán cho LD-SPA
    return dict(can_tren=g_tot * tong_phi, w=w_tot, A_doi_ngau=A_doi_ngau)


def nghiem_noi_long_slsqp(th, w_goi_y=None):
    """Giải trực tiếp bài toán nới lỏng bằng SLSQP để kiểm chứng ở hệ nhỏ."""
    H, phi, P, B = th.H, th.phi, th.P, th.B
    K, N = H.shape
    cB = (B / N) / 1e6
    eps = 1e-10
    HP = H * P

    def rates(z):
        c = np.maximum(z[:K * N].reshape(K, N), eps); s = np.maximum(z[K * N:2 * K * N].reshape(K, N), 0)
        return cB * np.sum(c * np.log2(1 + s * HP / c), axis=1)

    cons = [
        {'type': 'ineq', 'fun': lambda z: rates(z) - phi * z[-1]},
        {'type': 'ineq', 'fun': lambda z: 1.0 - np.sum(z[K * N:2 * K * N])},
        {'type': 'ineq', 'fun': lambda z: 1.0 - z[:K * N].reshape(K, N).sum(axis=0)},
    ]
    if w_goi_y is not None:
        v, _ = _v(w_goi_y, H)
        A = np.argmax(v, axis=0)
        c0 = np.full((K, N), 0.02 / K); c0[A, np.arange(N)] = 0.98
        s0 = np.maximum(w_goi_y[A] - 1.0 / H[A, np.arange(N)], 1e-6)
        S0 = np.zeros((K, N)); S0[A, np.arange(N)] = s0 / s0.sum()
        S0 = 0.98 * S0 + 0.02 / (K * N)
    else:
        c0 = np.full((K, N), 1.0 / K); S0 = np.full((K, N), 1.0 / (K * N))
    z0 = np.concatenate([c0.ravel(), S0.ravel(), [0.0]])
    z0[-1] = 0.95 * np.min(rates(z0) / phi)
    bounds = [(0, 1)] * (2 * K * N) + [(0, None)]
    res = minimize(lambda z: -z[-1], z0, jac=lambda z: np.concatenate([np.zeros(2 * K * N), [-1.0]]),
                   method='SLSQP', bounds=bounds, constraints=cons, options=dict(maxiter=5000, ftol=1e-13))
    return dict(t=res.x[-1] * 1e6, tong=res.x[-1] * 1e6 * float(np.sum(phi)), ok=res.success, msg=res.message)
