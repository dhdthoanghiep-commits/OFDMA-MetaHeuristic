"""Kiểm chứng thuật toán SPA với ví dụ Goldsmith [12], thủ tục loại dần và SLSQP (mục 4.2.1)."""
import os, sys, json
import numpy as np
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GOC)
from kenh import kich_ban_lte, sinh_the_hien
from spa import spa_lo, danh_gia, toc_do_nguoi_dung, spa_loai_dan
from bai_toan import sua_phep_gan

ket_qua = {}

# 1. Ví dụ 4.7 Goldsmith
H = np.array([[1000.0, 4000.0, 9000.0]])
x, p = spa_lo(H, np.zeros((1, 3), int), np.array([1.0]), 0.01, 3e6, K=1, tra_ve_cong_suat=True)
C = x[0]
gamma0 = 1.0 / (p[0][0] / 0.01 + 1.0 / 10.0)
C_epa = 1e6 * np.sum(np.log2(1 + np.array([10, 40, 90]) / 3.0))
ket_qua['goldsmith_4_7'] = dict(C_Mbps=C / 1e6, gamma0=gamma0, C_chia_deu_Mbps=C_epa / 1e6,
                                p_mW=(p[0] * 1e3).tolist())
assert abs(C / 1e6 - 10.933) < 1e-3 and abs(gamma0 - 2.6406) < 1e-3

# 2. Ví dụ 4.4 Goldsmith
g = np.array([0.8333] + [83.33] * 5 + [333.33] * 4)
H = (10 * g)[None, :]
x, p = spa_lo(H, np.zeros((1, 10), int), np.array([1.0]), 1.0, 30e3, K=1, tra_ve_cong_suat=True)
act = p[0] > 0
gamma0 = 1.0 / (p[0][act][0] / 0.1 + 1.0 / g[act][0])
C_kytu = 30e3 * (0.5 * np.log2(83.33 / gamma0) + 0.4 * np.log2(333.33 / gamma0))
ket_qua['goldsmith_4_4'] = dict(C_kbps=x[0] / 1e3, gamma0=gamma0, C_cong_thuc_kbps=C_kytu / 1e3,
                                cong_suat_kenh_xau=float(p[0][0]))
assert p[0][0] == 0.0 and abs(gamma0 - 0.8936) < 2e-4 and abs(x[0] / 1e3 - 200.66) < 0.05

# 3. Kiểm tra trên 6000 phép gán ngẫu nhiên
loi = dict(sum_p=0.0, p_am=0.0, ty_le=0.0, so_doi_chung=0.0, chia_doi=0.0)
so_ca = 0
so_lap_shen = []
so_kenh_tat = 0
for K in (10, 20, 30):
    for i in range(100):
        th = sinh_the_hien(kich_ban_lte(K=K), i)
        rng = np.random.default_rng(i)
        A = sua_phep_gan(rng.integers(0, K, size=(20, th.N)), th.H)
        G = th.H[A, np.arange(th.N)]
        x, p = spa_lo(G, A, th.phi, th.P, th.B, K=K, tra_ve_cong_suat=True)
        x_cd = spa_lo(G, A, th.phi, th.P, th.B, K=K, chi_chia_doi=True, so_vong=80)
        loi['chia_doi'] = max(loi['chia_doi'], np.max(np.abs(x - x_cd) / x))
        loi['sum_p'] = max(loi['sum_p'], np.max(np.abs(p.sum(1) - th.P) / th.P))
        loi['p_am'] = min(loi['p_am'], p.min())
        so_kenh_tat += int(np.sum(p == 0))
        for m in range(A.shape[0]):
            R = toc_do_nguoi_dung(th.H, A[m], p[m], th.B) / th.phi
            loi['ty_le'] = max(loi['ty_le'], R.max() / R.min() - 1)
            so_ca += 1
        for m in range(2):
            xr, pr_, nl = spa_loai_dan(th.H, A[m], th.phi, th.P, th.B)
            so_lap_shen.append(nl)
            loi['so_doi_chung'] = max(loi['so_doi_chung'], abs(xr - x[m]) / xr)
ket_qua['ngau_nhien'] = dict(so_phep_gan=so_ca, sai_so_tong_cong_suat=loi['sum_p'], p_nho_nhat=loi['p_am'],
                            sai_lech_ty_le_lon_nhat=loi['ty_le'], sai_lech_so_voi_doi_chung=loi['so_doi_chung'],
                            sai_lech_chia_doi_thuan=loi['chia_doi'],
                            so_lan_giai_lai_shen_tb=float(np.mean(so_lap_shen)),
                            so_lan_giai_lai_shen_max=int(np.max(so_lap_shen)),
                            ty_le_ca_can_giai_lai=float(np.mean(np.array(so_lap_shen) > 1)),
                            so_kenh_bi_tat_tb_moi_phep_gan=so_kenh_tat / so_ca)
assert loi['sum_p'] < 1e-9 and loi['p_am'] >= 0 and loi['ty_le'] < 1e-8 and loi['so_doi_chung'] < 1e-9

# 4. Đối chiếu với SLSQP ở hệ nhỏ
from scipy.optimize import minimize
chenh = []
for i in range(20):
    th = sinh_the_hien(kich_ban_lte(K=4, N=12), 500 + i)
    rng = np.random.default_rng(500 + i)
    A = sua_phep_gan(rng.integers(0, 4, size=12), th.H)
    f_spa = danh_gia(th.H, th.phi, th.P, th.B, A[None])[0]
    h = th.H[A, np.arange(12)] * th.P
    cB = th.B / 12 / 1e6
    def R(s):
        return np.bincount(A, weights=cB * np.log2(1 + np.maximum(s, 0) * h), minlength=4)
    cons = [{'type': 'ineq', 'fun': lambda z: R(z[:-1]) - th.phi * z[-1]},
            {'type': 'ineq', 'fun': lambda z: 1 - z[:-1].sum()}]
    z0 = np.concatenate([np.full(12, 1 / 12), [0.0]])
    z0[-1] = 0.9 * np.min(R(z0[:-1]) / th.phi)
    best = 0
    for st in range(3):
        if st:
            z0 = np.concatenate([rng.dirichlet(np.ones(12)), [0.0]]); z0[-1] = 0.5 * np.min(R(z0[:-1]) / th.phi)
        res = minimize(lambda z: -z[-1], z0, method='SLSQP', bounds=[(0, 1)] * 12 + [(0, None)],
                       constraints=cons, options=dict(maxiter=2000, ftol=1e-14))
        if R(res.x[:-1]).min() >= 0 and res.x[:-1].sum() <= 1 + 1e-9:
            val = np.min(R(res.x[:-1]) / th.phi) * th.phi.sum() * 1e6
            best = max(best, val)
    chenh.append((f_spa - best) / f_spa)
ket_qua['so_voi_slsqp'] = dict(so_ca=len(chenh), chenh_tuong_doi_nho_nhat=float(np.min(chenh)),
                               chenh_tuong_doi_tb=float(np.mean(chenh)))
assert np.min(chenh) > -1e-7

os.makedirs(os.path.join(GOC, 'ket_qua'), exist_ok=True)
with open(os.path.join(GOC, 'ket_qua', 'tn1_kiem_chung_spa.json'), 'w', encoding='utf8') as f:
    json.dump(ket_qua, f, ensure_ascii=False, indent=1)
print(json.dumps(ket_qua, ensure_ascii=False, indent=1))
print('TẤT CẢ KIỂM TRA ĐỀU ĐẠT (PASS)')
