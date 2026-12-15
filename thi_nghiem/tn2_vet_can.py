"""TN2: So sánh các thuật toán với nghiệm tối ưu vét cạn ở hệ nhỏ (mục 4.3)."""
import sys, os, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *
from vet_can import vet_can
from spa import danh_gia
import numpy as np

CAU_HINH_NHO = [(2, 10), (3, 8), (4, 10)]
SO_BO_KENH = 100
NFE = 1000
DS_TT = ['RS', 'GA', 'PSO', 'MMAS', 'LSHADE', 'GWO']


def _viec(args):
    K, N, i = args
    th = sinh_the_hien(kich_ban_lte(K=K, N=N), i)
    cfg = cau_hinh_chon()
    d = {}
    t = time.perf_counter(); ex = vet_can(th); d['OPT'] = ex['tong_toc_do']; d['t_OPT'] = time.perf_counter() - t
    d['so_phep_gan'] = ex['so_phep_gan']
    ub = can_tren(th); d['UB'] = ub['can_tren']
    A = sua_phep_gan(ub['A_doi_ngau'], th.H)
    d['LD'] = float(danh_gia(th.H, th.phi, th.P, th.B, A[None])[0])
    d['Shen'] = shen_spa(th)['tong_toc_do']
    d['ACO'] = aco_spa(th, hat_giong(MA_THUAT_TOAN['ACO'], K, N, i), so_kien=10, so_vong=100)['tong_toc_do']
    bc = kenh_tot_nhat_epa(th); d['BC_EPA'] = bc['tong_toc_do']; d['BC_jain'] = bc['jain']
    for a in DS_TT:
        d[a] = chay_mot(a, th, NFE, cfg.get(a, {}), ghi_lich_su=False)['tong_toc_do']
    return (K, N, i, d)


if __name__ == '__main__':
    t0 = time.time()
    viec = [(K, N, i) for (K, N) in CAU_HINH_NHO for i in range(SO_BO_KENH)]
    with Pool(2) as pool:
        kq = pool.map(_viec, viec, chunksize=1)
    luu = {}
    for K, N, i, d in kq:
        luu.setdefault('%d_%d' % (K, N), {})[str(i)] = d
    cfg = cau_hinh_chon()
    for (K, N) in CAU_HINH_NHO:
        ds = [sinh_the_hien(kich_ban_lte(K=K, N=N), i) for i in range(SO_BO_KENH)]
        out = chay_sa_lo(ds, NFE, cfg.get('SA', {}), ghi_lich_su=False)
        for i, o in enumerate(out):
            luu['%d_%d' % (K, N)][str(i)]['SA'] = o['tong_toc_do']
    with open(os.path.join(KET_QUA, 'tn2_vet_can.json'), 'w', encoding='utf8') as f:
        json.dump(luu, f)
    for (K, N) in CAU_HINH_NHO:
        L = luu['%d_%d' % (K, N)]
        opt = np.array([L[str(i)]['OPT'] for i in range(SO_BO_KENH)])
        print('K=%d N=%d' % (K, N))
        for a in ['UB', 'LD', 'Shen', 'ACO', 'RS', 'GA', 'SA', 'PSO', 'MMAS', 'LSHADE', 'GWO']:
            v = np.array([L[str(i)][a] for i in range(SO_BO_KENH)]) / opt
            print('   %-7s TB %.4f  min %.4f  ty le dat toi uu %.2f' % (a, v.mean(), v.min(), np.mean(v > 1 - 1e-9)))
    print('Thời gian %.0f s' % (time.time() - t0))
