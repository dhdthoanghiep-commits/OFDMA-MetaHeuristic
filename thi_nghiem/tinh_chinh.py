"""Tinh chỉnh tham số trên tập kênh riêng 1000-1009 (mục 4.1.4)."""
import sys, os, json, itertools, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *

NFE = 10000
DS_K = (20, 30)
DS_CHI_SO = list(range(1000, 1010))

CAU_HINH = {
    'GA': [dict(kich_thuoc=50, pm=None), dict(kich_thuoc=30), dict(kich_thuoc=100),
           dict(kich_thuoc=50, pm=2 / 48), dict(kich_thuoc=50, giai_dau=3)],
    'SA': [dict(L=100, ty_le_cuoi=1e-3), dict(L=50, ty_le_cuoi=1e-3), dict(L=200, ty_le_cuoi=1e-3),
           dict(L=100, ty_le_cuoi=1e-2), dict(L=100, ty_le_cuoi=1e-4)],
    'PSO': [dict(so_hat=20, vmax=0.2), dict(so_hat=20, vmax=0.1), dict(so_hat=20, vmax=0.5),
            dict(so_hat=40, vmax=0.2)],
    'MMAS': [dict(so_kien=20, rho=0.02, beta=1.0), dict(so_kien=20, rho=0.1, beta=1.0),
             dict(so_kien=10, rho=0.02, beta=1.0), dict(so_kien=20, rho=0.02, beta=2.0),
             dict(so_kien=20, rho=0.02, beta=0.0)],
    'LSHADE': [dict(N_init=100), dict(N_init=50), dict(N_init=200)],
    'GWO': [dict(so_soi=20), dict(so_soi=10), dict(so_soi=30)],
}


def _viec(args):
    ten, j, ch, K, i = args
    th = sinh_the_hien(kich_ban_lte(K=K), i)
    r = chay_mot(ten, th, NFE, ch, lan=100 + j, ghi_lich_su=False)
    return ten, j, K, i, r['tong_toc_do'], r['thoi_gian']


if __name__ == '__main__':
    t0 = time.time()
    ub = {}
    for K in DS_K:
        for i in DS_CHI_SO:
            ub[(K, i)] = can_tren(sinh_the_hien(kich_ban_lte(K=K), i))['can_tren']
    viec = [(ten, j, ch, K, i) for ten, ds in CAU_HINH.items() if ten != 'SA'
            for j, ch in enumerate(ds) for K in DS_K for i in DS_CHI_SO]
    with Pool(2) as pool:
        kq = pool.map(_viec, viec, chunksize=4)
    for j, ch in enumerate(CAU_HINH['SA']):
        for K in DS_K:
            ds = [sinh_the_hien(kich_ban_lte(K=K), i) for i in DS_CHI_SO]
            out = chay_sa_lo(ds, NFE, ch, lan=100 + j, ghi_lich_su=False)
            for i, o in zip(DS_CHI_SO, out):
                kq.append(('SA', j, K, i, o['tong_toc_do'], o['thoi_gian']))
    import csv
    with open(os.path.join(KET_QUA, 'tinh_chinh.csv'), 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['thuat_toan', 'cau_hinh_so', 'cau_hinh', 'K', 'chi_so', 'tong_toc_do', 'can_tren', 'ty_so', 'thoi_gian'])
        for ten, j, K, i, val, tg in kq:
            w.writerow([ten, j, json.dumps(CAU_HINH[ten][j]), K, i, val, ub[(K, i)], val / ub[(K, i)], tg])
    import numpy as np
    chon = {'RS': {}}
    print('Tinh chỉnh (tỷ số trung bình so với cận trên, K = 20 và 30):')
    for ten, ds in CAU_HINH.items():
        tb = []
        for j in range(len(ds)):
            v = [val / ub[(K, i)] for (t_, jj, K, i, val, tg) in kq if t_ == ten and jj == j]
            tb.append(np.mean(v))
            print('  %-7s %-45s %.4f' % (ten, json.dumps(ds[j]), tb[-1]))
        chon[ten] = ds[int(np.argmax(tb))]
    with open(CAU_HINH_PATH, 'w', encoding='utf8') as f:
        json.dump(chon, f, ensure_ascii=False, indent=1)
    print('Đã chọn:', chon)
    print('Thời gian: %.0f s' % (time.time() - t0))
