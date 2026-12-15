"""TN4: Khảo sát hội tụ, độ nhạy theo công suất/tỷ lệ và thời gian chạy (mục 4.5)."""
import sys, os, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *
from spa import danh_gia, spa_lo
import numpy as np

DS_TT = ['RS', 'GA', 'PSO', 'MMAS', 'LSHADE', 'GWO']


def _viec_hoi_tu(args):
    a, K, i, NFE = args
    th = sinh_the_hien(kich_ban_lte(K=K), i)
    r = chay_mot(a, th, NFE, cau_hinh_chon().get(a, {}), lan=7)
    return a, K, i, r['tong_toc_do'], r['lich_su'][99::100].astype(np.float32)


def hoi_tu(NFE=30000, SO=20):
    out = {}
    viec = [(a, K, i, NFE) for K in (10, 20, 30) for a in DS_TT for i in range(SO)]
    with Pool(2) as pool:
        kq = pool.map(_viec_hoi_tu, viec, chunksize=1)
    for K in (10, 20, 30):
        ds = [sinh_the_hien(kich_ban_lte(K=K), i) for i in range(SO)]
        o = chay_sa_lo(ds, NFE, cau_hinh_chon().get('SA', {}), lan=7)
        for i, oo in enumerate(o):
            kq.append(('SA', K, i, oo['tong_toc_do'], oo['lich_su'][99::100].astype(np.float32)))
    ls = {}
    for a, K, i, f, h in kq:
        ls.setdefault('%s_K%d' % (a, K), np.zeros((SO, NFE // 100), np.float32))[i] = h
    np.savez_compressed(os.path.join(KET_QUA, 'tn4_hoi_tu.npz'), **ls)
    print('xong hội tụ')


CAI_DAT = [('P33', dict(P_dbm=33.1)), ('P38', dict(P_dbm=38.1)), ('P43', dict(P_dbm=43.1)),
           ('P48', dict(P_dbm=48.1)), ('phi_deu', dict(P_dbm=43.1, pmf_phi=None))]


def _viec_do_nhay(args):
    ten_cd, kw, a, i = args
    th = sinh_the_hien(kich_ban_lte(K=20, **kw), i)
    if a == 'MOC':
        ub = can_tren(th)
        A = sua_phep_gan(ub['A_doi_ngau'], th.H)
        return ten_cd, a, i, dict(UB=ub['can_tren'], LD=float(danh_gia(th.H, th.phi, th.P, th.B, A[None])[0]),
                                  Shen=shen_spa(th)['tong_toc_do'], BC=kenh_tot_nhat_epa(th)['tong_toc_do'])
    r = chay_mot(a, th, 10000, cau_hinh_chon().get(a, {}), lan=11, ghi_lich_su=False)
    return ten_cd, a, i, dict(f=r['tong_toc_do'])


def do_nhay(SO=30):
    viec = [(t, kw, a, i) for (t, kw) in CAI_DAT for a in ['MOC'] + DS_TT for i in range(SO)]
    with Pool(2) as pool:
        kq = pool.map(_viec_do_nhay, viec, chunksize=1)
    luu = {}
    for t, a, i, d in kq:
        luu.setdefault(t, {}).setdefault(a, {})[str(i)] = d
    for (t, kw) in CAI_DAT:
        ds = [sinh_the_hien(kich_ban_lte(K=20, **kw), i) for i in range(SO)]
        o = chay_sa_lo(ds, 10000, cau_hinh_chon().get('SA', {}), lan=11, ghi_lich_su=False)
        luu[t]['SA'] = {str(i): dict(f=oo['tong_toc_do']) for i, oo in enumerate(o)}
    with open(os.path.join(KET_QUA, 'tn4_do_nhay.json'), 'w', encoding='utf8') as f:
        json.dump(luu, f)
    for (t, kw) in CAI_DAT:
        ub = np.array([luu[t]['MOC'][str(i)]['UB'] for i in range(SO)])
        s = '%-8s' % t
        for a in ['Shen', 'LD'] + DS_TT + ['SA']:
            v = np.array([luu[t]['MOC'][str(i)][a] if a in ('Shen', 'LD') else luu[t][a][str(i)]['f'] for i in range(SO)])
            s += ' %s %.4f' % (a, np.mean(v / ub))
        print(s)


def thoi_gian(SO=10, NFE=10000):
    import platform
    kq = {'may': platform.processor() or platform.machine(), 'python': platform.python_version(),
          'numpy': np.__version__}
    for K in (10, 20, 30):
        d = {}
        for i in range(SO):
            th = sinh_the_hien(kich_ban_lte(K=K), i)
            t = time.perf_counter(); shen_spa(th); d.setdefault('Shen', []).append(time.perf_counter() - t)
            t = time.perf_counter(); can_tren(th); d.setdefault('UB', []).append(time.perf_counter() - t)
            for a in DS_TT + ['SA']:
                t = time.perf_counter()
                chay_mot(a, th, NFE, cau_hinh_chon().get(a, {}), lan=13, ghi_lich_su=False)
                d.setdefault(a, []).append(time.perf_counter() - t)
            t = time.perf_counter()
            aco_spa(th, hat_giong(8, K, 48, i), so_kien=10, ngan_sach=NFE)
            d.setdefault('ACO', []).append(time.perf_counter() - t)
        th = sinh_the_hien(kich_ban_lte(K=K), 0)
        rng = np.random.default_rng(0)
        for M in (1, 20, 100):
            A = sua_phep_gan(rng.integers(0, K, size=(M, 48)), th.H)
            G = th.H[A, np.arange(48)]
            n = max(20, 2000 // M)
            t = time.perf_counter()
            for _ in range(n):
                spa_lo(G, A, th.phi, th.P, th.B, K=K)
            d['SPA_lo%d_us_moi_lan' % M] = (time.perf_counter() - t) / (n * M) * 1e6
        kq['K%d' % K] = {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in d.items()}
        print(K, kq['K%d' % K])
    with open(os.path.join(KET_QUA, 'tn4_thoi_gian.json'), 'w', encoding='utf8') as f:
        json.dump(kq, f, indent=1)


if __name__ == '__main__':
    viec = sys.argv[1] if len(sys.argv) > 1 else 'tat_ca'
    if viec in ('hoi_tu', 'tat_ca'):
        hoi_tu()
    if viec in ('do_nhay', 'tat_ca'):
        do_nhay()
    if viec in ('thoi_gian', 'tat_ca'):
        thoi_gian()
