"""Các thí nghiệm kiểm tra bổ sung cho mục 4.3, 4.4 và 4.6.2."""
import sys, os, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *
from vet_can import vet_can
from spa import danh_gia
import numpy as np

SO_BO_KENH = 100


def lp_tu_doi_ngau(th, mu):
    """Tìm hệ số chia sẻ thời gian c_kn bằng quy hoạch tuyến tính từ nghiệm đối ngẫu."""
    from scipy.optimize import linprog
    H, phi, P, B = th.H, th.phi, th.P, th.B
    K, N = H.shape
    r = (B / N) * np.log2(np.maximum(mu[:, None] * H, 1.0)) / 1e6
    p = np.maximum(mu[:, None] - 1.0 / H, 0.0)
    nv = K * N + 1
    cobj = np.zeros(nv); cobj[-1] = -1.0
    A, b = [], []
    for k in range(K):
        row = np.zeros(nv); row[k * N:(k + 1) * N] = -r[k]; row[-1] = phi[k]; A.append(row); b.append(0.0)
    for n in range(N):
        row = np.zeros(nv); row[[k * N + n for k in range(K)]] = 1.0; A.append(row); b.append(1.0)
    row = np.zeros(nv); row[:K * N] = (p / P).ravel(); A.append(row); b.append(1.0)
    res = linprog(cobj, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, None)] * nv, method='highs')
    c = np.clip(res.x[:K * N].reshape(K, N), 0, None)
    c = c / np.maximum(c.sum(axis=0, keepdims=True), 1.0)
    c = c / max(float(np.sum(c * p)) / P, 1.0)
    R = np.sum(c * r, axis=1)
    chia_se = int(np.sum((c > 1e-6).sum(axis=0) >= 2))
    return float(np.min(R / phi)) * 1e6 * float(np.sum(phi)), chia_se


def kiem_tra_lp():
    t0 = time.time()
    out = {}
    for (K, N) in [(2, 10), (3, 8), (4, 10), (5, 8)]:
        g, cs = [], []
        for i in range(SO_BO_KENH):
            th = sinh_the_hien(kich_ban_lte(K=K, N=N), i)
            ub = can_tren(th)
            lb, so = lp_tu_doi_ngau(th, np.asarray(ub['w']))
            g.append((ub['can_tren'] - lb) / ub['can_tren']); cs.append(so)
        out['%d_%d' % (K, N)] = dict(khoang_cach=g, chia_se=cs, N=N)
    for K in (10, 20, 30):
        d = json.load(open(os.path.join(KET_QUA, 'tn3_K%d.json' % K), encoding='utf8'))['ket_qua']['MOC']
        g, cs = [], []
        for i in range(SO_BO_KENH):
            th = sinh_the_hien(kich_ban_lte(K=K), i)
            ubv = d[str(i)]['UB']
            lb, so = lp_tu_doi_ngau(th, np.array(d[str(i)]['w_doi_ngau']))
            g.append((ubv - lb) / ubv); cs.append(so)
        out['K%d' % K] = dict(khoang_cach=g, chia_se=cs, N=th.N)
    with open(os.path.join(KET_QUA, 'tn5_lp_kiem_tra.json'), 'w', encoding='utf8') as f:
        json.dump(out, f)
    for k, v in out.items():
        g, cs = np.array(v['khoang_cach']), np.array(v['chia_se'])
        print('%-5s (UB - LB_LP)/UB  TB %.1e  max %.1e  min %.1e | so song mang con chia se TB %.1f (min %d, max %d) / %d'
              % (k, g.mean(), g.max(), g.min(), cs.mean(), cs.min(), cs.max(), v['N']))
    print('Thời gian %.0f s' % (time.time() - t0))


DS_TT = ['RS', 'GA', 'PSO', 'MMAS', 'LSHADE', 'GWO']


def _viec_tai_cao(args):
    K, N, i, nfe = args
    th = sinh_the_hien(kich_ban_lte(K=K, N=N), i)
    cfg = cau_hinh_chon()
    d = {}
    t = time.perf_counter(); ex = vet_can(th); d['OPT'] = ex['tong_toc_do']; d['t_OPT'] = time.perf_counter() - t
    d['so_phep_gan'] = ex['so_phep_gan']
    ub = can_tren(th); d['UB'] = ub['can_tren']
    A = sua_phep_gan(ub['A_doi_ngau'], th.H)
    d['LD'] = float(danh_gia(th.H, th.phi, th.P, th.B, A[None])[0])
    d['Shen'] = shen_spa(th)['tong_toc_do']
    d['ACO'] = aco_spa(th, hat_giong(MA_THUAT_TOAN['ACO'], K, N, i), so_kien=10, so_vong=nfe // 10)['tong_toc_do']
    for a in DS_TT:
        d[a] = chay_mot(a, th, nfe, cfg.get(a, {}), ghi_lich_su=False)['tong_toc_do']
    return (K, N, i, d)


def tai_cao(cfgs=((5, 8),), so_bo=SO_BO_KENH, nfe=1000, ten='tn5_tai_cao.json'):
    t0 = time.time()
    viec = [(K, N, i, nfe) for (K, N) in cfgs for i in range(so_bo)]
    with Pool(2) as pool:
        kq = pool.map(_viec_tai_cao, viec, chunksize=1)
    luu = {}
    for K, N, i, d in kq:
        luu.setdefault('%d_%d' % (K, N), {})[str(i)] = d
    cfg = cau_hinh_chon()
    for (K, N) in cfgs:
        ds = [sinh_the_hien(kich_ban_lte(K=K, N=N), i) for i in range(so_bo)]
        out = chay_sa_lo(ds, nfe, cfg.get('SA', {}), ghi_lich_su=False)
        for i, o in enumerate(out):
            luu['%d_%d' % (K, N)][str(i)]['SA'] = o['tong_toc_do']
    with open(os.path.join(KET_QUA, ten), 'w', encoding='utf8') as f:
        json.dump(luu, f)
    for (K, N) in cfgs:
        L = luu['%d_%d' % (K, N)]
        opt = np.array([L[str(i)]['OPT'] for i in range(so_bo)])
        print('K=%d N=%d  (%d phép gán hợp lệ, vét cạn TB %.1f s)' % (K, N, L['0']['so_phep_gan'],
                                                                    np.mean([L[str(i)]['t_OPT'] for i in range(so_bo)])))
        for a in ['UB', 'LD', 'Shen', 'ACO', 'RS', 'GA', 'SA', 'PSO', 'MMAS', 'LSHADE', 'GWO']:
            v = np.array([L[str(i)][a] for i in range(so_bo)]) / opt
            print('   %-7s TB %.4f  min %.4f  max %.4f  ty le dat toi uu %.2f' % (a, v.mean(), v.min(), v.max(),
                                                                                   np.mean(v > 1 - 1e-9)))
    print('Thời gian %.0f s' % (time.time() - t0))


SO_BO_LAP = 10
SO_LAN = 10
NFE_LAP = 10000


def _viec_lap_lai(args):
    a, K, i, lan = args
    th = sinh_the_hien(kich_ban_lte(K=K), i)
    r = chay_mot(a, th, NFE_LAP, cau_hinh_chon().get(a, {}), lan=lan, ghi_lich_su=False)
    return (a, K, i, lan, float(r['tong_toc_do']))


def lap_lai(DS_K=(10, 20, 30)):
    t0 = time.time()
    viec = [(a, K, i, lan) for K in DS_K for a in DS_TT for i in range(SO_BO_LAP) for lan in range(1, SO_LAN + 1)]
    with Pool(2) as pool:
        kq = pool.map(_viec_lap_lai, viec, chunksize=2)
    luu = {}
    for a, K, i, lan, f in kq:
        luu.setdefault('K%d' % K, {}).setdefault(a, {}).setdefault(str(i), {})[str(lan)] = f
    cfg = cau_hinh_chon()
    for K in DS_K:
        ds = [sinh_the_hien(kich_ban_lte(K=K), i) for i in range(SO_BO_LAP)]
        for lan in range(1, SO_LAN + 1):
            out = chay_sa_lo(ds, NFE_LAP, cfg.get('SA', {}), lan=lan, ghi_lich_su=False)
            for i, o in enumerate(out):
                luu['K%d' % K].setdefault('SA', {}).setdefault(str(i), {})[str(lan)] = float(o['tong_toc_do'])
    with open(os.path.join(KET_QUA, 'tn5_lap_lai.json'), 'w', encoding='utf8') as f:
        json.dump(luu, f)
    print('Thời gian %.0f s' % (time.time() - t0))


def _viec_ga_khoa(args):
    K, i, pm_he_so = args
    from ga_khoa import ga_khoa
    th = sinh_the_hien(kich_ban_lte(K=K), i)
    rng = hat_giong(11, K, th.N, i, 0)
    bt = BaiToan(th, 10000, ghi_lich_su=False)
    t = time.perf_counter()
    ga_khoa(bt, rng, kich_thuoc=50, giai_dau=3, pm=pm_he_so / th.N)
    return (K, i, float(bt.tot_nhat), time.perf_counter() - t)


def ga_khoa_chay(pm_he_so=1.0, so_bo=SO_BO_KENH, ten='tn5_ga_khoa.json'):
    t0 = time.time()
    viec = [(K, i, pm_he_so) for K in (10, 20, 30) for i in range(so_bo)]
    with Pool(2) as pool:
        kq = pool.map(_viec_ga_khoa, viec, chunksize=2)
    luu = {}
    for K, i, f, t in kq:
        luu.setdefault('K%d' % K, {})[str(i)] = dict(f=f, t=t)
    with open(os.path.join(KET_QUA, ten), 'w', encoding='utf8') as f:
        json.dump(dict(pm_he_so=pm_he_so, ket_qua=luu), f)
    for K in (10, 20, 30):
        d = json.load(open(os.path.join(KET_QUA, 'tn3_K%d.json' % K), encoding='utf8'))['ket_qua']
        ub = np.array([d['MOC'][str(i)]['UB'] for i in range(so_bo)])
        ga = np.array([d['GA'][str(i)]['f'] for i in range(so_bo)])
        gk = np.array([luu['K%d' % K][str(i)]['f'] for i in range(so_bo)])
        print('K=%d  GA (so nguyen) %.4f   GA (khoa ngau nhien, pm=%.2f/N) %.4f   t %.2f s' % (
            K, np.mean(ga / ub), pm_he_so, np.mean(gk / ub), np.mean([luu['K%d' % K][str(i)]['t'] for i in range(so_bo)])))
    print('Thời gian %.0f s' % (time.time() - t0))


def ga_khoa_trung_lap(so=5, nfe=10000):
    import do_trung_lap as dtl
    import bai_toan
    from ga_khoa import ga_khoa
    kq = {}
    for K in (10, 20, 30):
        o = dict(khac_nhau=[], hamming=[], cai_thien=[])
        for i in range(so):
            th = sinh_the_hien(kich_ban_lte(K=K), i)
            dtl.SO_TAY.clear()
            rng = hat_giong(11, th.K, th.N, th.chi_so, 3)
            bt = bai_toan.BaiToan(th, nfe, ghi_lich_su=False)
            ga_khoa(bt, rng, kich_thuoc=50, giai_dau=3)
            s = dtl.SO_TAY[id(bt)]
            o['khac_nhau'].append(len(s['tap']) / s['tong'])
            o['hamming'].append(float(np.mean(s['ham'])))
            o['cai_thien'].append(s['cai_thien'] / max(1, s['nua_sau']))
        kq['K%d_GA_khoa' % K] = {k: float(np.mean(v)) for k, v in o.items()}
        print(K, 'GA_khoa', ' '.join('%s %.4f' % (k, np.mean(v)) for k, v in o.items()), flush=True)
    with open(os.path.join(KET_QUA, 'tn5_ga_khoa_trung_lap.json'), 'w', encoding='utf8') as f:
        json.dump(kq, f, indent=1)


if __name__ == '__main__':
    lenh = sys.argv[1] if len(sys.argv) > 1 else 'kiem_tra_lp'
    if lenh == 'kiem_tra_lp':
        kiem_tra_lp()
    elif lenh == 'tai_cao':
        tai_cao()
    elif lenh == 'lap_lai':
        lap_lai()
    elif lenh == 'ga_khoa':
        hs = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
        so_bo = int(sys.argv[3]) if len(sys.argv) > 3 else SO_BO_KENH
        ga_khoa_chay(hs, so_bo, 'tn5_ga_khoa.json' if hs == 1.0 and so_bo == SO_BO_KENH else 'tn5_ga_khoa_%g_%d.json' % (hs, so_bo))
    elif lenh == 'ga_khoa_tl':
        ga_khoa_trung_lap()
    else:
        raise SystemExit('lenh khong hop le: ' + lenh)
