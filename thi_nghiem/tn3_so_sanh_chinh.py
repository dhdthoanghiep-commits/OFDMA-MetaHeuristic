"""TN3: So sánh chính các thuật toán với K = 10, 20, 30 người dùng (mục 4.4)."""
import sys, os, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *
from spa import danh_gia
import numpy as np

NFE = 10000
SO_BO_KENH = 100
MOC_LS = 100
DS_TT = ['RS', 'GA', 'PSO', 'MMAS', 'LSHADE', 'GWO']


def _moc(th):
    t = time.perf_counter(); ub = can_tren(th); t_ub = time.perf_counter() - t
    A = sua_phep_gan(ub['A_doi_ngau'], th.H)
    t = time.perf_counter(); f_ld = danh_gia(th.H, th.phi, th.P, th.B, A[None])[0]; t_ld = time.perf_counter() - t + t_ub
    t = time.perf_counter(); sh = shen_spa(th); t_sh = time.perf_counter() - t
    bc = kenh_tot_nhat_epa(th)
    rng = hat_giong(MA_THUAT_TOAN['RAND'], th.K, th.N, th.chi_so)
    bt = BaiToan(th, 1, ghi_lich_su=False); ngau_nhien_spa(bt, rng)
    return dict(UB=ub['can_tren'], t_UB=t_ub, LD=float(f_ld), t_LD=t_ld, Shen=sh['tong_toc_do'], t_Shen=t_sh,
                BC_EPA=bc['tong_toc_do'], BC_jain=bc['jain'], BC_D=bc['D'], BC_khong_co=bc['so_nguoi_khong_co'],
                RAND=bt.tot_nhat, w_doi_ngau=ub['w'].tolist())


def _viec(args):
    loai, K, i = args
    th = sinh_the_hien(kich_ban_lte(K=K), i)
    cfg = cau_hinh_chon()
    if loai == 'MOC':
        return ('MOC', K, i, _moc(th), None)
    if loai == 'ACO':
        t = time.perf_counter()
        ac = aco_spa(th, hat_giong(MA_THUAT_TOAN['ACO'], K, th.N, i), so_kien=10, ngan_sach=NFE)
        return ('ACO', K, i, dict(f=ac['tong_toc_do'], t=time.perf_counter() - t, sua=ac['so_nguoi_duoc_sua']), None)
    r = chay_mot(loai, th, NFE, cfg.get(loai, {}))
    ls = r['lich_su'][MOC_LS - 1::MOC_LS].astype(np.float32)
    return (loai, K, i, dict(f=r['tong_toc_do'], t=r['thoi_gian'], A=r['A'].tolist()), ls)


def chay(DS_K):
    for K in DS_K:
        t0 = time.time()
        viec = [('MOC', K, i) for i in range(SO_BO_KENH)] + [(a, K, i) for a in DS_TT + ['ACO'] for i in range(SO_BO_KENH)]
        with Pool(2) as pool:
            kq = pool.map(_viec, viec, chunksize=2)
        ds = [sinh_the_hien(kich_ban_lte(K=K), i) for i in range(SO_BO_KENH)]
        out = chay_sa_lo(ds, NFE, cau_hinh_chon().get('SA', {}))
        for i, o in enumerate(out):
            kq.append(('SA', K, i, dict(f=o['tong_toc_do'], t=o['thoi_gian'], A=o['A'].tolist()),
                       o['lich_su'][MOC_LS - 1::MOC_LS].astype(np.float32)))
        luu = {'K': K, 'NFE': NFE, 'ket_qua': {}}
        lich_su = {}
        for loai, k, i, d, ls in kq:
            luu['ket_qua'].setdefault(loai, {})[str(i)] = d
            if ls is not None:
                lich_su.setdefault(loai, np.zeros((SO_BO_KENH, NFE // MOC_LS), np.float32))[i] = ls
        with open(os.path.join(KET_QUA, 'tn3_K%d.json' % K), 'w', encoding='utf8') as f:
            json.dump(luu, f)
        np.savez_compressed(os.path.join(KET_QUA, 'tn3_lich_su_K%d.npz' % K), **lich_su)
        ub = np.array([luu['ket_qua']['MOC'][str(i)]['UB'] for i in range(SO_BO_KENH)])
        print('K = %d (%.0f s)' % (K, time.time() - t0))
        for loai in ['RAND', 'Shen', 'LD', 'ACO'] + ['RS', 'GA', 'SA', 'PSO', 'MMAS', 'LSHADE', 'GWO']:
            if loai in ('RAND', 'Shen', 'LD'):
                v = np.array([luu['ket_qua']['MOC'][str(i)][loai] for i in range(SO_BO_KENH)])
            else:
                v = np.array([luu['ket_qua'][loai][str(i)]['f'] for i in range(SO_BO_KENH)])
            print('   %-7s  ty so TB %.4f  (min %.4f)' % (loai, np.mean(v / ub), np.min(v / ub)))


if __name__ == '__main__':
    DS_K = [int(x) for x in sys.argv[1:]] or [10, 20, 30]
    chay(DS_K)
