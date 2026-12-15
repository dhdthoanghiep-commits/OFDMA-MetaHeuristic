"""TN1b: Đối chiếu bộ mô phỏng trên kịch bản của Yin và cộng sự [43] (mục 4.2.2)."""
import sys, os, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *
from co_so import shen_tim_nghiem, wong_tuyen_tinh
import numpy as np

DS_K = list(range(2, 17, 2))
SO_BO_KENH = 100
NFE_YIN = 1000


def _viec(args):
    K, i = args
    th = sinh_the_hien(kich_ban_yin(K=K), i)
    B = th.B
    kq = dict(K=K, i=i)
    ub = can_tren(th)
    kq['UB'] = ub['can_tren'] / B
    rf = shen_tim_nghiem(th); kq['root_finding'] = rf['tong_toc_do'] / B; kq['J_rf'] = rf['jain']; kq['D_rf'] = rf['D']
    li = wong_tuyen_tinh(th); kq['linear'] = li['tong_toc_do'] / B; kq['J_li'] = li['jain']; kq['D_li'] = li['D']
    sh = shen_spa(th); kq['Shen_SPA'] = sh['tong_toc_do'] / B
    t = time.perf_counter()
    ac = aco_spa(th, hat_giong(MA_THUAT_TOAN['ACO'], K, th.N, i), so_kien=10, so_vong=100)
    kq['ACO_SPA'] = ac['tong_toc_do'] / B; kq['ACO_sua'] = ac['so_nguoi_duoc_sua']; kq['ACO_t'] = time.perf_counter() - t
    from spa import danh_gia
    import numpy as np
    from spa import toc_do_nguoi_dung
    R_eq = toc_do_nguoi_dung(th.H, ac['A'], np.full(th.N, th.P / th.N), B)
    kq['J_aco_eq'] = chi_so_jain(R_eq, th.phi)
    cfg = cau_hinh_chon()
    kq['GA_SPA'] = chay_mot('GA', th, NFE_YIN, cfg.get('GA', {}), ghi_lich_su=False)['tong_toc_do'] / B
    return kq


if __name__ == '__main__':
    t0 = time.time()
    viec = [(K, i) for K in DS_K for i in range(SO_BO_KENH)]
    with Pool(2) as pool:
        kq = pool.map(_viec, viec, chunksize=5)
    cfg = cau_hinh_chon()
    for K in DS_K:
        ds = [sinh_the_hien(kich_ban_yin(K=K), i) for i in range(SO_BO_KENH)]
        out = chay_sa_lo(ds, NFE_YIN, cfg.get('SA', {}), ghi_lich_su=False)
        for o, r in zip(out, [r for r in kq if r['K'] == K]):
            r['SA_SPA'] = o['tong_toc_do'] / ds[0].B
    with open(os.path.join(KET_QUA, 'tn1_tai_tao_yin.json'), 'w', encoding='utf8') as f:
        json.dump(kq, f)
    cot = ['root_finding', 'linear', 'Shen_SPA', 'ACO_SPA', 'GA_SPA', 'SA_SPA', 'UB']
    print('K  ' + '  '.join('%12s' % c for c in cot) + '   J_rf  J_li  J_acoEQ  ACO_sua')
    for K in DS_K:
        rs = [r for r in kq if r['K'] == K]
        print('%2d ' % K + '  '.join('%12.4f' % np.mean([r[c] for r in rs]) for c in cot) +
              '  %.4f %.4f %.4f %.2f' % (np.mean([r['J_rf'] for r in rs]), np.mean([r['J_li'] for r in rs]),
                                        np.mean([r['J_aco_eq'] for r in rs]), np.mean([r['ACO_sua'] for r in rs])))
    print('Thời gian %.0f s' % (time.time() - t0))
