"""Khảo sát ảnh hưởng của giới hạn vết mùi và hệ số beta lên ACO-SPA (mục 4.2.2)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *
from spa import toc_do_nguoi_dung
import numpy as np

CAU_HINH = {'goc [0,01;10], beta 2': dict(tau_min=0.01, tau_max=10.0, beta=2.0),
            'hep [0,5;2], beta 2': dict(tau_min=0.5, tau_max=2.0, beta=2.0),
            'rat hep [0,9;1,1], beta 2': dict(tau_min=0.9, tau_max=1.1, beta=2.0),
            'goc, beta 1': dict(tau_min=0.01, tau_max=10.0, beta=1.0)}
SO = 20

if __name__ == '__main__':
    kq = {}
    for ten_kb, tao, Ks, nfe in [('yin', kich_ban_yin, (4, 8, 16), None), ('lte', kich_ban_lte, (10, 20), 10000)]:
        for K in Ks:
            ds = [sinh_the_hien(tao(K=K), i) for i in range(SO)]
            ub = np.array([can_tren(th)['can_tren'] for th in ds])
            for ten, cfg in CAU_HINH.items():
                f, jeq, sua = [], [], []
                for i, th in enumerate(ds):
                    rng = hat_giong(MA_THUAT_TOAN['ACO'], K, th.N, i, 99)
                    o = aco_spa(th, rng, so_kien=10, ngan_sach=nfe, **cfg) if nfe else aco_spa(th, rng, so_kien=10, so_vong=100, **cfg)
                    f.append(o['tong_toc_do'])
                    R_eq = toc_do_nguoi_dung(th.H, o['A'], np.full(th.N, th.P / th.N), th.B)
                    jeq.append(chi_so_jain(R_eq, th.phi))
                    sua.append(o['so_nguoi_duoc_sua'])
                f = np.array(f)
                kq['%s_K%d_%s' % (ten_kb, K, ten)] = dict(eta=float(np.mean(f / ub)), f_bps_hz=float(np.mean(f) / ds[0].B),
                                                         J_eq=float(np.mean(jeq)), sua=float(np.mean(sua)))
                print(ten_kb, K, ten, 'eta %.3f  f %.3f  J_eq %.3f  sua %.2f' % (np.mean(f / ub), np.mean(f) / ds[0].B,
                                                                               np.mean(jeq), np.mean(sua)), flush=True)
    with open(os.path.join(KET_QUA, 'kiem_tra_aco.json'), 'w', encoding='utf8') as fo:
        json.dump(kq, fo, indent=1)
