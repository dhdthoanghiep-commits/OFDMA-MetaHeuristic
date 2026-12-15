"""Đo tỷ lệ phép gán phân biệt và khoảng cách Hamming trong quá trình tìm kiếm (mục 4.6.2)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import *
import bai_toan
import numpy as np

DS = ['GA', 'SA', 'PSO', 'MMAS', 'LSHADE', 'GWO', 'RS']
SO = 5
NFE = 10000

_goc = bai_toan.BaiToan.danh_gia
SO_TAY = {}


def danh_gia_ghi(self, A):
    A2 = np.atleast_2d(A)
    m = min(A2.shape[0], self.ngan_sach - self.nfe)
    s = SO_TAY.setdefault(id(self), dict(tong=0, tap=set(), ham=[], cai_thien=0, nua_sau=0))
    for a in A2[:m]:
        s['tap'].add(a.astype(np.int16).tobytes())
    s['tong'] += m
    tot_truoc = self.tot_nhat
    if self.A_tot_nhat is not None and self.nfe >= self.ngan_sach // 2 and m > 0:
        s['ham'].extend(np.sum(A2[:m] != self.A_tot_nhat[None, :], axis=1).tolist())
    f = _goc(self, A)
    if self.nfe - m >= self.ngan_sach // 2 and m > 0:
        tot = np.maximum.accumulate(np.concatenate([[tot_truoc], f[:m]]))
        s['cai_thien'] += int(np.sum(tot[1:] > tot[:-1]))
        s['nua_sau'] += m
    return f


bai_toan.BaiToan.danh_gia = danh_gia_ghi

if __name__ == '__main__':
    kq = {}
    for K in (10, 20, 30):
        for a in DS:
            o = dict(khac_nhau=[], hamming=[], cai_thien=[])
            for i in range(SO):
                th = sinh_the_hien(kich_ban_lte(K=K), i)
                SO_TAY.clear()
                rng = hat_giong(MA_THUAT_TOAN[a], th.K, th.N, th.chi_so, 3)
                bt = bai_toan.BaiToan(th, NFE, ghi_lich_su=False)
                HAM[a](bt, rng, **(cau_hinh_chon().get(a, {})))
                s = SO_TAY[id(bt)]
                o['khac_nhau'].append(len(s['tap']) / s['tong'])
                o['hamming'].append(float(np.mean(s['ham'])))
                o['cai_thien'].append(s['cai_thien'] / max(1, s['nua_sau']))
            kq['K%d_%s' % (K, a)] = {k: float(np.mean(v)) for k, v in o.items()}
            print(K, a, ' '.join('%s %.4f' % (k, np.mean(v)) for k, v in o.items()), flush=True)
    with open(os.path.join(KET_QUA, 'trung_lap.json'), 'w', encoding='utf8') as f:
        json.dump(kq, f, indent=1)
