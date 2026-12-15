"""Cấu hình dùng chung, sinh seed và hàm gọi chạy cho các thí nghiệm."""
import os, sys, json, time
import numpy as np

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (GOC, os.path.join(GOC, 'thuat_toan')):
    if p not in sys.path:
        sys.path.insert(0, p)

from kenh import kich_ban_lte, kich_ban_yin, sinh_the_hien
from bai_toan import BaiToan, BaiToanLo, sua_phep_gan
from can_tren import can_tren
from co_so import (tim_ngau_nhien, ngau_nhien_spa, kenh_tot_nhat_epa, shen_spa, aco_spa,
                   chi_so_jain, do_lech_ty_le)
from ga import ga
from sa import sa
from pso import pso
from mmas import mmas
from lshade import lshade
from gwo import gwo

KET_QUA = os.path.join(GOC, 'ket_qua')
HINH = os.path.join(GOC, 'hinh')
os.makedirs(KET_QUA, exist_ok=True)
os.makedirs(HINH, exist_ok=True)

HAM = dict(RS=tim_ngau_nhien, GA=ga, SA=sa, PSO=pso, MMAS=mmas, LSHADE=lshade, GWO=gwo)

CAU_HINH_PATH = os.path.join(KET_QUA, 'cau_hinh_chon.json')


def cau_hinh_chon():
    if os.path.exists(CAU_HINH_PATH):
        with open(CAU_HINH_PATH, encoding='utf8') as f:
            return json.load(f)
    return {k: {} for k in HAM}


def hat_giong(*so):
    return np.random.default_rng(np.random.SeedSequence([20261018] + [int(x) for x in so]))


MA_THUAT_TOAN = {'RS': 1, 'GA': 2, 'SA': 3, 'PSO': 4, 'MMAS': 5, 'LSHADE': 6, 'GWO': 7, 'ACO': 8, 'RAND': 9}


def chay_mot(ten, th, ngan_sach, cau_hinh=None, lan=0, ghi_lich_su=True):
    rng = hat_giong(MA_THUAT_TOAN[ten], th.K, th.N, th.chi_so, lan)
    bt = BaiToan(th, ngan_sach, ghi_lich_su=ghi_lich_su)
    HAM[ten](bt, rng, **(cau_hinh or {}))
    return bt.ket_qua()


def chay_sa_lo(ds_th, ngan_sach, cau_hinh=None, lan=0, ghi_lich_su=True):
    th0 = ds_th[0]
    rng = hat_giong(MA_THUAT_TOAN['SA'], th0.K, th0.N, th0.chi_so, len(ds_th), lan)
    lo = BaiToanLo(ds_th, ngan_sach, ghi_lich_su=ghi_lich_su)
    t = time.perf_counter()
    sa(lo, rng, **(cau_hinh or {}))
    dt = (time.perf_counter() - t) / len(ds_th)
    out = []
    for r in range(len(ds_th)):
        out.append(dict(tong_toc_do=float(lo.tot_nhat[r]), A=lo.A_tot_nhat[r].copy(), nfe=lo.nfe,
                        thoi_gian=dt, lich_su=None if lo.lich_su is None else lo.lich_su[r]))
    return out
