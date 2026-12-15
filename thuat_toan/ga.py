"""Giải thuật di truyền trên biểu diễn số nguyên (GA-SPA, mục 3.6.1)."""
import numpy as np


def ga(bt, rng, kich_thuoc=50, pc=0.9, pm=None, giai_dau=2, tinh_hoa=1):
    K, N = bt.K, bt.N
    pm = 1.0 / N if pm is None else pm
    pop = bt.sua(rng.integers(0, K, size=(kich_thuoc, N)))
    fit = bt.danh_gia(pop)
    while bt.con():
        so_con = min(kich_thuoc - tinh_hoa, bt.con_lai())
        ung_vien = rng.integers(0, kich_thuoc, size=(2 * so_con, giai_dau))
        thang = ung_vien[np.arange(2 * so_con), np.argmax(fit[ung_vien], axis=1)]
        cha, me = pop[thang[:so_con]], pop[thang[so_con:]]
        lai = rng.random(so_con) < pc
        mat_na = (rng.random((so_con, N)) < 0.5) & lai[:, None]
        con = np.where(mat_na, me, cha)
        dot_bien = rng.random((so_con, N)) < pm
        moi = (con + rng.integers(1, K, size=(so_con, N))) % K
        con = np.where(dot_bien, moi, con)
        con = bt.sua(con)
        f_con = bt.danh_gia(con)
        tot = np.argsort(-fit)[:tinh_hoa]
        pop = np.concatenate([pop[tot], con])
        fit = np.concatenate([fit[tot], f_con])
        if pop.shape[0] < kich_thuoc:
            break
    return bt.ket_qua()
