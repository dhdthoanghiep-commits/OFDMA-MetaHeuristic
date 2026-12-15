"""GA-SPA trên biểu diễn khóa ngẫu nhiên để tách ảnh hưởng biểu diễn (mục 4.6.2)."""
import numpy as np


def ga_khoa(bt, rng, kich_thuoc=50, pc=0.9, pm=None, giai_dau=3, tinh_hoa=1):
    K, N = bt.K, bt.N
    D = K * N
    pm = 1.0 / N if pm is None else pm
    pop = rng.random((kich_thuoc, D))
    fit = bt.danh_gia(bt.giai_ma(pop))
    while bt.con():
        so_con = min(kich_thuoc - tinh_hoa, bt.con_lai())
        ung_vien = rng.integers(0, kich_thuoc, size=(2 * so_con, giai_dau))
        thang = ung_vien[np.arange(2 * so_con), np.argmax(fit[ung_vien], axis=1)]
        cha, me = pop[thang[:so_con]], pop[thang[so_con:]]
        lai = rng.random(so_con) < pc
        mat_na = (rng.random((so_con, D)) < 0.5) & lai[:, None]
        con = np.where(mat_na, me, cha)
        dot_bien = rng.random((so_con, D)) < pm
        con = np.where(dot_bien, rng.random((so_con, D)), con)
        f_con = bt.danh_gia(bt.giai_ma(con))
        tot = np.argsort(-fit)[:tinh_hoa]
        pop = np.concatenate([pop[tot], con])
        fit = np.concatenate([fit[tot], f_con])
        if pop.shape[0] < kich_thuoc:
            break
    return bt.ket_qua()
