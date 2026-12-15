"""Tổng hợp kết quả thống kê và xuất các hình vẽ Chương 4."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import KET_QUA, HINH
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thong_ke import wilcoxon_cap, friedman_holm
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dinh_dang_hinh import PHONG, phay

plt.rcParams.update({'font.family': PHONG, 'font.size': 12.5, 'axes.titlesize': 12.5,
                     'axes.labelsize': 12.5, 'legend.fontsize': 11, 'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
                     'axes.edgecolor': '#52514e', 'axes.linewidth': 0.8, 'savefig.dpi': 300,
                     'axes.spines.top': False, 'axes.spines.right': False})
MH = ['GA', 'SA', 'PSO', 'MMAS', 'LSHADE', 'GWO', 'RS']
TEN = {'GA': 'GA', 'SA': 'SA', 'PSO': 'PSO', 'MMAS': 'MMAS', 'LSHADE': 'L-SHADE', 'GWO': 'GWO', 'RS': 'RS',
       'Shen': 'Shen-SPA', 'LD': 'LD-SPA', 'ACO': 'ACO-SPA', 'RAND': 'RAND', 'UB': 'Cận trên', 'BC_EPA': 'BC-EPA'}
MAU = {'GA': '#2a78d6', 'SA': '#eb6834', 'PSO': '#1baf7a', 'MMAS': '#eda100', 'LSHADE': '#e87ba4',
       'GWO': '#008300', 'RS': '#6250d6', 'ACO': '#e34948'}
LUOI = '#e1e0d9'
TH = {}


def doc(ten):
    p = os.path.join(KET_QUA, ten)
    if not os.path.exists(p):
        return None
    if ten.endswith('.npz'):
        return dict(np.load(p))
    with open(p, encoding='utf8') as f:
        return json.load(f)


def luu(fig, ten):
    fig.savefig(os.path.join(HINH, ten), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def tom_tat(v):
    v = np.asarray(v, float)
    return dict(tb=float(v.mean()), dlc=float(v.std(ddof=1)) if v.size > 1 else 0.0, min=float(v.min()),
                max=float(v.max()), trung_vi=float(np.median(v)))


def tn3():
    out = {}
    for K in (10, 20, 30):
        d = doc('tn3_K%d.json' % K)
        if d is None:
            continue
        kq = d['ket_qua']
        n = len(kq['MOC'])
        idx = [str(i) for i in range(n)]
        ub = np.array([kq['MOC'][i]['UB'] for i in idx])
        v = {}
        for a in ['RAND', 'Shen', 'LD']:
            v[a] = np.array([kq['MOC'][i][a] for i in idx])
        v['BC_EPA'] = np.array([kq['MOC'][i]['BC_EPA'] for i in idx])
        for a in MH + ['ACO']:
            v[a] = np.array([kq[a][i]['f'] for i in idx])
        t = {a: float(np.mean([kq[a][i]['t'] for i in idx])) for a in MH + ['ACO']}
        t['Shen'] = float(np.mean([kq['MOC'][i]['t_Shen'] for i in idx]))
        t['UB'] = float(np.mean([kq['MOC'][i]['t_UB'] for i in idx]))
        t['LD'] = float(np.mean([kq['MOC'][i]['t_LD'] for i in idx]))
        r = {a: v[a] / ub for a in v}
        bang = {a: dict(ty_so=tom_tat(r[a]), Mbps=tom_tat(v[a] / 1e6)) for a in v}
        bang['UB'] = dict(Mbps=tom_tat(ub / 1e6))
        jain_bc = [kq['MOC'][i]['BC_jain'] for i in idx]
        D_bc = [kq['MOC'][i]['BC_D'] for i in idx]
        khong_co = [kq['MOC'][i]['BC_khong_co'] for i in idx]
        ds_fr = ['GA', 'SA', 'PSO', 'MMAS', 'LSHADE', 'GWO', 'RS', 'Shen', 'LD', 'ACO']
        X = np.column_stack([v[a] for a in ds_fr])
        fr = friedman_holm(X, ds_fr)
        tot = fr['doi_chung']
        wil = {}
        for a in ds_fr:
            if a != tot:
                wil[a] = wilcoxon_cap(v[tot], v[a])
        for a, b in [('SA', 'MMAS'), ('SA', 'GA'), ('MMAS', 'GA'), ('MMAS', 'LD'), ('GA', 'LD'), ('GA', 'Shen')]:
            wil['%s_vs_%s' % (a, b)] = wilcoxon_cap(v[a], v[b])
        out['K%d' % K] = dict(n=n, bang=bang, thoi_gian=t, friedman=fr, wilcoxon=wil, BC_jain=tom_tat(jain_bc),
                              BC_D=tom_tat(D_bc), BC_so_nguoi_khong_co=tom_tat(khong_co),
                              ACO_so_nguoi_sua=tom_tat([kq['ACO'][i]['sua'] for i in idx]),
                              ty_le_MH_vuot_LD={a: float(np.mean(v[a] > v['LD'])) for a in MH})
    TH['tn3'] = out
    if not out:
        return
    ks = [k for k in (10, 20, 30) if 'K%d' % k in out]
    fig, axs = plt.subplots(1, len(ks), figsize=(10.0, 4.2), sharey=True)
    axs = np.atleast_1d(axs)
    thu_tu = ['SA', 'MMAS', 'GA', 'PSO', 'LSHADE', 'GWO', 'RS', 'LD', 'Shen', 'ACO']
    for ax, K in zip(axs, ks):
        d = doc('tn3_K%d.json' % K)['ket_qua']
        idx = [str(i) for i in range(len(d['MOC']))]
        ub = np.array([d['MOC'][i]['UB'] for i in idx])
        data = []
        for a in thu_tu:
            if a in ('Shen', 'LD'):
                data.append(np.array([d['MOC'][i][a] for i in idx]) / ub)
            else:
                data.append(np.array([d[a][i]['f'] for i in idx]) / ub)
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        medianprops=dict(color='#0b0b0b', lw=1.2), flierprops=dict(marker='o', ms=2.5, mfc='#898781', mec='none'),
                        whiskerprops=dict(color='#52514e', lw=0.8), capprops=dict(color='#52514e', lw=0.8),
                        boxprops=dict(lw=0.8, color='#52514e'))
        for patch, a in zip(bp['boxes'], thu_tu):
            patch.set_facecolor(MAU.get(a, '#c3c2b7') if a not in ('Shen', 'LD') else '#c3c2b7')
        ax.set_xticks(range(1, len(thu_tu) + 1))
        ax.set_xticklabels([TEN[a] for a in thu_tu], rotation=55, ha='right')
        ax.yaxis.grid(True, color=LUOI, lw=0.6)
        ax.set_title('$K$ = %d' % K)
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel('Tổng tốc độ / cận trên')
    fig.tight_layout()
    luu(fig, 'hinh_4_2_hop_tn3.png')


def tn2():
    d = doc('tn2_vet_can.json')
    if d is None:
        return
    out = {}
    for cfg, L in d.items():
        idx = sorted(L, key=int)
        opt = np.array([L[i]['OPT'] for i in idx])
        o = dict(n=len(idx), so_phep_gan=int(L[idx[0]]['so_phep_gan']), t_OPT=float(np.mean([L[i]['t_OPT'] for i in idx])))
        for a in ['UB', 'LD', 'Shen', 'ACO', 'RS', 'GA', 'SA', 'PSO', 'MMAS', 'LSHADE', 'GWO']:
            r = np.array([L[i][a] for i in idx]) / opt
            o[a] = dict(ty_so=tom_tat(r), dat_toi_uu=float(np.mean(r > 1 - 1e-9)))
        out[cfg] = o
    TH['tn2'] = out


def hoi_tu():
    h = doc('tn4_hoi_tu.npz')
    if h is None:
        return
    fig, axs = plt.subplots(1, 3, figsize=(10.0, 3.7), sharey=False)
    out = {}
    for ax, K in zip(axs, (10, 20, 30)):
        d = doc('tn3_K%d.json' % K)
        if d is None:
            continue
        d = d['ket_qua']
        so = h['GA_K%d' % K].shape[0]
        ub = np.array([d['MOC'][str(i)]['UB'] for i in range(so)])
        x = np.arange(1, h['GA_K%d' % K].shape[1] + 1) * 100
        o = {}
        for a in MH:
            key = '%s_K%d' % (a, K)
            if key not in h:
                continue
            r = h[key] / ub[:, None]
            m = np.median(r, axis=0)
            ax.plot(x, m, color=MAU[a], lw=1.6, label=TEN[a])
            o[a] = {str(nfe): float(m[nfe // 100 - 1]) for nfe in (1000, 3000, 10000, 30000) if nfe // 100 <= len(m)}
        for a, ls in [('LD', '--'), ('Shen', ':')]:
            ref = np.median(np.array([d['MOC'][str(i)][a] for i in range(so)]) / ub)
            ax.axhline(ref, color='#52514e', ls=ls, lw=1.2, label=TEN[a])
            o[a] = float(ref)
        ax.set_xscale('log')
        ax.set_xlabel('Số lần đánh giá (NFE)')
        ax.set_title('$K$ = %d' % K)
        ax.yaxis.grid(True, color=LUOI, lw=0.6)
        ax.set_ylim(0.3 if K > 10 else 0.5, 1.0)
        out['K%d' % K] = o
    axs[0].set_ylabel('Trung vị của tổng tốc độ / cận trên')
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    luu(fig, 'hinh_4_3_hoi_tu.png')
    TH['hoi_tu'] = out


def do_nhay():
    d = doc('tn4_do_nhay.json')
    if d is None:
        return
    out = {}
    for cd, L in d.items():
        idx = sorted(L['MOC'], key=int)
        ub = np.array([L['MOC'][i]['UB'] for i in idx])
        o = {'UB_Mbps': float(np.mean(ub) / 1e6)}
        for a in ['Shen', 'LD']:
            o[a] = float(np.mean(np.array([L['MOC'][i][a] for i in idx]) / ub))
        o['BC_Mbps'] = float(np.mean([L['MOC'][i]['BC'] for i in idx]) / 1e6)
        for a in MH:
            if a in L:
                o[a] = float(np.mean(np.array([L[a][i]['f'] for i in idx]) / ub))
        out[cd] = o
    TH['do_nhay'] = out
    cds = [c for c in ('P33', 'P38', 'P43', 'P48') if c in out]
    if not cds:
        return
    P = [float(c[1:]) + 0.1 for c in cds]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for a in MH:
        ax.plot(P, [out[c].get(a, np.nan) for c in cds], 'o-', color=MAU[a], lw=1.6, ms=5, label=TEN[a])
    for a, ls in [('LD', '--'), ('Shen', ':')]:
        ax.plot(P, [out[c][a] for c in cds], 's' + ls, color='#52514e', lw=1.2, ms=4.5, label=TEN[a])
    ax.set_xticks(P)
    ax.set_xticklabels([phay(p, '%.1f') for p in P])
    ax.set_xlabel('Tổng công suất phát $P_{\\mathrm{tot}}$ (dBm)')
    ax.set_ylabel('Tổng tốc độ / cận trên (trung bình)')
    ax.yaxis.grid(True, color=LUOI, lw=0.6)
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    luu(fig, 'hinh_4_4_do_nhay.png')


def thoi_gian():
    d = doc('tn4_thoi_gian.json')
    if d is None:
        return
    TH['thoi_gian'] = d
    tn3_ = TH.get('tn3', {})
    ks = [k for k in (10, 20, 30) if 'K%d' % k in d and 'K%d' % k in tn3_]
    if not ks:
        return
    fig, axs = plt.subplots(1, len(ks), figsize=(10.0, 3.8), sharey=True)
    axs = np.atleast_1d(axs)
    nhan_cho = []
    for ax, K in zip(axs, ks):
        t = d['K%d' % K]
        b = tn3_['K%d' % K]['bang']
        diem = []
        for a in MH + ['ACO']:
            ax.plot(t[a], b[a]['ty_so']['tb'], 'o', ms=8, color=MAU[a], mec='white', mew=1.0, zorder=3)
            diem.append((t[a], b[a]['ty_so']['tb'], TEN[a]))
        for a, mk in [('Shen', 's'), ('LD', 'D')]:
            tt = t['Shen'] if a == 'Shen' else t['UB']
            ax.plot(tt, b[a]['ty_so']['tb'], mk, ms=7, color='#52514e', mec='white', mew=1.0, zorder=3)
            diem.append((tt, b[a]['ty_so']['tb'], TEN[a]))
        ax.set_xscale('log')
        ax.set_xlim(3e-4, 15)
        ax.set_xlabel('Thời gian chạy trung bình (s)')
        ax.set_title('$K$ = %d' % K)
        ax.yaxis.grid(True, color=LUOI, lw=0.6)
        ax.xaxis.grid(True, color=LUOI, lw=0.6)
        nhan_cho.append((ax, diem))
    axs[0].set_ylabel('Tổng tốc độ / cận trên (trung bình)')
    fig.tight_layout()
    for ax, diem in nhan_cho:
        dat_nhan(fig, ax, diem)
    luu(fig, 'hinh_4_5_thoi_gian.png')


def dat_nhan(fig, ax, diem, co=10.5):
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    khung = ax.get_window_extent(r)
    da_chiem = []
    for x, y, _ in diem:
        px, py = ax.transData.transform((x, y))
        da_chiem.append(Bbox.from_extents(px - 6, py - 6, px + 6, py + 6))
    thu = [(6, 3, 'left', 'bottom'), (6, -3, 'left', 'top'), (-6, 3, 'right', 'bottom'), (-6, -3, 'right', 'top'),
           (0, 7, 'center', 'bottom'), (0, -7, 'center', 'top'), (9, 0, 'left', 'center'), (-9, 0, 'right', 'center'),
           (12, 9, 'left', 'bottom'), (12, -9, 'left', 'top'), (-12, 9, 'right', 'bottom'), (-12, -9, 'right', 'top'),
           (0, 14, 'center', 'bottom'), (0, -14, 'center', 'top'),
           (-14, -4, 'right', 'top'), (14, -4, 'left', 'top'), (0, -18, 'center', 'top'), (-18, 0, 'right', 'center')]
    for x, y, s in sorted(diem, key=lambda z: -z[1]):
        chon = None
        for dx, dy, ha, va in thu:
            tx = ax.annotate(s, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va, fontsize=co,
                             zorder=4)
            bb = tx.get_window_extent(r).expanded(1.04, 1.12)
            trong = khung.x0 <= bb.x0 and bb.x1 <= khung.x1 and khung.y0 <= bb.y0 and bb.y1 <= khung.y1
            if trong and not any(bb.overlaps(o) for o in da_chiem):
                chon = (tx, bb)
                break
            tx.remove()
        if chon is None:
            tx = ax.annotate(s, (x, y), xytext=(6, 3), textcoords='offset points', ha='left', va='bottom', fontsize=co)
            chon = (tx, tx.get_window_extent(r))
            print('  canh bao: nhan %r co the chong lan' % s)
        da_chiem.append(chon[1])


YIN_HINH5 = {  # số liệu đọc từ Hình 5 của Yin [43] (bit/s/Hz)
    'root_finding': [3.435, 3.515, 3.545, 3.59, 3.61, 3.63, 3.66, 3.675],
    'linear': [3.525, 3.65, 3.675, 3.71, 3.735, 3.785, 3.81, 3.835],
    'ACO_SPA': [3.60, 3.76, 3.805, 3.85, 3.875, 3.93, 3.97, 4.01]}


def tn1_yin():
    d = doc('tn1_tai_tao_yin.json')
    t1 = doc('tn1_kiem_chung_spa.json')
    if t1 is not None:
        TH['tn1_spa'] = t1
    if d is None:
        return
    Ks = sorted(set(r['K'] for r in d))
    cot = ['root_finding', 'linear', 'Shen_SPA', 'ACO_SPA', 'GA_SPA', 'SA_SPA', 'UB']
    tb = {c: [float(np.mean([r[c] for r in d if r['K'] == K])) for K in Ks] for c in cot if c in d[0]}
    tb['J_rf'] = [float(np.mean([r['J_rf'] for r in d if r['K'] == K])) for K in Ks]
    tb['J_li'] = [float(np.mean([r['J_li'] for r in d if r['K'] == K])) for K in Ks]
    tb['D_rf'] = [float(np.mean([r['D_rf'] for r in d if r['K'] == K])) for K in Ks]
    tb['D_li'] = [float(np.mean([r['D_li'] for r in d if r['K'] == K])) for K in Ks]
    tb['J_aco_eq'] = [float(np.mean([r['J_aco_eq'] for r in d if r['K'] == K])) for K in Ks]
    tb['ACO_sua'] = [float(np.mean([r['ACO_sua'] for r in d if r['K'] == K])) for K in Ks]
    tb['lech_rf'] = [float(a - b) for a, b in zip(tb['root_finding'], YIN_HINH5['root_finding'])]
    tb['lech_li'] = [float(a - b) for a, b in zip(tb['linear'], YIN_HINH5['linear'])]
    TH['tn1_yin'] = dict(K=Ks, tb=tb, yin_hinh5=YIN_HINH5)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.9))
    mau = {'root_finding': '#2a78d6', 'linear': '#1baf7a', 'ACO_SPA': '#e34948'}
    ax = axs[0]
    for c, ten in [('linear', 'Tuyến tính [41]'), ('root_finding', 'Tìm nghiệm [32]')]:
        ax.plot(Ks, YIN_HINH5[c], 'o--', color=mau[c], mfc='white', lw=1.2, ms=5, label=ten + ' theo [43]')
        ax.plot(Ks, tb[c], 'o-', color=mau[c], lw=1.6, ms=5, label=ten + ', tái tạo')
    ax.set_ylabel('Tổng tốc độ (bit/s/Hz)')
    lo_, hi_ = min(min(tb['root_finding']), min(YIN_HINH5['root_finding'])), max(max(tb['linear']), max(YIN_HINH5['linear']))
    ax.set_ylim(lo_ - 0.03, hi_ + 0.42 * (hi_ - lo_))
    ax.legend(fontsize=10, frameon=False, loc='upper left')
    ax.set_title('(a) Tìm nghiệm và tuyến tính', fontsize=12)
    ax = axs[1]
    ax.plot(Ks, YIN_HINH5['ACO_SPA'], 'o--', color=mau['ACO_SPA'], mfc='white', lw=1.2, ms=5, label='ACO-SPA theo [43]')
    ax.plot(Ks, tb['ACO_SPA'], 'o-', color=mau['ACO_SPA'], lw=1.6, ms=5, label='ACO-SPA, tái tạo')
    ax.plot(Ks, tb['UB'], '-', color='#0b0b0b', lw=1.3, label='Cận trên (tái tạo)')
    ax.set_ylim(0, 4.6)
    ax.legend(fontsize=10, frameon=False, loc='center right')
    ax.set_title('(b) ACO-SPA', fontsize=12)
    ax = axs[2]
    for c, m, ls, mk, lab in [('UB', '#0b0b0b', '-', None, 'Cận trên'), ('SA_SPA', '#eb6834', '-', 'o', 'SA-SPA'),
                              ('Shen_SPA', '#52514e', ':', 's', 'Shen-SPA'), ('GA_SPA', '#2a78d6', '-', 'o', 'GA-SPA')]:
        ax.plot(Ks, tb[c], marker=mk, ms=4.5, ls=ls, color=m, lw=1.5, label=lab)
    lo_, hi_ = min(tb['GA_SPA']), max(tb['UB'])
    ax.set_ylim(lo_ - 0.45 * (hi_ - lo_), hi_ + 0.05)
    ax.legend(fontsize=10, frameon=False, loc='lower left', ncol=2)
    ax.set_title('(c) Cận trên và các phương pháp dùng SPA', fontsize=12)
    for ax in axs:
        ax.set_xlabel('Số người dùng $K$'); ax.set_xticks(Ks); ax.yaxis.grid(True, color=LUOI, lw=0.6)
    fig.tight_layout()
    luu(fig, 'hinh_4_1_yin.png')


def trung_lap():
    d = doc('trung_lap.json')
    if d is not None:
        TH['trung_lap'] = d


if __name__ == '__main__':
    tn3(); tn2(); hoi_tu(); do_nhay(); thoi_gian(); tn1_yin(); trung_lap()
    with open(os.path.join(KET_QUA, 'tong_hop.json'), 'w', encoding='utf8') as f:
        json.dump(TH, f, ensure_ascii=False, indent=1)
    print('Đã tổng hợp:', list(TH))
