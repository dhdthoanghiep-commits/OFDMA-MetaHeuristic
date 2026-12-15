"""Kiểm định phi tham số Wilcoxon ghép cặp và Friedman kèm hiệu chỉnh Holm (mục 4.1.3)."""
import numpy as np
from scipy import stats


def wilcoxon_cap(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    if np.all(d == 0):
        return dict(p=1.0, R_cong=0.0, R_tru=0.0, so_thang=0, so_thua=0)
    r = stats.rankdata(np.abs(d))
    R_cong = float(np.sum(r[d > 0]) + 0.5 * np.sum(r[d == 0]))
    R_tru = float(np.sum(r[d < 0]) + 0.5 * np.sum(r[d == 0]))
    p = float(stats.wilcoxon(a, b, zero_method='zsplit').pvalue)
    return dict(p=p, R_cong=R_cong, R_tru=R_tru, so_thang=int(np.sum(d > 0)), so_thua=int(np.sum(d < 0)))


def friedman_holm(X, ten):
    X = np.asarray(X, float)
    n, k = X.shape
    hang = np.vstack([stats.rankdata(-row) for row in X])  # hạng 1 là tốt nhất
    R = hang.mean(axis=0)
    chi2 = 12 * n / (k * (k + 1)) * (np.sum(R ** 2) - k * (k + 1) ** 2 / 4)
    p_f = float(stats.chi2.sf(chi2, k - 1))
    # thống kê Iman-Davenport
    FF = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) - chi2 > 0 else np.inf
    p_id = float(stats.f.sf(FF, k - 1, (k - 1) * (n - 1))) if np.isfinite(FF) else 0.0
    dc = int(np.argmin(R))
    se = np.sqrt(k * (k + 1) / (6 * n))
    rows = []
    for j in range(k):
        if j == dc:
            continue
        z = (R[j] - R[dc]) / se
        p = 2 * stats.norm.sf(abs(z))
        rows.append([ten[j], R[j], z, p])
    rows.sort(key=lambda r: r[3])
    m = len(rows)
    apv_prev = 0.0
    for i, r in enumerate(rows):
        apv = min(1.0, max(apv_prev, (m - i) * r[3]))
        r.append(apv)
        apv_prev = apv
    return dict(hang_tb=dict(zip(ten, R.tolist())), chi2=float(chi2), p_friedman=p_f, FF=float(FF), p_iman=p_id,
                doi_chung=ten[dc], holm=[dict(thuat_toan=r[0], hang=r[1], z=r[2], p=r[3], p_holm=r[4]) for r in rows])
