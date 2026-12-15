"""Vẽ các hình minh họa Chương 3 (Hình 3.1, 3.2, 3.4)."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, RegularPolygon, Rectangle

plt.rcParams.update({'font.family': 'Liberation Serif', 'mathtext.fontset': 'stix',
                     'font.size': 11, 'savefig.dpi': 300})
GOC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(GOC, 'Hình ảnh', 'Chương 3 vẽ lại')
os.makedirs(RA, exist_ok=True)
RONG = 6.3
MAU = ['#4c8bd6', '#ee8a5a', '#45b98a', '#e9b949']
DEN = '#222222'
XAM = '#d4d4d4'


def luu(fig, ten):
    fig.savefig(os.path.join(RA, ten), bbox_inches='tight', pad_inches=0.04, facecolor='white')
    plt.close(fig)


def hinh_3_1():
    fig = plt.figure(figsize=(RONG, 2.75))
    ax = fig.add_axes([0.0, 0.12, 0.34, 0.88])
    ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(RegularPolygon((0, 0), 6, radius=1.2, orientation=np.pi / 6, fill=False, ec=DEN, lw=1.0))
    ue = [(0.40, 0.45), (-0.62, 0.30), (-0.15, -0.72), (0.78, -0.38)]
    nhan = [(0.13, 0.0, 'left'), (0.0, 0.2, 'center'), (0.13, 0.0, 'left'), (0.0, 0.2, 'center')]
    for k, (x, y) in enumerate(ue):
        ax.plot([0, x], [0, y], ls='--', lw=0.8, color='#777777', zorder=1)
        ax.plot(x, y, 'o', ms=9, mfc=MAU[k], mec=DEN, mew=0.8, zorder=3)
        dx, dy, ha = nhan[k]
        ax.text(x + dx, y + dy, 'UE%d' % (k + 1), ha=ha, va='center', fontsize=10.5)
    ax.add_patch(Polygon([(-0.11, -0.09), (0.11, -0.09), (0, 0.13)], closed=True, fc=DEN, ec=DEN, zorder=4))
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.25, 1.2)
    fig.text(0.03, 0.10, '▲ Trạm gốc     ● Người dùng', ha='left', fontsize=10)
    fig.text(0.17, 0.0, '(a)', ha='center', fontsize=11)

    N = 12
    a = np.array([1, 1, 4, 2, 2, 3, 1, 4, 3, 2, 4, 3])
    p = np.array([0.55, 0.40, 0.95, 0.70, 0.55, 0.85, 0.20, 0.80, 0.35, 0.00, 0.90, 0.75])
    ax = fig.add_axes([0.43, 0.29, 0.56, 0.54])
    n = np.arange(1, N + 1)
    ax.bar(n, p, width=0.72, color=[MAU[k - 1] for k in a], edgecolor=DEN, linewidth=0.8)
    ax.set_xlim(0.4, N + 0.6); ax.set_ylim(0, 1.05)
    ax.set_xticks(n); ax.set_yticks([])
    ax.set_xlabel('Sóng mang con $n$', fontsize=11)
    ax.set_ylabel('Công suất $p_{k,n}$', fontsize=11)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ay = fig.add_axes([0.43, 0.86, 0.56, 0.10])
    ay.set_xlim(0.4, N + 0.6); ay.set_ylim(0, 1); ay.axis('off')
    for i in range(N):
        ay.add_patch(Rectangle((n[i] - 0.36, 0.05), 0.72, 0.9, fc=MAU[a[i] - 1], ec=DEN, lw=0.8))
        ay.text(n[i], 0.5, str(a[i]), ha='center', va='center', fontsize=10.5)
    fig.text(0.415, 0.91, '$a_n$', ha='right', va='center', fontsize=12)
    ax.annotate('$p_{k,n}=0$', xy=(10, 0.02), xytext=(9.7, 0.52), ha='center', fontsize=10,
                arrowprops=dict(arrowstyle='->', lw=0.8, color=DEN, shrinkA=2, shrinkB=0))
    fig.text(0.71, 0.0, '(b)', ha='center', fontsize=11)
    luu(fig, 'Hình 3.1.png')


def hop(ax, x, y, w, h, chu, dam=False, nen='white'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.12',
                                fc=nen, ec=DEN, lw=1.6 if dam else 1.0))
    ax.text(x, y, chu, ha='center', va='center', fontsize=11, linespacing=1.35)


def thoi(ax, x, y, w, h, chu):
    ax.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], closed=True,
                         fc='white', ec=DEN, lw=1.0))
    ax.text(x, y, chu, ha='center', va='center', fontsize=11)


def mui_ten(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', lw=1.0, color=DEN, mutation_scale=12, shrinkA=0, shrinkB=0))


def hinh_3_2():
    fig = plt.figure(figsize=(4.9, 6.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    X, W, G = 4.6, 8.0, 0.55
    khoi = [
        ('hop', 0.85, 'Bắt đầu: phép gán $\\mathbf{a}$, ma trận $\\mathbf{H}$, hệ số $\\varphi_k$, $P_{\\mathrm{total}}$', True),
        ('hop', 1.15, 'Sắp xếp $H_{k,n}$ giảm dần trong từng người dùng;\ntính $S_{k,m}$, $C_{k,m}$ và ngưỡng $T_{k,m}$ (3.9)–(3.11)', False),
        ('hop', 0.85, 'Khoanh nghiệm: $x_{\\mathrm{Left}}$, $x_{\\mathrm{Right}}$ theo (3.17), (3.18)', False),
        ('hop', 1.15, 'Chia đôi 8 lần trên $[x_{\\mathrm{Left}},\\, x_{\\mathrm{Right}}]$,\n$F(x)$ tính theo (3.7), (3.13), (3.14)', False),
        ('hop', 1.15, 'Bước Newton (3.19) từ đầu mút phải,\nđạo hàm $dF/dx$ theo (3.16)', False),
        ('thoi', 1.3, '$|\\Delta x| < 10^{-13}x$ ?', False),
        ('hop', 1.15, '$p_{k,n}$ theo (3.5) với $\\mu_k(x^*)$;\n$f(\\mathbf{a}) = x^*(\\varphi_1+\\dots+\\varphi_K)$ (3.20)', False),
        ('hop', 0.85, 'Kết thúc: công suất $\\mathbf{p}$, tổng tốc độ $f(\\mathbf{a})$', True),
    ]
    tong = sum(h for _, h, _, _ in khoi) + G * (len(khoi) - 1)
    ax.set_xlim(0, 10); ax.set_ylim(-0.15, tong + 0.15)
    y = tong
    tam = []
    for loai, h, chu, dam in khoi:
        yc = y - h / 2
        if loai == 'hop':
            hop(ax, X, yc, W, h, chu, dam)
        else:
            thoi(ax, X, yc, 5.6, h, chu)
        tam.append((yc, h))
        y -= h + G
    for (y0, h0), (y1, h1) in zip(tam[:-1], tam[1:]):
        mui_ten(ax, X, y0 - h0 / 2, X, y1 + h1 / 2)
    (yn, hn), (yd, hd) = tam[4], tam[5]
    ax.plot([X + 2.8, 9.3, 9.3], [yd, yd, yn], color=DEN, lw=1.0)
    mui_ten(ax, 9.3, yn, X + W / 2, yn)
    ax.text(X + 3.0, yd + 0.12, 'Không', fontsize=10.5, ha='left', va='bottom')
    ax.text(X + 0.15, yd - hd / 2 - G / 2, 'Có', fontsize=10.5, va='center')
    luu(fig, 'Hình 3.2.png')


def o_vuong(ax, x, y, chu, nen='white', dam=False, co=11, w=0.9, h=0.8, lw=None):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=nen, ec=DEN, lw=lw or (1.8 if dam else 0.8)))
    ax.text(x, y, chu, ha='center', va='center', fontsize=co, fontweight='bold' if dam else 'normal')


def hang_vector(ax, gia_tri, doi=None, nhan='$\\mathbf{a}$'):
    N = len(gia_tri)
    ax.axis('off'); ax.set_xlim(-0.9, N + 0.6); ax.set_ylim(-0.6, 1.25)
    ax.text(0.3, 0, nhan, ha='right', va='center', fontsize=13)
    for n in range(N):
        ax.text(n + 1, 0.85, str(n + 1), ha='center', va='center', fontsize=10, color='#555555')
        d = bool(doi and doi[n])
        o_vuong(ax, n + 1, 0, str(gia_tri[n]), nen=XAM if d else 'white', dam=d)


def hinh_3_4():
    N, K = 8, 3
    a = [1, 1, 3, 1, 3, 1, 3, 1]
    X = np.array([[0.81, 0.99, 0.46, 0.42, 0.09, 1.00, 0.38, 0.78],
                  [0.09, 0.85, 0.57, 0.24, 0.40, 0.83, 0.77, 0.73],
                  [0.36, 0.44, 0.66, 0.10, 0.63, 0.95, 0.89, 0.10]])
    assert list(np.argmax(X, axis=0) + 1) == a
    a_sua = [1, 1, 2, 1, 3, 1, 3, 1]
    fig = plt.figure(figsize=(RONG, 4.3))
    C = 0.62
    L = (1 - C) / 2
    ax = fig.add_axes([L, 0.815, C, 0.165])
    hang_vector(ax, a)
    fig.text(0.5, 0.79, '(a) Vector số nguyên: UE2 chưa có sóng mang con nào', ha='center', fontsize=10.5)
    ax = fig.add_axes([L, 0.33, C, 0.39]); ax.axis('off')
    ax.set_xlim(-0.9, N + 0.6); ax.set_ylim(-0.12, K * 0.85 + 0.55)
    for n in range(N):
        ax.text(n + 1, K * 0.85 + 0.35, str(n + 1), ha='center', va='center', fontsize=10, color='#555555')
        kmax = int(np.argmax(X[:, n]))
        for k in range(K):
            lon = k == kmax
            o_vuong(ax, n + 1, (K - k - 0.5) * 0.85, ('%.2f' % X[k, n]).replace('.', ','), nen=XAM if lon else 'white',
                    dam=lon, co=10, w=1.0, h=0.85, lw=1.5 if lon else 0.8)
    for k in range(K):
        ax.text(0.3, (K - k - 0.5) * 0.85, 'UE%d' % (k + 1), ha='right', va='center', fontsize=10.5)
    fig.text(0.5, 0.285, '(b) Ma trận khóa ngẫu nhiên: ô nền xám là khóa lớn nhất của cột,', ha='center', fontsize=10.5)
    fig.text(0.5, 0.245, 'giải mã theo (3.21) cho đúng vector ở (a)', ha='center', fontsize=10.5)
    ax = fig.add_axes([L, 0.04, C, 0.165])
    hang_vector(ax, a_sua, doi=[x != y for x, y in zip(a, a_sua)])
    fig.text(0.5, 0.0, '(c) Sau bước sửa: sóng mang con 3, nơi UE2 có độ lợi lớn nhất, chuyển cho UE2',
             ha='center', fontsize=10.5)
    luu(fig, 'Hình 3.4.png')


if __name__ == '__main__':
    hinh_3_1(); hinh_3_2(); hinh_3_4()
    print('xong:', sorted(os.listdir(RA)))
