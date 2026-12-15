"""Chạy tuần tự toàn bộ các bước thực nghiệm Chương 4 và lưu tiến độ vào ket_qua/."""
import os, sys, subprocess, time, platform, datetime

GOC = os.path.dirname(os.path.abspath(__file__))
KQ = os.path.join(GOC, 'ket_qua')
os.makedirs(KQ, exist_ok=True)

BUOC = [
    ('tinh_chinh',      ['thi_nghiem/tinh_chinh.py'],                     'tinh_chinh.log'),
    ('kiem_chung_spa',  ['kiem_thu/test_spa.py'],                         'tn1_kiem_chung_spa.log'),
    ('TN3',             ['thi_nghiem/tn3_so_sanh_chinh.py', '10', '20', '30'], 'tn3.log'),
    ('TN2',             ['thi_nghiem/tn2_vet_can.py'],                    'tn2.log'),
    ('TN4_hoi_tu',      ['thi_nghiem/tn4_hoi_tu_do_nhay.py', 'hoi_tu'],    'tn4_hoi_tu.log'),
    ('TN4_thoi_gian',   ['thi_nghiem/tn4_hoi_tu_do_nhay.py', 'thoi_gian'], 'tn4_thoi_gian.log'),
    ('TN4_do_nhay',     ['thi_nghiem/tn4_hoi_tu_do_nhay.py', 'do_nhay'],   'tn4_do_nhay.log'),
    ('TN1_yin',         ['thi_nghiem/tn1_tai_tao_yin.py'],                'tn1_yin.log'),
    ('kiem_tra_aco',    ['thi_nghiem/kiem_tra_aco.py'],                   'kiem_tra_aco.log'),
    ('trung_lap',       ['thi_nghiem/do_trung_lap.py'],                   'trung_lap.log'),
    ('TN5_kiem_tra_lp', ['thi_nghiem/tn5_bo_sung.py', 'kiem_tra_lp'],     'tn5_lp_kiem_tra.log'),
    ('TN5_tai_cao',     ['thi_nghiem/tn5_bo_sung.py', 'tai_cao'],         'tn5_tai_cao.log'),
    ('TN5_lap_lai',     ['thi_nghiem/tn5_bo_sung.py', 'lap_lai'],         'tn5_lap_lai.log'),
    ('TN5_ga_khoa',     ['thi_nghiem/tn5_bo_sung.py', 'ga_khoa'],         'tn5_ga_khoa.log'),
    ('TN5_ga_khoa_tl',  ['thi_nghiem/tn5_bo_sung.py', 'ga_khoa_tl'],      'tn5_ga_khoa_trung_lap.log'),
    ('phan_tich',       ['thi_nghiem/phan_tich.py'],                      'phan_tich.log'),
]


def ghi(dong):
    s = '[%s] %s' % (datetime.datetime.now().strftime('%d/%m %H:%M:%S'), dong)
    print(s, flush=True)
    with open(os.path.join(KQ, 'tien_do.log'), 'a', encoding='utf8') as f:
        f.write(s + '\n')


def main():
    dx = os.path.join(KQ, 'da_xong.txt')
    xong = set()
    if os.path.exists(dx):
        with open(dx, encoding='utf8') as f:
            xong = {d.strip() for d in f if d.strip()}
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    ghi('bat dau | python %s | %s | %d luong CPU' % (platform.python_version(), platform.processor(), os.cpu_count() or 0))
    t_all = time.time()
    for ten, lenh, log in BUOC:
        if ten in xong:
            ghi('bo qua %s (da xong truoc do)' % ten)
            continue
        ghi('chay %s ...' % ten)
        t0 = time.time()
        with open(os.path.join(KQ, log), 'w', encoding='utf8') as f:
            r = subprocess.run([sys.executable, '-u'] + lenh, cwd=GOC, stdout=f, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        if r.returncode == 0:
            ghi('xong %s (%.0f s)' % (ten, dt))
            with open(dx, 'a', encoding='utf8') as f:
                f.write(ten + '\n')
        else:
            ghi('LOI %s (ma %d, %.0f s) - xem ket_qua/%s' % (ten, r.returncode, dt, log))
    ghi('XONG TAT CA (%.0f phut)' % ((time.time() - t_all) / 60))


if __name__ == '__main__':
    main()
