#!/bin/bash
# Chạy toàn bộ thí nghiệm Chương 4 theo thứ tự
cd "$(dirname "$0")"
luu() { echo "[$(date +%H:%M:%S)] xong $1" >> ket_qua/tien_do.log; }
echo "[$(date +%H:%M:%S)] bat dau" > ket_qua/tien_do.log
python3 thi_nghiem/tinh_chinh.py > ket_qua/tinh_chinh.log 2>&1; luu tinh_chinh
python3 kiem_thu/test_spa.py > ket_qua/tn1_kiem_chung_spa.log 2>&1; luu kiem_chung_spa
python3 thi_nghiem/tn3_so_sanh_chinh.py 10 20 30 > ket_qua/tn3.log 2>&1; luu TN3
python3 thi_nghiem/tn2_vet_can.py > ket_qua/tn2.log 2>&1; luu TN2
python3 thi_nghiem/tn4_hoi_tu_do_nhay.py hoi_tu > ket_qua/tn4_hoi_tu.log 2>&1; luu TN4_hoi_tu
python3 thi_nghiem/tn4_hoi_tu_do_nhay.py thoi_gian > ket_qua/tn4_thoi_gian.log 2>&1; luu TN4_thoi_gian
python3 thi_nghiem/tn4_hoi_tu_do_nhay.py do_nhay > ket_qua/tn4_do_nhay.log 2>&1; luu TN4_do_nhay
python3 thi_nghiem/tn1_tai_tao_yin.py > ket_qua/tn1_yin.log 2>&1; luu TN1_yin
python3 thi_nghiem/kiem_tra_aco.py > ket_qua/kiem_tra_aco.log 2>&1; luu kiem_tra_aco
python3 thi_nghiem/do_trung_lap.py > ket_qua/trung_lap.log 2>&1; luu trung_lap
python3 thi_nghiem/tn5_bo_sung.py kiem_tra_lp > ket_qua/tn5_lp_kiem_tra.log 2>&1; luu TN5_kiem_tra_lp
python3 thi_nghiem/tn5_bo_sung.py tai_cao > ket_qua/tn5_tai_cao.log 2>&1; luu TN5_tai_cao
python3 thi_nghiem/tn5_bo_sung.py lap_lai > ket_qua/tn5_lap_lai.log 2>&1; luu TN5_lap_lai
python3 thi_nghiem/tn5_bo_sung.py ga_khoa > ket_qua/tn5_ga_khoa.log 2>&1; luu TN5_ga_khoa
python3 thi_nghiem/tn5_bo_sung.py ga_khoa_tl > ket_qua/tn5_ga_khoa_trung_lap.log 2>&1; luu TN5_ga_khoa_tl
python3 thi_nghiem/phan_tich.py > ket_qua/phan_tich.log 2>&1; luu phan_tich
echo "[$(date +%H:%M:%S)] XONG" >> ket_qua/tien_do.log
