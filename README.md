# Tối ưu phân bổ tài nguyên trong hệ thống OFDMA bằng các thuật toán Meta-heuristic

Mã nguồn mô phỏng cho Khóa luận tốt nghiệp – **Bộ môn Viễn thông, Khoa Công nghệ Điện tử, Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH)**.

## Tổng quan

Bộ mô phỏng cài đặt **khung tối ưu hai tầng** cho bài toán tối đa hóa tổng tốc độ đường xuống hệ thống OFDMA đơn ô có ràng buộc công bằng tỷ lệ tốc độ $R_1 : R_2 : \dots : R_K = \varphi_1 : \varphi_2 : \dots : \varphi_K$:

- **Tầng trong (phân bổ công suất SPA cải tiến):** Thuật toán đổ nước có ngưỡng bảo đảm công suất không âm $p_{k,n} \ge 0$, giải phương trình tổng công suất một ẩn $F(x) = 0$ bằng phương pháp chia đôi kết hợp Newton (vector hóa theo lô bằng NumPy).
- **Tầng ngoài (gán sóng mang con):** Sáu thuật toán meta-heuristic cùng chạy dưới một ngân sách số lần đánh giá hàm mục tiêu (NFE) cố định:
  - Biểu diễn số nguyên: **GA-SPA**, **SA-SPA**, **MMAS-SPA**.
  - Biểu diễn khóa ngẫu nhiên: **PSO-SPA**, **L-SHADE-SPA**, **GWO-SPA**.
- **Các mốc đối chứng và kiểm chứng:** Tìm kiếm vét cạn cho hệ nhỏ (`vet_can.py`), cận trên đối ngẫu Lagrange giải bằng làm trơn log-sum-exp và L-BFGS-B (`can_tren.py`), các phương pháp cơ sở (`RAND`, `RS`, `BC-EPA`, `LD-SPA`, `Shen-SPA`, `ACO-SPA`, tìm nghiệm [32], tuyến tính [41]) và kiểm định thống kê phi tham số Friedman cùng thủ tục hiệu chỉnh Holm (`thong_ke.py`).

## Tổ chức thư mục

| Tệp / Thư mục | Nội dung |
| :--- | :--- |
| `kenh.py` | Mô hình kênh truyền (kịch bản LTE ETU và kịch bản của Yin và cộng sự [43]) và sinh bộ kênh tất định theo `SeedSequence` |
| `spa.py` | Thuật toán SPA vector hóa (đổ nước có ngưỡng, chia đôi kết hợp Newton) và cài đặt đối chứng loại dần |
| `bai_toan.py` | Khung hai tầng gồm hàm thích nghi SPA, bộ đếm NFE, giải mã khóa ngẫu nhiên và bước sửa tất định |
| `thuat_toan/` | Sáu thuật toán meta-heuristic (`ga.py`, `sa.py`, `pso.py`, `mmas.py`, `lshade.py`, `gwo.py`), `ga_khoa.py` (thí nghiệm bổ sung) và các phương pháp đối chứng (`co_so.py`) |
| `vet_can.py` | Tìm kiếm vét cạn trên tập phép gán hợp lệ $\mathcal{C}_{K,N}$ cho hệ thống nhỏ |
| `can_tren.py` | Tính cận trên tổng tốc độ qua bài toán đối ngẫu Lagrange và hàm kiểm chứng SLSQP |
| `thong_ke.py` | Kiểm định thống kê phi tham số Friedman và thủ tục hiệu chỉnh Holm |
| `kiem_thu/test_spa.py` | Bộ kiểm chứng SPA (ví dụ Goldsmith [12], đối chiếu Shen [32] và bộ giải SLSQP) |
| `thi_nghiem/` | Các kịch bản tinh chỉnh tham số, thí nghiệm TN1–TN5, phân tích thống kê và vẽ hình |
| `ket_qua/` | Dữ liệu kết quả đã lưu (`.json`, `.csv`, `.npz`) phục vụ tái lập bảng biểu và hình vẽ |
| `hinh/` | Các hình kết quả Chương 4 (`hinh_4_1_yin.png` – `hinh_4_5_thoi_gian.png`) |
| `chay_tat_ca.py`, `chay_tat_ca.sh` | Kịch bản chạy lại toàn bộ thí nghiệm Chương 4 theo đúng thứ tự trên Windows / Linux |

## Yêu cầu môi trường

- Python `>= 3.10`
- Các thư viện trong `requirements.txt` (`numpy`, `scipy`, `matplotlib`)

Cài đặt nhanh:

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Hướng dẫn chạy

### 1. Kiểm chứng thuật toán SPA
```bash
python kiem_thu/test_spa.py
```

### 2. Tổng hợp số liệu thống kê và vẽ lại toàn bộ hình Chương 4 từ kết quả đã lưu
```bash
python thi_nghiem/phan_tich.py
```

### 3. Chạy từng thí nghiệm hoặc chạy lại toàn bộ Chương 4
```bash
# Chạy toàn bộ theo đúng thứ tự (Windows):
python chay_tat_ca.py

# Hoặc trên Linux:
bash chay_tat_ca.sh
```

Mọi bộ kênh và thuật toán đều sử dụng bộ sinh số ngẫu nhiên `numpy.random.SeedSequence` cố định nên kết quả tái lập được khi chạy lại trên cùng cấu hình môi trường.
