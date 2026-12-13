# Hệ thống Khử nhiễu Âm thanh LTI & Nhận diện Nốt nhạc (ET2060E)

Bài tập lớn học phần **Tín hiệu và Hệ thống (ET2060E)** — Trường Điện – Điện tử, Đại học Bách Khoa Hà Nội.

## 1. Tổng quan hệ thống
Hệ thống gồm 3 khối xử lý nối tiếp cho tín hiệu âm thanh piano đơn âm (`.wav`, Mono, 16-bit, $f_s = 44100\text{ Hz}$):

1. **Khối tạo nhiễu (`code/noise_generator.py`):** Đọc, chuẩn hóa tín hiệu $x[n] \in [-1, 1]$ và cộng 3 thành phần nhiễu có kiểm soát: nhiễu ù điện lưới $50\text{ Hz}$, nhiễu rít cao tần $5000\text{ Hz}$ và nhiễu trắng Gauss (AWGN) theo mức $\text{SNR}_w$ cho trước (`seed = 42`).
2. **Khối lọc số LTI (`code/noise_filter.py`):** Thiết kế hệ ghép nối tiếp $H(z) = H_{\text{notch}}(z)\cdot H_{\text{bp}}(z)$ bậc 10 ổn định BIBO (Notch $50\text{ Hz}$, $Q = 30$ + Butterworth thông dải $[80, 2500]\text{ Hz}$, $N = 4$, dạng SOS), thực thi lọc hai chiều không lệch pha (`filtfilt`/`sosfiltfilt`).
3. **Khối tách khung & nhận diện nốt (`code/note_detector.py`):** Phát hiện điểm bắt đầu nốt theo năng lượng ngắn hạn (làm mượt FIR 3 điểm + nén log) và ước lượng tần số cơ bản $f_0$ bằng FFT 65536 điểm kết hợp Phổ tích họa âm (HPS), ánh xạ sang tên nốt chuẩn ($A4 = 440\text{ Hz}$) và xuất clip từng nốt riêng lẻ.

## 2. Cấu trúc thư mục
```text
.
├── code/
│   ├── noise_generator.py   # Khối 1: Đọc file .wav & cộng nhiễu có kiểm soát
│   ├── noise_filter.py      # Khối 2: Bộ lọc LTI Notch + Bandpass, phân tích BIBO & SNR
│   ├── note_detector.py     # Khối 3: Tách khung Onset, FFT + HPS & xuất clip từng nốt
│   ├── main.py              # Chương trình điều phối trung tâm có menu chọn mẫu
│   └── experiments.py       # Thực nghiệm mở rộng: SNR Sweep, Ablation & FFT vs. HPS
├── sound_sample/            # 4 tệp mẫu piano đơn âm (fur_elise, mtp(1..3).wav)
├── result/                  # Tệp .wav sau tạo nhiễu / sau lọc, clip nốt & đồ thị (figures/)
├── requirements.txt
└── README.md
```

## 3. Cài đặt & Chạy chương trình

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy chương trình chính (có menu chọn 1 mẫu hoặc chạy tất cả)
```bash
python code/main.py
```

### Chạy bộ thực nghiệm mở rộng (SNR Sweep, Ablation & FFT vs. HPS)
```bash
python code/experiments.py
```

## 4. Kết quả tiêu biểu ($\text{SNR}_w = 15\text{ dB}$, $A_1 = 0.10$, $A_2 = 0.05$)
| Mẫu | SNR vào (dB) | SNR ra (dB) | $\Delta$SNR (dB) | Số nốt (Gốc / Nhiễu / Lọc) | Sau lọc vs. bản sạch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fur_elise.wav` | 6.76 | 24.57 | +17.81 | 35 / 36 / 35 | Trùng 100% |
| `mtp(1).wav` | 7.17 | 23.47 | +16.30 | 18 / 19 / 18 | Trùng 100% |
| `mtp(2).wav` | 7.34 | 24.58 | +17.24 | 23 / 27 / 23 | Trùng 100% |
| `mtp(3).wav` | 7.48 | 24.55 | +17.07 | 25 / 28 / 25 | Trùng 100% |
| **Trung bình / Tổng** | **7.19** | **24.29** | **+17.10** | **101 / 110 / 101** | **101/101 nốt** |
