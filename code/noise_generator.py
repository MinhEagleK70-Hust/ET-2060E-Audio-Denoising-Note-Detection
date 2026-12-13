from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# ==============================================================================
# HÀM 1: ĐỌC FILE WAV VÀ CHUẨN HÓA TÍN HIỆU RỜI RẠC x[n]
# Áp dụng: Chương 1 (Phép nhân biên độ với hằng số) & Lấy mẫu (t = n*Ts)
# ==============================================================================
def load_audio_mono(filepath):
    """
    Đọc file .wav, chuyển về tín hiệu 1 chiều (Mono) và chuẩn hóa biên độ về [-1, 1].
    Đầu ra:
        fs : tần số lấy mẫu (Hz), thường là 44100 Hz
        x  : mảng 1 chiều float64 biểu diễn dãy tín hiệu rời rạc x[n]
    """
    fs, data = wavfile.read(filepath)

    # Nếu file là Stereo (2 kênh trái/phải), lấy trung bình để gộp thành dãy 1D x[n]
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    # Chuyển từ kiểu số nguyên (int16/int32) sang số thực để tránh tràn số khi cộng nhiễu
    if np.issubdtype(data.dtype, np.integer):
        max_int = np.iinfo(data.dtype).max
        x = data.astype(np.float64) / max_int
    else:
        x = data.astype(np.float64)

    # Chuẩn hóa biên độ (Chương 1 - Phép nhân tín hiệu với hằng số a = 1/max|x[n]|)
    # Giúp mọi file nhạc đều có đỉnh biên độ bằng 1.0 để dễ so sánh giữa các mẫu
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak

    return fs, x


# ==============================================================================
# HÀM 2: CỘNG NHIỄU CÓ KIỂM SOÁT THEO MÔ HÌNH y[n] = x[n] + n[n]
# Áp dụng:
#   - Chương 1: Tín hiệu hình sin rời rạc, Công suất tín hiệu, Phép cộng biên độ
#   - Tuần 9 (Hệ thống thông tin): Nhiễu trắng Gauss (AWGN) & Tỉ số SNR (dB)
# ==============================================================================
def add_controlled_noise(fs, x_clean, snr_awgn_db=10.0, amp_50hz=0.25, amp_5000hz=0.15, seed=42):
    """
    Tạo tín hiệu nhiễu y[n] = x[n] + n_50Hz[n] + n_5000Hz[n] + n_AWGN[n].
    Tham số:
        snr_awgn_db : mức SNR mong muốn (dB) cho thành phần nhiễu trắng Gauss (vd: 20, 10, 5, 0)
        amp_50hz    : biên độ nhiễu ù điện lưới 50 Hz
        amp_5000hz  : biên độ nhiễu rít cao tần 5000 Hz (dễ nghe rõ trên loa laptop khi demo)
        seed        : cố định hạt giống ngẫu nhiên để 3 thành viên chạy ra cùng 1 file nhiễu
    """
    N = len(x_clean)

    # --- Bước 2.1: Tạo trục chỉ số mẫu n và trục thời gian rời rạc t = n / fs ---
    # Áp dụng Định lý lấy mẫu: mỗi mẫu cách nhau chu kỳ lấy mẫu Ts = 1 / fs
    n = np.arange(N)
    t = n / fs

    # --- Bước 2.2: Tạo nhiễu hình sin đơn tần (Chương 1 - Tín hiệu hình sin) ---
    # Công thức rời rạc: A * sin(2*pi*f0*n/fs) = A * sin(omega_0 * n)
    # Kiểm tra Nyquist: f0 = 50 Hz và 5000 Hz đều << fs/2 = 22050 Hz -> không bị chồng phổ
    n_50hz = amp_50hz * np.sin(2 * np.pi * 50 * t)
    n_5000hz = amp_5000hz * np.sin(2 * np.pi * 5000 * t)

    # --- Bước 2.3: Tạo nhiễu trắng Gauss AWGN đúng mức SNR (Chương 1 + Tuần 9) ---
    # Tính công suất trung bình của tín hiệu gốc: P_x = (1/N) * sum(|x[n]|^2)
    P_signal = np.mean(x_clean ** 2)

    # Từ công thức SNR_dB = 10 * log10(P_x / P_n) => P_n = P_x / 10^(SNR_dB / 10)
    snr_linear = 10 ** (snr_awgn_db / 10.0)
    P_awgn_target = P_signal / snr_linear

    # Sinh quá trình ngẫu nhiên phân phối chuẩn N(0, 1) (trung bình bằng 0)
    rng = np.random.default_rng(seed)
    raw_gaussian = rng.normal(loc=0.0, scale=1.0, size=N)

    # Nhân hằng số để công suất thực tế của nhiễu trắng khớp chính xác P_awgn_target
    n_awgn = raw_gaussian * np.sqrt(P_awgn_target / np.mean(raw_gaussian ** 2))

    # --- Bước 2.4: Tổng hợp tín hiệu có nhiễu (Chương 1 - Phép cộng biên độ) ---
    # Mô hình kênh truyền: y[n] = x[n] + n_total[n]
    n_total = n_50hz + n_5000hz + n_awgn
    y_noisy = x_clean + n_total

    # Tính SNR tổng thực tế (gồm cả 50Hz + 5000Hz + AWGN) để ghi vào bảng số liệu báo cáo
    P_noise_total = np.mean(n_total ** 2)
    snr_total_db = 10 * np.log10(P_signal / P_noise_total)

    return y_noisy, n_total, snr_total_db


# ==============================================================================
# HÀM 3: XUẤT FILE WAV ĐỂ NGHE TRỰC TIẾP KHI DEMO
# ==============================================================================
def save_audio_wav(filepath, fs, signal):
    """
    Xuất mảng float ra file .wav chuẩn PCM 16-bit (nghe được trên mọi trình phát Windows/PowerPoint).
    """
    # Nếu cộng nhiễu làm biên độ vượt quá [-1, 1], thu nhỏ đều toàn bộ tín hiệu
    # (Nhân cùng một hằng số -> giữ nguyên tỉ số SNR, tránh bị xén ngọn gây méo phi tuyến)
    peak = np.max(np.abs(signal))
    if peak > 1.0:
        signal_scaled = signal / peak
    else:
        signal_scaled = signal

    # Tự động tạo thư mục đầu ra nếu chưa tồn tại
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    # Đổi sang int16 (dải giá trị -32768 đến 32767) rồi lưu file
    signal_int16 = np.int16(signal_scaled * 32767)
    wavfile.write(filepath, fs, signal_int16)
    print(f"Đã xuất file thành công: {filepath}")


# ==============================================================================
# HÀM 4: VẼ ĐỒ THỊ MIỀN THỜI GIAN & MIỀN TẦN SỐ (FFT) ĐỂ KIỂM CHỨNG
# Áp dụng: Chương Biến đổi Fourier (Tính tuyến tính & Phổ biên độ |X(e^jw)|)
# ==============================================================================
def plot_clean_vs_noisy(fs, x_clean, y_noisy, title_suffix=""):
    N = len(x_clean)
    t = np.arange(N) / fs

    # Tính biến đổi Fourier rời rạc nhanh (FFT) một phía cho tín hiệu thực
    # Nhân hệ số 2 cho các tần số dương (trừ DC và Nyquist) để biên độ đỉnh sin khớp đúng A
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    X_mag = np.abs(np.fft.rfft(x_clean)) / N
    Y_mag = np.abs(np.fft.rfft(y_noisy)) / N
    if N % 2 == 0:
        X_mag[1:-1] *= 2.0
        Y_mag[1:-1] *= 2.0
    else:
        X_mag[1:] *= 2.0
        Y_mag[1:] *= 2.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    fig.suptitle(f"So sánh Tín hiệu Gốc và Tín hiệu Nhiễu {title_suffix}", fontsize=13, fontweight="bold")

    # 1. Miền thời gian - Tín hiệu gốc x[n]
    axes[0, 0].plot(t, x_clean, color="tab:blue", linewidth=0.6)
    axes[0, 0].set_title("Miền thời gian: Tín hiệu gốc sạch x[n]")
    axes[0, 0].set_xlabel("Thời gian t (s)")
    axes[0, 0].set_ylabel("Biên độ")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Miền thời gian - Tín hiệu có nhiễu y[n]
    axes[0, 1].plot(t, y_noisy, color="tab:red", linewidth=0.6)
    axes[0, 1].set_title("Miền thời gian: Tín hiệu có nhiễu y[n] = x[n] + n[n]")
    axes[0, 1].set_xlabel("Thời gian t (s)")
    axes[0, 1].set_ylabel("Biên độ")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Miền tần số - Phổ biên độ |X(f)| (zoom 0 - 6000 Hz)
    axes[1, 0].plot(freqs, X_mag, color="tab:blue", linewidth=0.8)
    axes[1, 0].set_xlim(0, 6000)
    axes[1, 0].set_title("Miền tần số (FFT): Phổ biên độ gốc |X(f)|")
    axes[1, 0].set_xlabel("Tần số f (Hz)")
    axes[1, 0].set_ylabel("Biên độ phổ")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Miền tần số - Phổ biên độ |Y(f)| (thấy rõ gai 50 Hz, 5000 Hz và nền AWGN)
    axes[1, 1].plot(freqs, Y_mag, color="tab:red", linewidth=0.8)
    axes[1, 1].set_xlim(0, 6000)
    axes[1, 1].set_title("Miền tần số (FFT): Phổ nhiễu |Y(f)| (gai 50Hz, 5000Hz + AWGN)")
    axes[1, 1].set_xlabel("Tần số f (Hz)")
    axes[1, 1].set_ylabel("Biên độ phổ")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# CHƯƠNG TRÌNH CHÍNH: CHẠY THỬ TRÊN 1 FILE WAV CỦA NHÓM
# ==============================================================================
if __name__ == "__main__":
    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parent.parent
    # Đổi tên file .wav nằm trong thư mục sound_sample
    INPUT_FILE = BASE_DIR / "sound_sample" / "fur_elise.wav"
    OUTPUT_NOISY_FILE = BASE_DIR / "result" / "fur_elise_noise.wav"

    # 1. Đọc tín hiệu gốc sạch x[n]
    fs, x_clean = load_audio_mono(INPUT_FILE)
    print(f"Đã đọc '{INPUT_FILE.name}' | Tần số lấy mẫu fs = {fs} Hz | Độ dài = {len(x_clean)/fs:.2f} giây")

    # 2. Cộng nhiễu (thử thay đổi snr_awgn_db = 20, 10, 5, 0 để tạo nhiều kịch bản test)
    y_noisy, n_total, snr_total_db = add_controlled_noise(
        fs=fs,
        x_clean=x_clean,
        snr_awgn_db=15.0,   # Mức nhiễu trắng AWGN (15 dB)
        amp_50hz=0.10,      # Biên độ nhiễu ù điện lưới 50 Hz
        amp_5000hz=0.05     # Biên độ nhiễu rít cao tần 5000 Hz
    )
    print(f"SNR tổng thực tế sau khi cộng cả 3 loại nhiễu: {snr_total_db:.2f} dB")

    # 3. Xuất file .wav có nhiễu để bấm nghe thử
    save_audio_wav(OUTPUT_NOISY_FILE, fs, y_noisy)

    # 4. Vẽ đồ thị đối chiếu miền thời gian và miền tần số
    plot_clean_vs_noisy(fs, x_clean, y_noisy, title_suffix=f"({INPUT_FILE.name}, SNR tổng = {snr_total_db:.2f} dB)")