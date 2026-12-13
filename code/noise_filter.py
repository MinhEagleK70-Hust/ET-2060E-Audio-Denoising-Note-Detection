import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN TỰ ĐỘNG THEO CẤU TRÚC THƯ MỤC CỦA BẠN
# Tín hiệu hệ thống/
# ├── code/           (chứa noise_generator.py và noise_filter.py)
# ├── sound_sample/   (chứa fur_elise.wav, mtp(1).wav, ...)
# └── result/         (chứa fur_elise_noise.wav và sẽ xuất fur_elise_filtered.wav)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_DIR = os.path.join(BASE_DIR, "sound_sample")
RESULT_DIR = os.path.join(BASE_DIR, "result")


# ==============================================================================
# HÀM 1: ĐỌC / GHI FILE WAV CHUẨN (GIỮ ĐÚNG QUY ƯỚC (fs, x) CỦA NHÓM)
# ==============================================================================
def load_audio_mono(filepath):
    """Đọc file .wav, chuyển sang Mono (1D float64) trong khoảng [-1, 1]."""
    fs, data = wavfile.read(filepath)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if np.issubdtype(data.dtype, np.integer):
        x = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        x = data.astype(np.float64)
    return fs, x


def save_audio_wav(filepath, fs, sig):
    """Xuất mảng float ra file .wav 16-bit PCM để nghe trực tiếp và làm đầu vào cho Khối nhận diện."""
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    peak = np.max(np.abs(sig))
    sig_scaled = sig / peak if peak > 1.0 else sig
    wavfile.write(filepath, fs, np.int16(sig_scaled * 32767))
    print(f"Đã xuất file sau lọc: {filepath}")


# ==============================================================================
# HÀM 2: THIẾT KẾ CẶP BỘ LỌC SỐ LTI GHÉP NỐI TIẾP H(z) = H_notch(z) * H_bp(z)
# Áp dụng:
#   - Tuần 2: Ghép nối tiếp hệ thống LTI (Cascade)
#   - Tuần 5-7: Bộ lọc chọn lọc tần số (Chắn dải Notch & Thông dải Bandpass)
#   - Tuần 10-12: Hàm truyền đạt H(z) hệ thống IIR (cực - không)
# ==============================================================================
def design_filters(fs, notch_freq=50.0, notch_q=30.0, lowcut=80.0, highcut=2500.0, bp_order=4):
    """
    Thiết kế 2 tầng lọc IIR:
      1. Bộ lọc khe (Notch) bậc 2 tại 50 Hz (Q = 30 -> khe cắt cực hẹp, không ảnh hưởng nốt nhạc).
      2. Bộ lọc thông dải (Bandpass Butterworth) bậc 4 giữ dải [80 Hz, 2500 Hz]:
         - Cắt nhiễu hạ tần < 80 Hz
         - Cắt sạch nhiễu rít 5000 Hz và nhiễu trắng AWGN > 2500 Hz
         - Vẫn giữ nguyên tần số cơ bản f0 và các họa âm chính của piano để Người B dùng FFT/HPS.
    """
    # Tầng 1: Bộ lọc Notch 50 Hz dạng hệ số (b, a) -> phương trình sai phân bậc 2 gọn đẹp cho báo cáo
    b_notch, a_notch = signal.iirnotch(w0=notch_freq, Q=notch_q, fs=fs)

    # Tầng 2: Bộ lọc Thông dải Butterworth dạng SOS (Second-Order Sections - ghép nối tiếp các khâu bậc 2)
    # Dùng output='sos' giúp tính toán ổn định số học hơn nhiều so với đa thức bậc cao (b, a)
    sos_bp = signal.butter(N=bp_order, Wn=[lowcut, highcut], btype="bandpass", fs=fs, output="sos")

    return b_notch, a_notch, sos_bp


# ==============================================================================
# HÀM 3: THỰC HIỆN LỌC TÍN HIỆU (ĐẦU VÀO/RA ĐỒNG BỘ CHO NGƯỜI C GHÉP MAIN)
# Áp dụng: Tuần 3-4 (Thực thi phương trình sai phân LTI)
# ==============================================================================
def apply_denoise_filter(fs, y_noisy, notch_freq=50.0, notch_q=30.0, lowcut=80.0, highcut=2500.0, bp_order=4):
    """
    Lọc tín hiệu nhiễu y[n] qua hệ thống nối tiếp Notch 50 Hz -> Bandpass [80, 2500] Hz.
    Dùng filtfilt / sosfiltfilt (lọc xuôi rồi lọc ngược - Zero-phase filtering):
      - Triệt tiêu hoàn toàn độ trễ nhóm và méo pha (mốc bắt đầu nốt không bị dịch thời gian)
      - Tăng gấp đôi độ dốc cắt nhiễu (giảm nhiễu 5000 Hz xuống hơn -50 dB)
      - Giúp đối chiếu từng mẫu với bản gốc sạch để tính SNR chính xác.
    """
    b_notch, a_notch, sos_bp = design_filters(fs, notch_freq, notch_q, lowcut, highcut, bp_order)

    # Bước 1: Qua tầng lọc khe (Notch 50 Hz)
    y_after_notch = signal.filtfilt(b_notch, a_notch, y_noisy)

    # Bước 2: Qua tầng lọc thông dải (Bandpass 80 - 2500 Hz)
    x_filtered = signal.sosfiltfilt(sos_bp, y_after_notch)

    return x_filtered, (b_notch, a_notch, sos_bp)


# ==============================================================================
# HÀM 4: IN PHƯƠNG TRÌNH SAI PHÂN, H(z) VÀ KIỂM TRA ỔN ĐỊNH BIBO
# Áp dụng: Tuần 3-4 (Phương trình sai phân) & Tuần 10-12 (Biến đổi Z, Cực - Không)
# ==============================================================================
def analyze_filter_math(b_notch, a_notch, sos_bp):
    print("\n" + "=" * 72)
    print("PHÂN TÍCH TOÁN HỌC HỆ THỐNG LỌC (DÙNG ĐỂ ĐƯA VÀO BÁO CÁO ET2060E)")
    print("=" * 72)

    # 1. Phương trình sai phân & H(z) của tầng Notch 50 Hz
    print("1) Tầng 1 - Bộ lọc Notch 50 Hz (IIR bậc 2):")
    print(f"   Phương trình sai phân:")
    print(f"   y[n] + ({a_notch[1]:.6f})y[n-1] + ({a_notch[2]:.6f})y[n-2]")
    print(f"       = ({b_notch[0]:.6f})x[n] + ({b_notch[1]:.6f})x[n-1] + ({b_notch[2]:.6f})x[n-2]")
    print(f"   Hàm truyền đạt H_notch(z) = ({b_notch[0]:.6f} + {b_notch[1]:.6f}z^-1 + {b_notch[2]:.6f}z^-2)")
    print(f"                             / (1 + {a_notch[1]:.6f}z^-1 + {a_notch[2]:.6f}z^-2)")

    # 2. Tìm toàn bộ điểm cực (poles) và điểm không (zeros) trên mặt phẳng z
    z_notch, p_notch, _ = signal.tf2zpk(b_notch, a_notch)
    z_bp, p_bp, _ = signal.sos2zpk(sos_bp)

    all_poles = np.concatenate([p_notch, p_bp])
    all_zeros = np.concatenate([z_notch, z_bp])
    max_pole_mag = np.max(np.abs(all_poles))

    # 3. Kiểm tra điều kiện nhân quả & ổn định BIBO (Tuần 10-12: mọi |p_i| < 1)
    print("\n2) Kiểm tra tính ổn định BIBO của bộ lọc cơ sở H(z) (bậc 10 = Notch bậc 2 + Bandpass bậc 8):")
    print(f"   - Số điểm cực (Notch + Bandpass): {len(all_poles)} | Số điểm không: {len(all_zeros)}")
    print(f"   - Mô-đun điểm cực lớn nhất max(|p_i|) = {max_pole_mag:.6f}")
    if max_pole_mag < 1.0:
        print("   => KẾT LUẬN: Toàn bộ điểm cực nằm TRONG vòng tròn đơn vị -> H(z) ỔN ĐỊNH BIBO!")
        print("      (Khi xử lý offline dùng lọc 2 chiều filtfilt/sosfiltfilt: phi nhân quả, pha 0, biên độ |H|^2)")
    else:
        print("   => CẢNH BÁO: Có điểm cực nằm ngoài/trên vòng tròn đơn vị -> KHÔNG ỔN ĐỊNH!")
    print("=" * 72 + "\n")

    return all_zeros, all_poles


# ==============================================================================
# HÀM 5: TÍNH CHỈ SỐ SNR TRƯỚC VÀ SAU LỌC (ĐÁNH GIÁ ĐỘ CẢI THIỆN ΔSNR)
# Áp dụng: Tuần 1 (Công suất tín hiệu) & Tuần 9 (SNR trong hệ thống thông tin)
# ==============================================================================
def compute_snr_db(x_clean, x_est):
    """
    Tính SNR (dB) so với tín hiệu gốc sạch x_clean.
    Có bước đồng bộ hệ số tỉ lệ biên độ (alpha) để loại sai số giả do file .wav bị scale khi lưu int16.
    """
    min_len = min(len(x_clean), len(x_est))
    ref = x_clean[:min_len]
    est = x_est[:min_len]

    # Tìm hệ số phóng đại tối ưu giữa tín hiệu đo và bản gốc sạch
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    est_aligned = est / (alpha + 1e-12)

    P_signal = np.mean(ref ** 2)
    P_error = np.mean((est_aligned - ref) ** 2)
    return 10.0 * np.log10(P_signal / (P_error + 1e-12))


# ==============================================================================
# HÀM 6: VẼ 2 BỘ ĐỒ THỊ (ĐẶC TÍNH BỘ LỌC & SO SÁNH TRƯỚC/SAU LỌC)
# Áp dụng: Tuần 5-7 (Đáp ứng biên độ |H(e^jw)|, đồ thị Bode) & Tuần 10-12 (zplane)
# ==============================================================================
def plot_filter_characteristics(fs, b_notch, a_notch, sos_bp, all_zeros, all_poles):
    """Hình 1: Đáp ứng biên độ (1 chiều & 2 chiều) và Giản đồ Cực - Không (có phóng to quanh z = 1)."""
    # Tính đáp ứng tần số của từng tầng rồi nhân lại (do ghép nối tiếp: H = H_notch * H_bp)
    freqs = np.linspace(1, 6000, 6000)
    _, h_notch = signal.freqz(b_notch, a_notch, worN=freqs, fs=fs)
    _, h_bp = signal.sosfreqz(sos_bp, worN=freqs, fs=fs)
    h_total = h_notch * h_bp
    mag_1pass_db = 20 * np.log10(np.maximum(np.abs(h_total), 1e-6))
    mag_2pass_db = 40 * np.log10(np.maximum(np.abs(h_total), 1e-6))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.suptitle(
        r"Đặc tính Toán học của Hệ thống Lọc số $H(z) = H_{\mathrm{notch}}(z)\cdot H_{\mathrm{bp}}(z)$",
        fontsize=13, fontweight="bold"
    )

    # Đồ thị 1: Đáp ứng biên độ 1 chiều và 2 chiều
    axes[0].plot(freqs, mag_1pass_db, color="tab:green", linewidth=1.6, label=r"$|H(e^{j\omega})|$ (lọc 1 chiều)")
    axes[0].plot(freqs, mag_2pass_db, color="#1B365D", linestyle="--", linewidth=1.3, label=r"$|H(e^{j\omega})|^2$ (lọc 2 chiều filtfilt)")
    axes[0].axhline(-3, color="gray", linestyle=":", linewidth=0.9, label="Ngưỡng −3 dB (1 chiều)")
    axes[0].axvline(50, color="tab:red", linestyle=":", linewidth=1.2, label="Khe cắt Notch 50 Hz")
    axes[0].axvline(5000, color="tab:orange", linestyle=":", linewidth=1.2, label="Nhiễu rít 5000 Hz")
    axes[0].set_xlim(0, 6000)
    axes[0].set_ylim(-65, 5)
    axes[0].set_title(r"Đáp ứng biên độ $|H(e^{j\omega})|$ và $|H(e^{j\omega})|^2$")
    axes[0].set_xlabel("Tần số f (Hz)")
    axes[0].set_ylabel("Độ lợi (dB)")
    axes[0].legend(loc="lower left", fontsize=8.2)
    axes[0].grid(True, alpha=0.3)

    # Khung phóng to khe cắt Notch 50 Hz và biên cắt 80 Hz
    ax_in0 = axes[0].inset_axes([0.52, 0.56, 0.44, 0.38])
    mask_low = freqs <= 150
    ax_in0.plot(freqs[mask_low], mag_1pass_db[mask_low], color="tab:green", linewidth=1.3)
    ax_in0.plot(freqs[mask_low], mag_2pass_db[mask_low], color="#1B365D", linestyle="--", linewidth=1.1)
    ax_in0.axvline(50, color="tab:red", linestyle=":", linewidth=1.0)
    ax_in0.axvline(80, color="gray", linestyle=":", linewidth=0.9)
    ax_in0.set_xlim(20, 150)
    ax_in0.set_ylim(-65, 3)
    ax_in0.set_title("Phóng to 20–150 Hz", fontsize=8)
    ax_in0.tick_params(labelsize=7.5)
    ax_in0.grid(True, alpha=0.3)

    # Đồ thị 2: Giản đồ Cực - Không trên mặt phẳng Z
    theta = np.linspace(0, 2 * np.pi, 400)
    axes[1].plot(np.cos(theta), np.sin(theta), "k--", linewidth=1.0, label="Vòng tròn đơn vị |z| = 1")
    axes[1].scatter(np.real(all_zeros), np.imag(all_zeros), marker="o", facecolors="none",
                    edgecolors="tab:blue", s=65, linewidths=1.5, label="Điểm không (Zeros)")
    axes[1].scatter(np.real(all_poles), np.imag(all_poles), marker="x", color="tab:red",
                    s=65, linewidths=1.5, label="Điểm cực (Poles)")
    axes[1].axhline(0, color="gray", linewidth=0.6)
    axes[1].axvline(0, color="gray", linewidth=0.6)
    axes[1].set_aspect("equal", "box")
    axes[1].set_xlim(-1.2, 1.2)
    axes[1].set_ylim(-1.2, 1.2)
    axes[1].set_title("Giản đồ Cực – Không trên mặt phẳng Z (Kiểm tra ổn định)")
    axes[1].set_xlabel(r"Phần thực $\mathrm{Re}\{z\}$")
    axes[1].set_ylabel(r"Phần ảo $\mathrm{Im}\{z\}$")
    axes[1].legend(loc="upper left", fontsize=8.2)
    axes[1].grid(True, alpha=0.3)

    # Khung phóng to quanh điểm z = 1 để thấy rõ cực Notch nằm trong vòng tròn đơn vị
    ax_in1 = axes[1].inset_axes([0.12, 0.12, 0.44, 0.38])
    theta_zoom = np.linspace(-0.02, 0.02, 200)
    ax_in1.plot(np.cos(theta_zoom), np.sin(theta_zoom), "k--", linewidth=1.0)
    ax_in1.scatter(np.real(all_zeros), np.imag(all_zeros), marker="o", facecolors="none",
                   edgecolors="tab:blue", s=45, linewidths=1.3)
    ax_in1.scatter(np.real(all_poles), np.imag(all_poles), marker="x", color="tab:red",
                   s=55, linewidths=1.4)
    ax_in1.set_xlim(0.992, 1.001)
    ax_in1.set_ylim(-0.014, 0.014)
    ax_in1.set_title("Phóng to quanh z = 1", fontsize=8)
    ax_in1.tick_params(labelsize=7)
    ax_in1.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_before_vs_after(fs, y_noisy, x_filtered, title_suffix=""):
    """Hình 2: So sánh Tín hiệu & Phổ FFT trước khi lọc vs. sau khi lọc."""
    N = len(y_noisy)
    t = np.arange(N) / fs
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    Y_mag = np.abs(np.fft.rfft(y_noisy)) / N
    F_mag = np.abs(np.fft.rfft(x_filtered)) / N
    if N % 2 == 0:
        Y_mag[1:-1] *= 2.0
        F_mag[1:-1] *= 2.0
    else:
        Y_mag[1:] *= 2.0
        F_mag[1:] *= 2.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    fig.suptitle(f"Hiệu quả Bộ lọc số LTI: Trước khi lọc vs. Sau khi lọc {title_suffix}", fontsize=13, fontweight="bold")

    # 1. Miền thời gian - Trước lọc
    axes[0, 0].plot(t, y_noisy, color="tab:red", linewidth=0.6)
    axes[0, 0].set_title("Miền thời gian: Trước lọc y[n] (Có nhiễu)")
    axes[0, 0].set_xlabel("Thời gian t (s)")
    axes[0, 0].set_ylabel("Biên độ")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Miền thời gian - Sau lọc
    axes[0, 1].plot(t, x_filtered, color="tab:green", linewidth=0.6)
    axes[0, 1].set_title("Miền thời gian: Sau lọc x̂[n] (Đã khử nhiễu)")
    axes[0, 1].set_xlabel("Thời gian t (s)")
    axes[0, 1].set_ylabel("Biên độ")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Miền tần số - Trước lọc
    axes[1, 0].plot(freqs, Y_mag, color="tab:red", linewidth=0.8)
    axes[1, 0].set_xlim(0, 6000)
    axes[1, 0].set_title("Phổ FFT trước lọc |Y(f)| (Còn gai 50Hz & 5000Hz)")
    axes[1, 0].set_xlabel("Tần số f (Hz)")
    axes[1, 0].set_ylabel("Biên độ phổ")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Miền tần số - Sau lọc
    axes[1, 1].plot(freqs, F_mag, color="tab:green", linewidth=0.8)
    axes[1, 1].set_xlim(0, 6000)
    axes[1, 1].set_title("Phổ FFT sau lọc |X̂(f)| (Gai nhiễu đã bị triệt tiêu)")
    axes[1, 1].set_xlabel("Tần số f (Hz)")
    axes[1, 1].set_ylabel("Biên độ phổ")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# CHƯƠNG TRÌNH CHÍNH: CHẠY LỌC TRÊN FILE ĐÃ CÓ TRONG THƯ MỤC CỦA BẠN
# ==============================================================================
if __name__ == "__main__":
    # Khớp chính xác tên file trong ảnh thư mục bạn vừa chụp
    CLEAN_PATH = os.path.join(SAMPLE_DIR, "fur_elise.wav")
    NOISY_PATH = os.path.join(RESULT_DIR, "fur_elise_noise.wav")
    FILTERED_PATH = os.path.join(RESULT_DIR, "fur_elise_filtered.wav")

    # 1. Đọc file nhiễu đầu vào
    fs, y_noisy = load_audio_mono(NOISY_PATH)
    print(f"Đã đọc file nhiễu: {NOISY_PATH} (fs = {fs} Hz, dài {len(y_noisy)/fs:.2f}s)")

    # 2. Chạy lọc nhiễu (Notch 50 Hz + Bandpass 80 - 2500 Hz)
    x_filtered, (b_notch, a_notch, sos_bp) = apply_denoise_filter(
        fs=fs,
        y_noisy=y_noisy,
        notch_freq=50.0,
        notch_q=30.0,
        lowcut=80.0,
        highcut=2500.0,
        bp_order=4
    )

    # 3. Xuất file .wav sau lọc vào thư mục result/
    save_audio_wav(FILTERED_PATH, fs, x_filtered)

    # 4. In phương trình sai phân, H(z) và kiểm tra điều kiện ổn định BIBO
    all_zeros, all_poles = analyze_filter_math(b_notch, a_notch, sos_bp)

    # 5. Nếu có file gốc sạch trong sound_sample/, tính độ cải thiện SNR (dB)
    snr_info = ""
    if os.path.exists(CLEAN_PATH):
        _, x_clean = load_audio_mono(CLEAN_PATH)
        snr_in = compute_snr_db(x_clean, y_noisy)
        snr_out = compute_snr_db(x_clean, x_filtered)
        snr_gain = snr_out - snr_in
        print(f"SNR trước lọc : {snr_in:+.2f} dB")
        print(f"SNR sau lọc   : {snr_out:+.2f} dB")
        print(f"Độ cải thiện  : {snr_gain:+.2f} dB")
        snr_info = f"(SNR: {snr_in:.2f} dB → {snr_out:.2f} dB, cải thiện {snr_gain:+.2f} dB)"

    # 6. Vẽ 2 bộ đồ thị kiểm chứng & chèn vào báo cáo
    plot_filter_characteristics(fs, b_notch, a_notch, sos_bp, all_zeros, all_poles)
    plot_before_vs_after(fs, y_noisy, x_filtered, title_suffix=snr_info)