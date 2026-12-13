import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN TỰ ĐỘNG THEO THƯ MỤC DỰ ÁN CỦA BẠN
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_DIR = os.path.join(BASE_DIR, "sound_sample")
RESULT_DIR = os.path.join(BASE_DIR, "result")

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# ==============================================================================
# HÀM 1: ĐỌC FILE WAV CHUẨN HÓA (ĐỒNG BỘ QUY ƯỚC (fs, x) VỚI 2 FILE TRƯỚC)
# ==============================================================================
def load_audio_mono(filepath):
    """Đọc file .wav, chuyển sang Mono (1D float64) và chuẩn hóa biên độ về [-1, 1]."""
    fs, data = wavfile.read(filepath)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if np.issubdtype(data.dtype, np.integer):
        x = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        x = data.astype(np.float64)

    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak
    return fs, x


# ==============================================================================
# HÀM 2: TÁCH KHUNG TỪNG NỐT NHẠC (ONSET DETECTION THEO NĂNG LƯỢNG NGẮN HẠN)
# Áp dụng:
#   - Tuần 1: Năng lượng tín hiệu E = sum(|x[n]|^2) trên cửa sổ trượt
#   - Tuần 3-4: Phép chập rời rạc (bộ lọc trung bình trượt FIR làm mượt đường bao)
# ==============================================================================
def segment_notes(fs, x, frame_ms=25, hop_ms=10, min_note_gap_ms=120,
                  energy_thresh_ratio=0.06, onset_prominence=0.15):
    """
    Tự động tìm mốc bắt đầu (onset) và kết thúc của từng nốt nhạc trong đoạn âm thanh.
    Lý do dùng tốc độ tăng năng lượng thay vì chỉ cắt ngưỡng về 0:
      Với piano (như Für Elise), tiếng nốt trước ngân chồng sang nốt sau nên năng lượng
      không tụt về 0; nhưng mỗi khi búa gõ phím mới, năng lượng luôn nhảy vọt đột ngột.

    Tham số tinh chỉnh nếu cần:
      - min_note_gap_ms     : khoảng cách tối thiểu giữa 2 nốt liên tiếp (ms)
      - energy_thresh_ratio : ngưỡng năng lượng tối thiểu để bỏ qua nhiễu nền đoạn lặng
      - onset_prominence    : độ nhọn tối thiểu của cú nhảy năng lượng để tính là 1 nốt mới
    """
    frame_len = int(fs * frame_ms / 1000)   # Độ dài mỗi cửa sổ phân tích (~1102 mẫu ở 44.1 kHz)
    hop_len = int(fs * hop_ms / 1000)       # Bước trượt giữa 2 cửa sổ liên tiếp (~441 mẫu)

    if len(x) < frame_len:
        return [], np.array([]), np.array([]), np.array([])

    n_frames = 1 + (len(x) - frame_len) // hop_len
    win = np.hanning(frame_len)             # Cửa sổ Hann giúp giảm méo biên khung

    # --- Bước 2.1: Tính năng lượng ngắn hạn E[m] = sum(|x[n] * w[n]|^2) (Tuần 1) ---
    energy = np.zeros(n_frames)
    for m in range(n_frames):
        s = m * hop_len
        frame = x[s : s + frame_len] * win
        energy[m] = np.sum(frame ** 2)

    # --- Bước 2.2: Làm mượt đường bao bằng phép chập LTI (Tuần 3-4) ---
    # Bộ lọc trung bình trượt FIR bậc 2 có đáp ứng xung h[m] = [1/3, 1/3, 1/3]
    h_ma = np.ones(3) / 3.0
    energy_smooth = np.convolve(energy, h_ma, mode="same")

    # Đổi sang biên độ hiệu dụng RMS và chuẩn hóa về [0, 1]
    rms = np.sqrt(energy_smooth / frame_len)
    rms_norm = rms / (np.max(rms) + 1e-12)

    # --- Bước 2.3: Tính hàm phát hiện Onset (đạo hàm dương của đường bao nén log) ---
    # Nén bằng log(1 + 20*rms) giúp các nốt đánh nhẹ vẫn có bước nhảy rõ mà không phóng đại nhiễu nền
    log_env = np.log1p(20.0 * rms_norm)
    novelty = np.maximum(0.0, np.diff(log_env, prepend=log_env[0]))
    novelty_norm = novelty / (np.max(novelty) + 1e-12)

    # Tìm các đỉnh nhảy vọt năng lượng (mốc gõ phím piano)
    min_dist_frames = max(1, int(min_note_gap_ms / hop_ms))
    peaks, _ = signal.find_peaks(
        novelty_norm,
        height=onset_prominence,
        prominence=onset_prominence * 0.5,
        distance=min_dist_frames
    )

    # Lọc bỏ đỉnh giả rơi vào vùng im lặng / nhiễu nền yếu
    valid_onsets = []
    for p in peaks:
        lookahead = rms_norm[p : min(n_frames, p + 5)]
        if np.max(lookahead) >= energy_thresh_ratio:
            valid_onsets.append(p * hop_len)

    # --- Bước 2.4: Ghép thành danh sách khoảng [start_sample, end_sample] cho từng nốt ---
    segments = []
    for i, start in enumerate(valid_onsets):
        if i + 1 < len(valid_onsets):
            end = valid_onsets[i + 1]
        else:
            # Với nốt cuối cùng: lấy tối đa 1.0s hoặc cắt khi năng lượng tắt hẳn
            end = min(len(x), start + int(1.0 * fs))
            start_f = start // hop_len
            end_f = min(n_frames, end // hop_len)
            below = np.where(rms_norm[start_f + 3 : end_f] < energy_thresh_ratio * 0.5)[0]
            if len(below) > 0:
                end = (start_f + 3 + below[0]) * hop_len
        segments.append((start, end))

    t_frames = (np.arange(n_frames) * hop_len) / fs
    return segments, t_frames, rms_norm, novelty_norm


# ==============================================================================
# HÀM 3: ƯỚC LƯỢNG TẦN SỐ CƠ BẢN f0 BẰNG FFT + HPS (HARMONIC PRODUCT SPECTRUM)
# Áp dụng: Tuần 5-7 (Biến đổi Fourier FFT, Cửa sổ hóa & Thành phần hài bậc k)
# ==============================================================================
def estimate_f0_hps(fs, note_seg, fmin=85.0, fmax=1200.0, n_fft=65536, num_harmonics=3):
    """
    Tính phổ biên độ FFT của 1 khung nốt và áp dụng HPS để tìm đúng tần số cơ bản f0,
    tránh lỗi phổ biến trên nhạc cụ thật (họa âm 2f0 có biên độ lớn hơn f0).
    """
    # Bỏ qua 15 ms đầu tiên (lúc búa mới gõ phím có nhiều tạp âm gõ, phổ chưa ổn định)
    skip = int(0.015 * fs)
    if len(note_seg) > skip + int(0.05 * fs):
        seg = note_seg[skip:]
    else:
        seg = note_seg

    # Chỉ phân tích tối đa 300 ms đầu của nốt (đủ ổn định và tránh dính đuôi nốt sau)
    max_len = int(0.30 * fs)
    if len(seg) > max_len:
        seg = seg[:max_len]

    # Khử thành phần một chiều DC và nhân cửa sổ Hann (giảm rò rỉ phổ - spectral leakage)
    seg = seg - np.mean(seg)
    win = np.hanning(len(seg))

    # Biến đổi Fourier nhanh (FFT) có đệm số 0 (zero-padding) lên 65536 điểm -> df ≈ 0.67 Hz
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    spec_norm = spec / (np.max(spec) + 1e-12)

    # --- Kỹ thuật HPS (Harmonic Product Spectrum) ---
    # Nén trục tần số theo hệ số h = 2, 3 rồi nhân chồng lên phổ gốc:
    # Các đỉnh họa âm 2f0, 3f0 sẽ dồn thẳng về đúng vị trí tần số cơ bản f0.
    # Cộng sàn nhỏ (0.05) giúp các nốt cao (hài bậc 3 đã bị bộ lọc 2500Hz làm yếu) không bị nhân về 0.
    hps = spec_norm.copy()
    for h in range(2, num_harmonics + 1):
        decimated = spec_norm[::h]
        hps[:len(decimated)] *= (decimated + 0.05)
        hps[len(decimated):] = 0.0

    # Giới hạn vùng tìm kiếm trong dải cao độ hợp lý của giai điệu piano [85 Hz, 1200 Hz]
    df = fs / n_fft
    min_bin = int(fmin / df)
    max_bin = min(int(fmax / df), len(hps) - 1)

    # Ràng buộc vật lý: đỉnh f0 thật phải có năng lượng đáng kể ngay trên phổ FFT gốc (>= 10% đỉnh lớn nhất)
    # giúp loại bỏ hoàn toàn lỗi nhận nhầm hạ âm giả (f0/2 hoặc f0/3).
    band_spec = spec_norm[min_bin : max_bin + 1]
    band_hps = hps[min_bin : max_bin + 1].copy()
    band_hps[band_spec < 0.10] = 0.0

    if np.max(band_hps) > 0:
        peak_bin = min_bin + int(np.argmax(band_hps))
    else:
        peak_bin = min_bin + int(np.argmax(band_spec))

    f0 = freqs[peak_bin]
    return f0, freqs, spec_norm, hps


# ==============================================================================
# HÀM 4: ÁNH XẠ TẦN SỐ f0 (Hz) SANG TÊN NỐT NHẠC CHUẨN (A4 = 440 Hz)
# ==============================================================================
def freq_to_note_name(f0):
    """
    Quy đổi tần số f0 (Hz) sang tên nốt nhạc chuẩn quốc tế (vd: E5, D#5, A4)
    và tính sai số độ lệch cao độ (cents; 1 bán cung = 100 cents).
    """
    if f0 <= 0:
        return "N/A", 0.0

    midi = int(np.round(12.0 * np.log2(f0 / 440.0) + 69.0))
    note_name = f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"
    exact_freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    cents_err = 1200.0 * np.log2(f0 / exact_freq)
    return note_name, cents_err


# ==============================================================================
# HÀM 5: PIPELINE HOÀN CHỈNH (NGƯỜI C GỌI TRỰC TIẾP HÀM NÀY TRONG main.py)
# ==============================================================================
def detect_notes(fs, x, **seg_kwargs):
    """
    Nhận cặp chuẩn (fs, x) -> trả về danh sách các nốt nhận diện được kèm mốc thời gian & tần số f0.
    """
    segments, t_frames, rms_norm, novelty_norm = segment_notes(fs, x, **seg_kwargs)
    results = []
    first_note_debug = None

    for idx, (start, end) in enumerate(segments):
        f0, freqs, spec_norm, hps = estimate_f0_hps(fs, x[start:end])
        note_name, cents_err = freq_to_note_name(f0)
        results.append({
            "index": idx + 1,
            "start_s": start / fs,
            "end_s": end / fs,
            "f0_hz": f0,
            "note": note_name,
            "cents_err": cents_err
        })
        if idx == 0:
            first_note_debug = (freqs, spec_norm, hps, f0, note_name)

    return results, (t_frames, rms_norm, novelty_norm), first_note_debug


# ==============================================================================
# HÀM 6: IN BẢNG KẾT QUẢ & VẼ ĐỒ THỊ KIỂM CHỨNG ĐƯA VÀO BÁO CÁO
# ==============================================================================
def print_note_report(label, results):
    print("\n" + "=" * 72)
    print(f"KẾT QUẢ NHẬN DIỆN NỐT: {label} (Tổng số nốt tách được: {len(results)})")
    print("=" * 72)
    print(f"{'STT':<5} | {'Bắt đầu (s)':<12} | {'Kết thúc (s)':<12} | {'f0 (Hz)':<10} | {'Nốt':<6} | {'Sai số (cent)'}")
    print("-" * 72)
    for r in results:
        print(f"{r['index']:<5} | {r['start_s']:<12.2f} | {r['end_s']:<12.2f} | "
              f"{r['f0_hz']:<10.2f} | {r['note']:<6} | {r['cents_err']:+6.1f}")
    seq = " - ".join([r["note"] for r in results])
    print("-" * 72)
    print(f"Chuỗi nốt: {seq}")
    print("=" * 72)


def plot_detection_results(fs, x, results, env_debug, spec_debug, title_label=""):
    t = np.arange(len(x)) / fs
    t_frames, rms_norm, novelty_norm = env_debug

    # --- Hình 1: Tách nốt trên miền thời gian & Đường bao năng lượng ---
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    fig.suptitle(f"Tách khung & Nhận diện nốt nhạc — {title_label}", fontsize=13, fontweight="bold")

    # Đồ thị trên: Dạng sóng + vạch cắt nốt + tên nốt (đẩy nhãn lên trên sóng cho dễ đọc)
    axes[0].plot(t, x, color="tab:blue", linewidth=0.5, alpha=0.8)
    for r in results:
        axes[0].axvline(r["start_s"], color="tab:red", linestyle="--", linewidth=0.85, alpha=0.7)
        axes[0].text(r["start_s"] + 0.03, 1.04, r["note"], color="darkred",
                     fontsize=8.2, fontweight="bold", rotation=90, va="bottom")
    axes[0].set_title(f"Dạng sóng & Vạch tách nốt ({len(results)} nốt nhận diện)")
    axes[0].set_ylabel("Biên độ")
    axes[0].set_ylim(-1.05, 1.38)
    axes[0].grid(True, alpha=0.3)

    # Đồ thị dưới: Đường bao RMS và hàm Onset
    axes[1].plot(t_frames, rms_norm, color="tab:green", linewidth=1.2, label="Đường bao năng lượng RMS chuẩn hóa")
    axes[1].plot(t_frames, novelty_norm, color="tab:orange", linewidth=1.0, alpha=0.85, label="Hàm nhảy năng lượng (Onset)")
    for r in results:
        axes[1].axvline(r["start_s"], color="tab:red", linestyle=":", linewidth=0.9, alpha=0.7)
    axes[1].set_title("Đường bao năng lượng ngắn hạn & Phát hiện điểm bắt đầu nốt")
    axes[1].set_xlabel("Thời gian t (s)")
    axes[1].set_ylabel("Giá trị chuẩn hóa")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # --- Hình 2: Minh họa FFT vs. HPS cho nốt đầu tiên (đưa vào slide giải thích lý thuyết) ---
    if spec_debug is not None:
        freqs, spec_norm, hps, f0, note_name = spec_debug
        # Chuẩn hóa HPS trong đúng vùng tìm kiếm [85, 1200] Hz để tránh nhiễu hạ tần làm méo tỉ lệ hình
        mask_band = (freqs >= 85.0) & (freqs <= 1200.0) & (spec_norm >= 0.10)
        hps_plot = np.where(mask_band, hps, 0.0)
        hps_norm = hps_plot / (np.max(hps_plot) + 1e-12)

        fig2, axes2 = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
        fig2.suptitle(f"Minh họa nhận diện nốt đầu tiên: {note_name} (f0 = {f0:.2f} Hz) — {title_label}",
                      fontsize=12, fontweight="bold")

        axes2[0].plot(freqs, spec_norm, color="tab:blue", linewidth=1.0)
        axes2[0].axvline(f0, color="tab:red", linestyle="--", label=f"f0 = {f0:.2f} Hz ({note_name})")
        axes2[0].axvline(2 * f0, color="gray", linestyle=":", label=f"Họa âm bậc 2: 2f0 = {2*f0:.2f} Hz")
        axes2[0].set_xlim(0, 2500)
        axes2[0].set_title("Phổ biên độ FFT gốc |X(f)| (có cả f0 và các họa âm bậc cao)")
        axes2[0].set_ylabel("Biên độ chuẩn hóa")
        axes2[0].legend(loc="upper right", fontsize=9)
        axes2[0].grid(True, alpha=0.3)

        axes2[1].plot(freqs, hps_norm, color="tab:purple", linewidth=1.2)
        axes2[1].axvline(f0, color="tab:red", linestyle="--", label=f"Đỉnh HPS tại f0 = {f0:.2f} Hz")
        axes2[1].set_xlim(0, 2500)
        axes2[1].set_title("Phổ tích họa âm HPS (triệt họa âm, chỉ giữ đỉnh sắc nét tại f0)")
        axes2[1].set_xlabel("Tần số f (Hz)")
        axes2[1].set_ylabel("HPS chuẩn hóa")
        axes2[1].legend(loc="upper right", fontsize=9)
        axes2[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

def export_note_clips(fs, x, results, output_dir, fade_ms=8):
    """Xuất từng nốt đã tách thành file .wav riêng lẻ đặt tên theo thứ tự và tên nốt."""
    os.makedirs(output_dir, exist_ok=True)
    fade_len = int(fs * fade_ms / 1000)

    for r in results:
        start = int(r["start_s"] * fs)
        end = int(r["end_s"] * fs)
        clip = x[start:end].copy()
        if len(clip) == 0:
            continue

        # Làm mượt 8 ms ở hai đầu mép cắt để tránh tiếng "tách" khi bật nghe lẻ
        if len(clip) > 2 * fade_len and fade_len > 0:
            clip[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
            clip[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

        # Chuẩn hóa biên độ từng clip về [-1, 1] để các nốt đánh nhỏ vẫn nghe rõ
        peak = np.max(np.abs(clip))
        if peak > 0:
            clip = clip / peak

        # Đặt tên kèm số thứ tự (01_E4.wav, 02_D#4.wav...) để không bị ghi đè nốt trùng
        filename = f"{r['index']:02d}_{r['note']}.wav"
        wavfile.write(os.path.join(output_dir, filename), fs, np.int16(clip * 32767))

    print(f"Đã xuất {len(results)} file nốt riêng lẻ vào: {output_dir}")
# ==============================================================================
# CHƯƠNG TRÌNH CHÍNH: SO SÁNH GỐC SẠCH vs. NHIỄU (CHƯA LỌC) vs. ĐÃ LỌC
# ==============================================================================
if __name__ == "__main__":
    # Đổi tên gốc ở đây để test sang các mẫu khác: "mtp(1)", "mtp(2)", "mtp(3)"
    BASE_NAME = "fur_elise"

    files_to_test = [
        ("GỐC SẠCH (Clean)",       os.path.join(SAMPLE_DIR, f"{BASE_NAME}.wav")),
        ("CÓ NHIỄU (Chưa lọc)",    os.path.join(RESULT_DIR, f"{BASE_NAME}_noise.wav")),
        ("SAU LỌC (Đã lọc H(z))",  os.path.join(RESULT_DIR, f"{BASE_NAME}_filtered.wav")),
    ]

    # Tham số tách nốt dùng chung cho mọi file (chỉnh nhẹ nếu tách thừa hoặc thiếu nốt)
    SEG_PARAMS = dict(
        min_note_gap_ms=120,
        energy_thresh_ratio=0.06,
        onset_prominence=0.15
    )

    last_filtered_plot = None

    for label, path in files_to_test:
        if not os.path.exists(path):
            print(f"[Bỏ qua] Chưa tìm thấy file: {path}")
            continue

        fs, x = load_audio_mono(path)
        results, env_debug, spec_debug = detect_notes(fs, x, **SEG_PARAMS)
        print_note_report(label, results)

        # Lưu lại dữ liệu bản Sau lọc (hoặc bản Gốc sạch nếu chưa có bản Sau lọc) để vẽ đồ thị
        if "SAU LỌC" in label or last_filtered_plot is None:
            last_filtered_plot = (fs, x, results, env_debug, spec_debug, f"{BASE_NAME} — {label}")
        if "SAU LỌC" in label:
            export_note_clips(fs, x, results, os.path.join(RESULT_DIR, f"notes_{BASE_NAME}"))

    # Vẽ đồ thị trực quan cho bản sau lọc
    if last_filtered_plot is not None:
        plot_detection_results(*last_filtered_plot)