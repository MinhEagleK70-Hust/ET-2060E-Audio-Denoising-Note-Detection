import sys
from pathlib import Path
import numpy as np

# Đảm bảo luôn import được 3 module trong cùng thư mục code/ dù chạy từ đâu
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from noise_generator import (
    load_audio_mono,
    add_controlled_noise,
    save_audio_wav,
    plot_clean_vs_noisy,
)
from noise_filter import (
    apply_denoise_filter,
    analyze_filter_math,
    compute_snr_db,
    plot_filter_characteristics,
    plot_before_vs_after,
)
from note_detector import (
    detect_notes,
    print_note_report,
    plot_detection_results,
    export_note_clips,
)

# ==============================================================================
# CẤU HÌNH THƯ MỤC & THAM SỐ MẶC ĐỊNH CỦA HỆ THỐNG
# ==============================================================================
BASE_DIR = CODE_DIR.parent
SAMPLE_DIR = BASE_DIR / "sound_sample"
RESULT_DIR = BASE_DIR / "result"

DEFAULT_NOISE_PARAMS = dict(
    snr_awgn_db=15.0,
    amp_50hz=0.10,
    amp_5000hz=0.05,
    seed=42,
)

DEFAULT_FILTER_PARAMS = dict(
    notch_freq=50.0,
    notch_q=30.0,
    lowcut=80.0,
    highcut=2500.0,
    bp_order=4,
)

DEFAULT_SEG_PARAMS = dict(
    min_note_gap_ms=120,
    energy_thresh_ratio=0.06,
    onset_prominence=0.15,
)


def normalize_peak(x):
    """Chuẩn hóa biên độ về [-1, 1] giống load_audio_mono trong note_detector.py."""
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


def list_wav_samples():
    """Quét toàn bộ file .wav có trong thư mục sound_sample/."""
    if not SAMPLE_DIR.exists():
        return []
    return sorted(SAMPLE_DIR.glob("*.wav"), key=lambda p: p.name.lower())


def run_pipeline_for_file(wav_path, noise_params, show_plots=True, show_math=True, verbose_notes=True):
    """
    Chạy trọn vẹn 3 khối xử lý cho 1 file .wav:
      1. Cộng nhiễu có kiểm soát (noise_generator)
      2. Lọc số LTI: Notch 50 Hz + Bandpass 80–2500 Hz (noise_filter)
      3. Tách khung & Nhận diện nốt nhạc bằng FFT + HPS (note_detector)
    """
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stem = wav_path.stem

    noisy_path = RESULT_DIR / f"{stem}_noise.wav"
    filtered_path = RESULT_DIR / f"{stem}_filtered.wav"
    clips_dir = RESULT_DIR / f"notes_{stem}"

    print("\n" + "#" * 76)
    print(f"ĐANG XỬ LÝ MẪU: {wav_path.name}")
    print("#" * 76)

    # --- KHỐI 1: ĐỌC FILE GỐC & CỘNG NHIỄU ---
    fs, x_clean = load_audio_mono(str(wav_path))
    duration_s = len(x_clean) / fs
    print(f"[1/3] Đã đọc '{wav_path.name}' | fs = {fs} Hz | Độ dài = {duration_s:.2f}s")

    y_noisy, _, snr_total_gen = add_controlled_noise(
        fs=fs,
        x_clean=x_clean,
        **noise_params,
    )
    save_audio_wav(str(noisy_path), fs, y_noisy)
    print(f"      SNR tổng thực tế sau khi cộng 3 loại nhiễu: {snr_total_gen:+.2f} dB")

    # --- KHỐI 2: LỌC SỐ LTI (NOTCH 50 Hz + BANDPASS 80-2500 Hz) ---
    print("[2/3] Đang lọc nhiễu qua hệ thống nối tiếp H(z) = H_notch(z) · H_bp(z)...")
    x_filtered, (b_notch, a_notch, sos_bp) = apply_denoise_filter(
        fs=fs,
        y_noisy=y_noisy,
        **DEFAULT_FILTER_PARAMS,
    )
    save_audio_wav(str(filtered_path), fs, x_filtered)

    snr_in = compute_snr_db(x_clean, y_noisy)
    snr_out = compute_snr_db(x_clean, x_filtered)
    snr_gain = snr_out - snr_in
    print(f"      SNR trước lọc : {snr_in:+.2f} dB")
    print(f"      SNR sau lọc   : {snr_out:+.2f} dB")
    print(f"      Độ cải thiện  : {snr_gain:+.2f} dB")

    all_zeros, all_poles = None, None
    if show_math:
        all_zeros, all_poles = analyze_filter_math(b_notch, a_notch, sos_bp)

    # --- KHỐI 3: TÁCH KHUNG & NHẬN DIỆN NỐT NHẠC ---
    print("[3/3] Đang nhận diện nốt nhạc (Gốc sạch / Có nhiễu / Sau lọc)...")
    x_noisy_norm = normalize_peak(y_noisy)
    x_filt_norm = normalize_peak(x_filtered)

    res_clean, _, _ = detect_notes(fs, x_clean, **DEFAULT_SEG_PARAMS)
    res_noisy, _, _ = detect_notes(fs, x_noisy_norm, **DEFAULT_SEG_PARAMS)
    res_filt, env_filt, spec_filt = detect_notes(fs, x_filt_norm, **DEFAULT_SEG_PARAMS)

    if verbose_notes:
        print_note_report(f"{stem} — GỐC SẠCH (Clean)", res_clean)
        print_note_report(f"{stem} — CÓ NHIỄU (Chưa lọc)", res_noisy)
        print_note_report(f"{stem} — SAU LỌC (Đã lọc H(z))", res_filt)

    export_note_clips(fs, x_filt_norm, res_filt, str(clips_dir))

    # --- VẼ ĐỒ THỊ (NẾU BẬT) ---
    if show_plots:
        if all_zeros is None or all_poles is None:
            all_zeros, all_poles = analyze_filter_math(b_notch, a_notch, sos_bp)
        snr_info = f"(SNR: {snr_in:.2f} dB → {snr_out:.2f} dB, cải thiện {snr_gain:+.2f} dB)"
        plot_clean_vs_noisy(fs, x_clean, y_noisy, title_suffix=f"({wav_path.name}, SNR = {snr_total_gen:.2f} dB)")
        plot_filter_characteristics(fs, b_notch, a_notch, sos_bp, all_zeros, all_poles)
        plot_before_vs_after(fs, y_noisy, x_filtered, title_suffix=snr_info)
        plot_detection_results(fs, x_filt_norm, res_filt, env_filt, spec_filt, title_label=f"{stem} — SAU LỌC")

    return {
        "name": wav_path.name,
        "duration_s": duration_s,
        "snr_in": snr_in,
        "snr_out": snr_out,
        "snr_gain": snr_gain,
        "n_clean": len(res_clean),
        "n_noisy": len(res_noisy),
        "n_filt": len(res_filt),
        "seq_clean": " - ".join(r["note"] for r in res_clean),
        "seq_filt": " - ".join(r["note"] for r in res_filt),
    }


def print_summary_table(summaries):
    """In bảng tổng hợp kết quả cho nhiều mẫu (tiện copy số liệu vào báo cáo)."""
    print("\n" + "=" * 96)
    print("BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM TRÊN CÁC MẪU ÂM THANH")
    print("=" * 96)
    header = (
        f"{'Tên mẫu':<16} | {'Dài(s)':<6} | {'SNR vào':<9} | {'SNR ra':<9} | "
        f"{'ΔSNR':<9} | {'Số nốt (Gốc/Nhiễu/Lọc)'}"
    )
    print(header)
    print("-" * 96)
    for s in summaries:
        notes_col = f"{s['n_clean']} / {s['n_noisy']} / {s['n_filt']}"
        print(
            f"{s['name']:<16} | {s['duration_s']:<6.2f} | {s['snr_in']:+6.2f} dB | "
            f"{s['snr_out']:+6.2f} dB | {s['snr_gain']:+6.2f} dB | {notes_col}"
        )
    print("-" * 96)
    print("SO SÁNH CHUỖI NỐT (GỐC SẠCH vs. SAU LỌC):")
    for s in summaries:
        print(f"  * {s['name']}:")
        print(f"      - Gốc sạch : {s['seq_clean']}")
        print(f"      - Sau lọc  : {s['seq_filt']}")
    print("=" * 96 + "\n")


def prompt_noise_params():
    """Cho phép giữ nguyên cấu hình nhiễu mặc định hoặc nhập nhanh SNR AWGN mới."""
    params = DEFAULT_NOISE_PARAMS.copy()
    raw = input(
        f"Nhập SNR_AWGN (dB) [Enter để giữ mặc định = {params['snr_awgn_db']} dB]: "
    ).strip()
    if raw:
        try:
            params["snr_awgn_db"] = float(raw)
        except ValueError:
            print("Giá trị không hợp lệ, dùng mặc định.")
    return params


def main():
    while True:
        samples = list_wav_samples()
        print("\n" + "=" * 68)
        print("HỆ THỐNG KHỬ NHIỄU & NHẬN DIỆN NỐT NHẠC (ET2060E)")
        print("=" * 68)
        if not samples:
            print(f"[Lỗi] Không tìm thấy file .wav nào trong: {SAMPLE_DIR}")
            return

        print("Danh sách file mẫu trong sound_sample/:")
        for idx, path in enumerate(samples, start=1):
            print(f"  [{idx}] {path.name}")
        print("  [0] Chạy TẤT CẢ các mẫu & in bảng tổng hợp cho báo cáo")
        print("  [q] Thoát")
        print("-" * 68)

        choice = input("Chọn mẫu cần chạy: ").strip().lower()
        if choice in ("q", "quit", "exit"):
            print("Đã thoát chương trình.")
            break

        if choice == "0":
            noise_params = prompt_noise_params()
            summaries = []
            for i, wav_path in enumerate(samples):
                summary = run_pipeline_for_file(
                    wav_path,
                    noise_params=noise_params,
                    show_plots=False,
                    show_math=(i == 0),  # Chỉ cần in phương trình sai phân & cực-không 1 lần
                    verbose_notes=False,
                )
                summaries.append(summary)
            print_summary_table(summaries)
            continue

        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(samples):
                noise_params = prompt_noise_params()
                plot_ans = input("Hiển thị đồ thị trực quan? [Y/n]: ").strip().lower()
                show_plots = plot_ans not in ("n", "no")
                run_pipeline_for_file(
                    samples[idx - 1],
                    noise_params=noise_params,
                    show_plots=show_plots,
                    show_math=True,
                    verbose_notes=True,
                )
                continue

        print("Lựa chọn không hợp lệ, vui lòng chọn lại.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nĐã thoát chương trình.")
