"""
Script thực nghiệm mở rộng cho BTL ET2060E:
  1. Quét đa mức nhiễu SNR_w ∈ {20, 15, 10, 5, 0} dB (SNR Sweep)
  2. Thí nghiệm đối chứng bộ lọc (Ablation: Không lọc / Chỉ Notch / Chỉ Bandpass / Đầy đủ)
  3. Đối chứng nhận diện cao độ: FFT thuần (argmax) vs. FFT + HPS trên toàn bộ 101 nốt
  4. Phân tích phân bố năng lượng ngoài dải [80, 2500] Hz của 4 mẫu
"""
import difflib
import json
import sys
from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import main as m
from noise_generator import load_audio_mono, add_controlled_noise
from noise_filter import design_filters, apply_denoise_filter, compute_snr_db
from note_detector import segment_notes, estimate_f0_hps, freq_to_note_name, detect_notes

BASE_DIR = CODE_DIR.parent
FIG_DIR = BASE_DIR / "result" / "figures"


def seq_similarity_pct(seq_ref, seq_est):
    """Độ tương đồng chuỗi nốt (%) theo so khớp dãy (SequenceMatcher)."""
    if not seq_ref and not seq_est:
        return 100.0
    return 100.0 * difflib.SequenceMatcher(None, seq_ref, seq_est).ratio()


def estimate_f0_fft_only(fs, note_seg, fmin=85.0, fmax=1200.0, n_fft=65536):
    """Chỉ chọn đỉnh biên độ lớn nhất trên phổ FFT (không dùng HPS)."""
    skip = int(0.015 * fs)
    seg = note_seg[skip:] if len(note_seg) > skip + int(0.05 * fs) else note_seg
    max_len = int(0.30 * fs)
    if len(seg) > max_len:
        seg = seg[:max_len]
    seg = seg - np.mean(seg)
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    df = fs / n_fft
    min_bin = int(fmin / df)
    max_bin = min(int(fmax / df), len(spec) - 1)
    peak_bin = min_bin + int(np.argmax(spec[min_bin : max_bin + 1]))
    return freqs[peak_bin]


def run_all_experiments(save_json_path=None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    samples = m.list_wav_samples()

    # Tải trước 4 mẫu sạch và chuỗi nốt tham chiếu trên tín hiệu sạch
    clean_data = []
    for p in samples:
        fs, x_clean = load_audio_mono(str(p))
        res_clean, _, _ = detect_notes(fs, x_clean, **m.DEFAULT_SEG_PARAMS)
        seq_clean = [r["note"] for r in res_clean]
        clean_data.append((p.name, p.stem, fs, x_clean, res_clean, seq_clean))

    # ==========================================================================
    # 1. SNR SWEEP: SNR_w ∈ {20, 15, 10, 5, 0} dB
    # ==========================================================================
    snr_levels = [20.0, 15.0, 10.0, 5.0, 0.0]
    sweep_results = []
    for snr_w in snr_levels:
        snr_in_list, snr_out_list, gain_list = [], [], []
        sim_noisy_list, sim_filt_list = [], []
        n_noisy_sum, n_filt_sum, n_clean_sum = 0, 0, 0

        for name, stem, fs, x_clean, _, seq_clean in clean_data:
            params = dict(m.DEFAULT_NOISE_PARAMS, snr_awgn_db=snr_w)
            y_noisy, _, _ = add_controlled_noise(fs=fs, x_clean=x_clean, **params)
            x_filt, _ = apply_denoise_filter(fs=fs, y_noisy=y_noisy, **m.DEFAULT_FILTER_PARAMS)

            s_in = float(compute_snr_db(x_clean, y_noisy))
            s_out = float(compute_snr_db(x_clean, x_filt))
            snr_in_list.append(s_in)
            snr_out_list.append(s_out)
            gain_list.append(s_out - s_in)

            res_n, _, _ = detect_notes(fs, m.normalize_peak(y_noisy), **m.DEFAULT_SEG_PARAMS)
            res_f, _, _ = detect_notes(fs, m.normalize_peak(x_filt), **m.DEFAULT_SEG_PARAMS)
            seq_n = [r["note"] for r in res_n]
            seq_f = [r["note"] for r in res_f]

            sim_noisy_list.append(seq_similarity_pct(seq_clean, seq_n))
            sim_filt_list.append(seq_similarity_pct(seq_clean, seq_f))
            n_clean_sum += len(seq_clean)
            n_noisy_sum += len(seq_n)
            n_filt_sum += len(seq_f)

        theory_snr = snr_w + 10.0 * np.log10((44100 / 2.0) / (2500.0 - 80.0))
        sweep_results.append({
            "snr_w": snr_w,
            "snr_in_avg": float(np.mean(snr_in_list)),
            "snr_out_avg": float(np.mean(snr_out_list)),
            "snr_gain_avg": float(np.mean(gain_list)),
            "snr_theory": float(theory_snr),
            "sim_noisy_avg": float(np.mean(sim_noisy_list)),
            "sim_filt_avg": float(np.mean(sim_filt_list)),
            "n_clean_sum": n_clean_sum,
            "n_noisy_sum": n_noisy_sum,
            "n_filt_sum": n_filt_sum,
        })

    # Vẽ đồ thị SNR Sweep
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    fig.suptitle("Khảo sát hiệu năng hệ thống theo mức nhiễu trắng đầu vào (trung bình 4 mẫu)",
                 fontsize=12.5, fontweight="bold")

    xs = [r["snr_w"] for r in sweep_results]
    axes[0].plot(xs, [r["snr_in_avg"] for r in sweep_results], "o--", color="tab:red", linewidth=1.5, label="SNR vào (có nhiễu)")
    axes[0].plot(xs, [r["snr_out_avg"] for r in sweep_results], "s-", color="tab:green", linewidth=1.8, label="SNR ra thực tế (sau lọc)")
    axes[0].plot(xs, [r["snr_theory"] for r in sweep_results], "^:", color="#1B365D", linewidth=1.3, label=r"Ước lượng lý thuyết ($\mathrm{SNR}_w + 9.6$ dB)")
    axes[0].invert_xaxis()
    axes[0].set_xticks(xs)
    axes[0].set_title("Chất lượng khử nhiễu (SNR vào vs. SNR ra)")
    axes[0].set_xlabel(r"Mức nhiễu trắng đầu vào $\mathrm{SNR}_w$ (dB)")
    axes[0].set_ylabel("SNR (dB)")
    axes[0].legend(loc="lower left", fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(xs, [r["sim_noisy_avg"] for r in sweep_results], "o--", color="tab:red", linewidth=1.6, label="Chưa lọc (y[n])")
    axes[1].plot(xs, [r["sim_filt_avg"] for r in sweep_results], "s-", color="#1B365D", linewidth=1.8, label=r"Sau lọc ($\hat{x}[n]$)")
    axes[1].invert_xaxis()
    axes[1].set_xticks(xs)
    axes[1].set_ylim(88, 103.5)
    axes[1].set_title("Độ trùng chuỗi nốt so với bản gốc sạch (%)")
    axes[1].set_xlabel(r"Mức nhiễu trắng đầu vào $\mathrm{SNR}_w$ (dB)")
    axes[1].set_ylabel("Độ tương đồng chuỗi nốt (%)")
    axes[1].legend(loc="lower left", fontsize=9)
    axes[1].grid(True, alpha=0.3)
    for r in sweep_results:
        axes[1].annotate(f"{r['sim_filt_avg']:.1f}%", (r["snr_w"], r["sim_filt_avg"]),
                         textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#1B365D")

    plt.tight_layout()
    sweep_fig_path = FIG_DIR / "05_snr_sweep.png"
    plt.savefig(sweep_fig_path, dpi=300, bbox_inches="tight")
    plt.close("all")

    # ==========================================================================
    # 2. ABLATION BỘ LỌC (4 cấu hình tại SNR_w = 15 dB)
    # ==========================================================================
    ablation_configs = [
        ("Không lọc", "none"),
        ("Chỉ Notch 50 Hz", "notch"),
        ("Chỉ Bandpass 80–2500 Hz", "bp"),
        ("Notch + Bandpass (đề xuất)", "full"),
    ]
    ablation_results = []
    for label, mode in ablation_configs:
        snrs, sims = [], []
        n_total = 0
        peak50_list, peak5000_list = [], []

        for name, stem, fs, x_clean, _, seq_clean in clean_data:
            y_noisy, _, _ = add_controlled_noise(fs=fs, x_clean=x_clean, **m.DEFAULT_NOISE_PARAMS)
            b_n, a_n, sos_bp = design_filters(fs, **m.DEFAULT_FILTER_PARAMS)

            if mode == "none":
                sig = y_noisy
            elif mode == "notch":
                sig = signal.filtfilt(b_n, a_n, y_noisy)
            elif mode == "bp":
                sig = signal.sosfiltfilt(sos_bp, y_noisy)
            else:
                sig = signal.sosfiltfilt(sos_bp, signal.filtfilt(b_n, a_n, y_noisy))

            snrs.append(float(compute_snr_db(x_clean, sig)))

            # Đo biên độ phổ 1 phía tại 50 Hz và 5000 Hz
            N = len(sig)
            freqs = np.fft.rfftfreq(N, d=1.0 / fs)
            mag = np.abs(np.fft.rfft(sig)) / N
            mag[1:-1] *= 2.0
            i50 = int(np.argmin(np.abs(freqs - 50.0)))
            i5000 = int(np.argmin(np.abs(freqs - 5000.0)))
            peak50_list.append(float(mag[i50]))
            peak5000_list.append(float(mag[i5000]))

            res_s, _, _ = detect_notes(fs, m.normalize_peak(sig), **m.DEFAULT_SEG_PARAMS)
            seq_s = [r["note"] for r in res_s]
            sims.append(seq_similarity_pct(seq_clean, seq_s))
            n_total += len(seq_s)

        ablation_results.append({
            "label": label,
            "mode": mode,
            "snr_avg": float(np.mean(snrs)),
            "peak_50hz": float(np.mean(peak50_list)),
            "peak_5000hz": float(np.mean(peak5000_list)),
            "n_notes_sum": n_total,
            "sim_avg": float(np.mean(sims)),
        })

    # ==========================================================================
    # 3. ĐỐI CHỨNG FFT THUẦN vs. FFT + HPS TRÊN 101 NỐT SAU LỌC
    # ==========================================================================
    fft_vs_hps = {"total_notes": 0, "agree": 0, "disagree": 0, "octave_errors": 0, "per_sample": []}
    for name, stem, fs, x_clean, _, seq_clean in clean_data:
        y_noisy, _, _ = add_controlled_noise(fs=fs, x_clean=x_clean, **m.DEFAULT_NOISE_PARAMS)
        x_filt, _ = apply_denoise_filter(fs=fs, y_noisy=y_noisy, **m.DEFAULT_FILTER_PARAMS)
        x_filt_norm = m.normalize_peak(x_filt)
        segs, _, _, _ = segment_notes(fs, x_filt_norm, **m.DEFAULT_SEG_PARAMS)

        s_total, s_disagree, s_oct = 0, 0, 0
        for start, end in segs:
            seg = x_filt_norm[start:end]
            f0_hps, _, _, _ = estimate_f0_hps(fs, seg)
            f0_fft = estimate_f0_fft_only(fs, seg)
            note_hps, _ = freq_to_note_name(f0_hps)
            note_fft, _ = freq_to_note_name(f0_fft)
            midi_hps = int(np.round(12.0 * np.log2(f0_hps / 440.0) + 69.0))
            midi_fft = int(np.round(12.0 * np.log2(f0_fft / 440.0) + 69.0))

            s_total += 1
            if note_hps != note_fft:
                s_disagree += 1
                if abs(midi_fft - midi_hps) % 12 == 0 and midi_fft != midi_hps:
                    s_oct += 1

        fft_vs_hps["total_notes"] += s_total
        fft_vs_hps["agree"] += (s_total - s_disagree)
        fft_vs_hps["disagree"] += s_disagree
        fft_vs_hps["octave_errors"] += s_oct
        fft_vs_hps["per_sample"].append({
            "name": name,
            "total": s_total,
            "disagree": s_disagree,
            "octave_errors": s_oct,
        })

    # ==========================================================================
    # 4. PHÂN TÍCH TỈ LỆ NĂNG LƯỢNG NGOÀI DẢI [80, 2500] Hz CỦA 4 MẪU SẠCH
    # ==========================================================================
    energy_out_of_band = []
    for name, stem, fs, x_clean, _, _ in clean_data:
        N = len(x_clean)
        freqs = np.fft.rfftfreq(N, d=1.0 / fs)
        psd = np.abs(np.fft.rfft(x_clean)) ** 2
        total_e = float(np.sum(psd))
        low_e = float(np.sum(psd[freqs < 80.0]))
        high_e = float(np.sum(psd[freqs > 2500.0]))
        out_pct = 100.0 * (low_e + high_e) / total_e
        # Tính SNR riêng của bộ lọc khi áp thẳng lên tín hiệu sạch (độ méo lọc thuần túy)
        x_clean_filt, _ = apply_denoise_filter(fs=fs, y_noisy=x_clean, **m.DEFAULT_FILTER_PARAMS)
        snr_clean_only = float(compute_snr_db(x_clean, x_clean_filt))
        energy_out_of_band.append({
            "name": name,
            "low_pct": 100.0 * low_e / total_e,
            "high_pct": 100.0 * high_e / total_e,
            "out_pct": out_pct,
            "snr_filter_distortion_db": snr_clean_only,
        })

    results = {
        "snr_sweep": sweep_results,
        "ablation": ablation_results,
        "fft_vs_hps": fft_vs_hps,
        "energy_out_of_band": energy_out_of_band,
    }

    if save_json_path:
        Path(save_json_path).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # In tóm tắt ra console
    print("\n=== 1. SNR SWEEP (trung bình 4 mẫu) ===")
    for r in sweep_results:
        print(f"SNR_w={r['snr_w']:4.0f} dB | vào={r['snr_in_avg']:+6.2f} | ra={r['snr_out_avg']:+6.2f} "
              f"(lý thuyết {r['snr_theory']:+5.2f}) | ΔSNR={r['snr_gain_avg']:+6.2f} | "
              f"Trùng chuỗi: Chưa lọc={r['sim_noisy_avg']:5.1f}% -> Sau lọc={r['sim_filt_avg']:5.1f}% "
              f"(nốt: {r['n_noisy_sum']} -> {r['n_filt_sum']}/{r['n_clean_sum']})")

    print("\n=== 2. ABLATION BỘ LỌC (SNR_w = 15 dB, 4 mẫu) ===")
    for r in ablation_results:
        print(f"{r['label']:<28} | SNR_ra={r['snr_avg']:+6.2f} dB | gai50={r['peak_50hz']:.5f} | "
              f"gai5000={r['peak_5000hz']:.5f} | nốt={r['n_notes_sum']}/101 | trùng={r['sim_avg']:5.1f}%")

    print("\n=== 3. FFT THUẦN vs. FFT + HPS (101 nốt sau lọc) ===")
    print(fft_vs_hps)

    print("\n=== 4. NĂNG LƯỢNG NGOÀI DẢI [80, 2500] Hz & MÉO LỌC ===")
    for r in energy_out_of_band:
        print(f"{r['name']:<15} | <80Hz={r['low_pct']:.3f}% | >2500Hz={r['high_pct']:.3f}% | "
              f"ngoài dải={r['out_pct']:.3f}% | SNR méo lọc={r['snr_filter_distortion_db']:.2f} dB")

    return results


if __name__ == "__main__":
    out_json = sys.argv[1] if len(sys.argv) > 1 else None
    run_all_experiments(save_json_path=out_json)
