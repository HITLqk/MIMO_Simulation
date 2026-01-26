import numpy as np
import matplotlib.pyplot as plt
import os
import json
import time


def process_and_plot_dbf_separated():
    # ==========================================
    # 1. 配置与初始化
    # ==========================================
    rx_dir = './radar_sim_data/rx_signals'
    config_path = './radar_sim_data/tx_signals/radar_config.json'

    if not os.path.exists(config_path):
        print("错误：找不到配置文件，请先生成发射和接收数据。")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)

    # 提取参数
    num_bursts = config['num_bursts']
    fov_deg = config['fov_deg']
    d_lambda = 0.5
    Ns = config['Ns']
    Fs = config['Fs']
    c = config['c']
    B = config['B']
    Tp = config['Tp']

    scan_angles = np.linspace(-fov_deg / 2, fov_deg / 2, num_bursts)

    # 假设目标在 30 度
    target_angle_truth = 30.0
    best_burst_idx = np.argmin(np.abs(scan_angles - target_angle_truth))
    target_theta_deg = scan_angles[best_burst_idx]

    print(f"--- DBF 分窗口可视化分析 ---")
    print(f"选中 Burst {best_burst_idx}: 扫描角度 {target_theta_deg:.2f}°")

    # ==========================================
    # 2. 读取数据
    # ==========================================
    input_file = os.path.join(rx_dir, f'burst_{best_burst_idx:02d}_rx.npy')
    if not os.path.exists(input_file):
        print(f"错误：找不到文件 {input_file}")
        return

    raw_data = np.load(input_file)
    # 取第0帧，第0个Chirp，所有Nx通道
    analysis_slice = raw_data[:, 0, 0, 0, :]  # [4, 3000]

    # ==========================================
    # 3. DBF 核心处理
    # ==========================================
    theta_rad = np.deg2rad(target_theta_deg)
    nx_indices = np.arange(4)

    # 计算补偿相移
    compensation_phases = -2 * np.pi * d_lambda * nx_indices * np.sin(theta_rad)
    weights = np.exp(1j * compensation_phases)

    # 执行 DBF
    weighted_slice = analysis_slice * weights[:, None]
    dbf_signal = np.sum(weighted_slice, axis=0)
    ref_signal = analysis_slice[0, :]

    # ==========================================
    # 4. 指标计算
    # ==========================================
    spectrum = np.fft.fft(dbf_signal)
    peak_idx = np.argmax(np.abs(spectrum))

    # 提取相位响应
    channel_responses = np.fft.fft(analysis_slice, axis=1)[:, peak_idx]
    corrected_responses = channel_responses * weights

    # 计算增益
    amp_single = np.max(np.abs(np.fft.fft(ref_signal)))
    amp_dbf = np.max(np.abs(spectrum))
    gain_db = 20 * np.log10(amp_dbf / amp_single)

    # ==========================================
    # 5. 分窗口绘图 (Separated Figures)
    # ==========================================

    print("正在生成 4 个独立的分析窗口...")

    # --- 窗口 1: 相位对齐原理 (Phase Alignment) ---
    plt.figure(num=1, figsize=(8, 6))

    raw_phases = np.angle(channel_responses)
    raw_phases_unwrapped = np.unwrap(raw_phases)
    corrected_phases = np.angle(corrected_responses)

    plt.plot(nx_indices, np.rad2deg(raw_phases), 'o--', label='Raw Phase (Wrapped)', color='gray', alpha=0.5)
    plt.plot(nx_indices, np.rad2deg(raw_phases_unwrapped), 'o-', label='Raw Phase (Unwrapped)', color='blue',
             linewidth=2)
    plt.plot(nx_indices, np.rad2deg(corrected_phases), 's-', label='Corrected Phase (After DBF)', color='red',
             linewidth=2)

    plt.title(f'Figure 1: Phase Alignment Check\n(Burst {best_burst_idx}, Angle {target_theta_deg:.1f}°)')
    plt.xlabel('Rx Antenna Index')
    plt.ylabel('Phase (Degree)')
    plt.grid(True)
    plt.legend()
    # 标注理想状态
    plt.text(1.5, np.mean(np.rad2deg(corrected_phases)) + 15, "Target: Flat Line (In-Phase)",
             color='red', fontweight='bold', ha='center')
    plt.tight_layout()

    # --- 窗口 2: 幅度增益验证 (Signal Gain) ---
    plt.figure(num=2, figsize=(8, 6))

    freqs = np.fft.fftfreq(Ns, d=1 / Fs)
    dist_axis = freqs * c * Tp / (2 * B)
    valid_mask = (dist_axis > 0) & (dist_axis < 2000)

    spec_single = np.abs(np.fft.fft(ref_signal))
    spec_dbf = np.abs(spectrum)

    plt.plot(dist_axis[valid_mask], 20 * np.log10(spec_single[valid_mask] + 1e-9), label='Single Channel', alpha=0.7)
    plt.plot(dist_axis[valid_mask], 20 * np.log10(spec_dbf[valid_mask] + 1e-9), label=f'DBF Sum (Gain={gain_db:.1f}dB)',
             color='red')

    plt.title('Figure 2: Signal Gain Analysis (Frequency/Range Domain)')
    plt.xlabel('Distance (m)')
    plt.ylabel('Amplitude (dB)')
    plt.grid(True)
    plt.legend()
    plt.xlim(800, 1200)  # 聚焦目标区域
    plt.tight_layout()

    # --- 窗口 3: 波束方向图 (Beam Pattern) ---
    plt.figure(num=3, figsize=(8, 8))
    ax = plt.subplot(111, projection='polar')

    theta_scan = np.linspace(-np.pi / 2, np.pi / 2, 360)
    af = np.zeros_like(theta_scan, dtype=np.complex64)
    for n in range(4):
        spatial_phase = np.exp(1j * 2 * np.pi * d_lambda * n * np.sin(theta_scan))
        af += weights[n] * spatial_phase

    af_norm = np.abs(af) / 4.0

    ax.plot(theta_scan, af_norm, color='red', linewidth=2, label='Array Factor')
    ax.plot([theta_rad, theta_rad], [0, 1], 'b--', label=f'Look Direction ({target_theta_deg:.1f}°)')

    ax.set_title('Figure 3: Theoretical Beam Pattern')
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 1.1)
    ax.legend(loc='lower right')
    plt.tight_layout()

    # --- 窗口 4: 时域波形对比 (Time Domain) ---
    plt.figure(num=4, figsize=(10, 6))

    t_axis = np.arange(Ns) / Fs * 1e6
    plot_len = 200  # 只看前200个点

    plt.plot(t_axis[:plot_len], ref_signal.real[:plot_len], label='Single Channel (Real)', alpha=0.6)
    plt.plot(t_axis[:plot_len], dbf_signal.real[:plot_len], label='DBF Output (Real)', color='red', linewidth=1.5)

    plt.title('Figure 4: Time Domain Waveform Comparison (Zoomed In)')
    plt.xlabel('Time (us)')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    print("绘图完成，请查看弹出的 4 个窗口。")
    plt.show()


if __name__ == "__main__":
    process_and_plot_dbf_separated()