import numpy as np
import os
import json
import time
import matplotlib.pyplot as plt


def process_and_plot_range_fft_separate():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step1_dbf'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    if not os.path.exists(config_path):
        print("错误：找不到配置文件。")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)

    # 提取参数
    Ns = config['Ns']
    B = config['B']
    Tp = config['Tp']
    Fs = config['Fs']
    c = config['c']
    num_bursts = config['num_bursts']
    scan_angles = np.linspace(-config['fov_deg'] / 2, config['fov_deg'] / 2, num_bursts)

    # 读取 Ground Truth 以便在图上标出真值
    target_gt_range = 1000.0
    gate_start_time = 0.0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt = json.load(f)
            target_gt_range = gt['R']
            # 兼容之前的代码：如果有 Gate_Start 则读取，没有则为0
            gate_start_time = gt.get('Gate_Start', 0.0)

    # ==========================================
    # 2. 自动选择最佳 Burst 进行分析
    # ==========================================
    # 假设目标在 30 度 (或者读取 GT 中的角度)
    target_angle = 30.0
    best_b_idx = np.argmin(np.abs(scan_angles - target_angle))
    print(f"--- 步骤2: Dechirp & Range FFT 可视化 ---")
    print(f"分析目标 Burst: {best_b_idx} (Angle {scan_angles[best_b_idx]:.1f}°)")

    input_file = os.path.join(input_dir, f'burst_{best_b_idx:02d}_dbf.npy')
    if not os.path.exists(input_file):
        print(f"错误：找不到输入文件 {input_file}")
        return

    # ==========================================
    # 3. 信号处理核心: Dechirp + FFT
    # ==========================================
    # 加载数据: [Ny=4, Frame=256, Chirp=4, Sample=3000]
    data_step1 = np.load(input_file)

    # 3.1 构造参考信号 (Reference Chirp)
    # s_ref(t) = exp(j * pi * gamma * t^2)
    t = np.linspace(0, Tp, Ns, endpoint=False)
    gamma = B / Tp
    ref_chirp = np.exp(1j * np.pi * gamma * (t ** 2))

    # 3.2 Dechirp (混频/去斜)
    # Beat Signal = Rx * conj(Ref)
    # 利用广播机制对所有维度进行 Dechirp
    # ref_chirp 需要 reshape 为 [1, 1, 1, Ns] 吗？
    # numpy 会自动对齐最后一个维度，所以直接乘即可
    data_beat = data_step1 * np.conj(ref_chirp)

    # 3.3 Range FFT
    # 对最后一个维度 (Sample/Time) 做 FFT
    data_range = np.fft.fft(data_beat, axis=-1)

    # ==========================================
    # 4. 数据切片准备绘图
    # ==========================================

    # 切片 A: 单个脉冲的时域数据 (用于对比 Dechirp 效果)
    # 取第0个天线, 第0帧, 第0个Chirp
    raw_pulse = data_step1[0, 0, 0, :]
    beat_pulse = data_beat[0, 0, 0, :]

    # 切片 B: 平均距离谱 (用于画 Range Profile)
    # 对 天线、帧、Chirp 维度取平均，得到最干净的距离像
    avg_spectrum = np.mean(np.abs(data_range), axis=(0, 1, 2))

    # 切片 C: 距离-时间图 (Range-Time Map)
    # 对 天线(0) 和 Chirp(2) 维度合并/平均，保留 Frame 维度
    # Shape: [Frame, Sample]
    rtm_data = np.mean(np.abs(data_range[0, :, :, :]), axis=1)  # 对 Chirp 维度平均

    # 切片 D: 相位历史 (Phase History)
    # 找到峰值位置，提取该位置随 Frame 变化的相位
    peak_idx = np.argmax(avg_spectrum)
    # 提取峰值处的复数值: [Frame]
    phase_history_data = data_range[0, :, 0, peak_idx]  # 取 Antenna 0, Chirp 0

    # ==========================================
    # 5. 坐标轴计算
    # ==========================================
    # 频率轴 -> 距离轴
    # f_beat = (B/Tp) * (2*R/c)  =>  R = f_beat * c * Tp / (2 * B)
    freq_bins = np.fft.fftfreq(Ns, d=1 / Fs)
    # 只取正频率部分对应的距离
    dist_axis_raw = freq_bins * (c * Tp) / (2 * B)

    # 加上波门延迟 (如果有)
    gate_dist_offset = gate_start_time * c / 2
    final_dist_axis = dist_axis_raw + gate_dist_offset

    # 为了画图方便，我们只取正频率部分 (前 Ns/2)
    valid_len = Ns // 2
    final_dist_axis = final_dist_axis[:valid_len]
    avg_spectrum_plot = avg_spectrum[:valid_len]
    rtm_data_plot = rtm_data[:, :valid_len]

    # 计算当前峰值距离
    peak_dist = final_dist_axis[peak_idx]

    print(f"检测峰值距离: {peak_dist:.2f} m")

    # ==========================================
    # 6. 分开绘图 (Separate Figures)
    # ==========================================

    # --- Figure 1: 时域物理意义 (Time Domain Physics) ---
    plt.figure(num=1, figsize=(10, 6))
    t_us = t * 1e6

    # 画原始 Chirp 的实部 (只画前 200 个点，不然太密看不清)
    limit = 200
    plt.plot(t_us[:limit], raw_pulse.real[:limit], label='Raw Chirp (Input)', color='gray', alpha=0.5)

    # 画 Dechirp 后的 Beat Signal
    # 注意：Beat Signal 是单频正弦波，频率很低，所以看起来波长很长
    plt.plot(t_us[:limit], beat_pulse.real[:limit], label='Beat Signal (Dechirped)', color='red', linewidth=2)
    plt.plot(t_us[:limit], beat_pulse.imag[:limit], '--', label='Beat Signal (Imag)', color='orange', alpha=0.7)

    plt.title('Figure 1: Dechirp Effect (Time Domain)\nHigh Freq Chirp -> Low Freq Sine Wave')
    plt.xlabel('Time (us)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # --- Figure 2: 距离谱 (Range Profile) ---
    plt.figure(num=2, figsize=(10, 6))

    spectrum_db = 20 * np.log10(avg_spectrum_plot + 1e-9)
    plt.plot(final_dist_axis, spectrum_db, color='blue', linewidth=1.5)

    # 标记真值和检测值
    plt.axvline(target_gt_range, color='green', linestyle='--', label=f'Ground Truth: {target_gt_range}m')
    plt.axvline(peak_dist, color='red', linestyle=':', label=f'Detected: {peak_dist:.2f}m')

    plt.title('Figure 2: Range Profile (FFT Result)')
    plt.xlabel('Distance (m)')
    plt.ylabel('Amplitude (dB)')
    plt.legend()
    plt.grid(True)
    # 限制显示范围，聚焦目标附近
    plt.xlim(max(0, target_gt_range - 200), target_gt_range + 200)
    plt.tight_layout()

    # --- Figure 3: 距离-时间图 (Range-Time Map) ---
    plt.figure(num=3, figsize=(10, 6))

    rtm_db = 20 * np.log10(rtm_data_plot.T + 1e-9)  # 转置使得 Y轴是距离，X轴是时间(帧)

    # 选取显示范围
    r_start_idx = np.searchsorted(final_dist_axis, target_gt_range - 100)
    r_end_idx = np.searchsorted(final_dist_axis, target_gt_range + 100)

    extent = [0, config['num_frames'], final_dist_axis[r_start_idx], final_dist_axis[r_end_idx]]

    plt.imshow(rtm_db[r_start_idx:r_end_idx, :], aspect='auto', origin='lower', cmap='jet', extent=extent)

    plt.title('Figure 3: Range-Slow Time Map (Stability Check)')
    plt.xlabel('Frame Index (Slow Time)')
    plt.ylabel('Distance (m)')
    plt.colorbar(label='Amplitude (dB)')
    plt.tight_layout()

    # --- Figure 4: 峰值相位历史 (Phase History) ---
    plt.figure(num=4, figsize=(10, 6))

    # 提取相位并解缠
    phases = np.angle(phase_history_data)
    phases_unwrap = np.unwrap(phases)

    plt.plot(phases_unwrap, color='purple', linewidth=2)

    plt.title('Figure 4: Phase History at Peak Range (Doppler Source)')
    plt.xlabel('Frame Index')
    plt.ylabel('Unwrapped Phase (rad)')
    plt.grid(True)

    # 添加说明：斜率代表速度
    slope = (phases_unwrap[-1] - phases_unwrap[0]) / len(phases_unwrap)
    plt.text(len(phases_unwrap) / 2, phases_unwrap[len(phases_unwrap) // 2],
             f'Linear Slope indicates\nConstant Velocity',
             ha='center', va='bottom', fontsize=12, color='purple', fontweight='bold')

    plt.tight_layout()

    print("绘图完成，已生成 4 个独立窗口。")
    plt.show()


if __name__ == "__main__":
    process_and_plot_range_fft_separate()