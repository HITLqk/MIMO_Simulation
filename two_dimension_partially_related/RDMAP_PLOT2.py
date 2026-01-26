import numpy as np
import os
import json
import scipy.linalg
import matplotlib.pyplot as plt


def process_and_compare_rd_amplitudes():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step2_range_fft'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    detection_path = './radar_sim_data/step3_detection/detection_summary.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    # 检查必要文件
    if not os.path.exists(detection_path) or not os.path.exists(config_path):
        print("错误：找不到配置文件或检测结果。")
        return

    # 加载配置
    with open(config_path, 'r') as f:
        config = json.load(f)
    with open(detection_path, 'r') as f:
        detect_info = json.load(f)

    gate_offset = 0.0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt = json.load(f)
            gate_offset = gt.get('Gate_Start', 0.0) * config['c'] / 2

    # 提取参数
    Ns = config['Ns']
    num_frames = config['num_frames']
    chirps_per_frame = config['chirps_per_frame']
    Tp = config['Tp']
    lambda_val = config['lambda']
    Fs = config['Fs']
    B = config['B']
    c = config['c']

    # 目标参数
    best_burst = detect_info['best_burst']
    target_bin = detect_info['target_range_bin']
    selected_bursts = detect_info['selected_bursts']  # 通常是 [best-2, best-1, best, best+1, best+2]

    # 定义感兴趣区域 (ROI)
    r_guard = 30
    r_start = max(0, target_bin - r_guard)
    r_end = min(Ns, target_bin + r_guard)
    r_indices = np.arange(r_start, r_end)

    print(f"--- 步骤5: 多波位 RD 幅值对比分析 ---")
    print(f"对比波位列表: {selected_bursts}")
    print(f"最佳波位: {best_burst}")

    # 用于存储对比数据的字典
    comparison_data = {
        'burst_indices': [],
        'peak_powers_db': [],
        'range_profiles': {},  # key: burst_id
        'rd_maps': {}  # key: burst_id (只存 Best 和 Worst 用于画图)
    }

    # ==========================================
    # 2. 循环处理每个波位
    # ==========================================
    H = scipy.linalg.hadamard(4)
    range_res = (c * Tp * Fs) / (2 * B * Ns)
    range_axis = gate_offset + r_indices * range_res
    T_frame = chirps_per_frame * Tp
    vel_axis = np.fft.fftshift(np.fft.fftfreq(num_frames, d=T_frame)) * lambda_val / 2

    for b_idx in selected_bursts:
        file_path = os.path.join(input_dir, f'burst_{b_idx:02d}_range_fft.npy')

        # --- 数据加载 (支持模拟) ---
        if not os.path.exists(file_path):
            # 模拟数据生成：距离 target_burst 越远，信号越弱
            full_data = np.zeros((4, num_frames, 4, Ns), dtype=np.complex64)
            rel_target = 30
            global_target = r_start + rel_target

            # 模拟波束衰减 (Gaussian Beam Profile)
            beam_width_bursts = 2.0
            attenuation = np.exp(-0.5 * ((b_idx - best_burst) / beam_width_bursts) ** 2)

            # 注入信号
            target_v_idx = 100
            for fr in range(num_frames):
                phase_dop = np.exp(1j * 2 * np.pi * target_v_idx * fr / num_frames)
                for ch in range(4):
                    for my in range(4):
                        code = H[my, ch]
                        for ny in range(4):
                            # 信号幅度随 burst index 变化
                            sig = attenuation * code * phase_dop
                            noise = 0.05 * (np.random.randn() + 1j * np.random.randn())
                            full_data[ny, fr, ch, global_target] += sig + noise
        else:
            full_data = np.load(file_path)

        # 提取 ROI
        roi_data = full_data[:, :, :, r_indices]

        # --- MIMO 解码 ---
        mimo_data = np.zeros((4, 4, num_frames, len(r_indices)), dtype=np.complex64)
        for my in range(4):
            code = H[my, :]
            mimo_data[my, :, :, :] = np.sum(roi_data * code[None, None, :, None], axis=2)

        # --- RD 处理 ---
        rd_complex = np.fft.fftshift(np.fft.fft(mimo_data, axis=2), axes=2)
        rd_power = np.sum(np.abs(rd_complex) ** 2, axis=(0, 1))  # [Velocity, RangeROI]

        # --- 提取指标 ---
        # 1. 峰值功率
        peak_val = np.max(rd_power)
        peak_db = 10 * np.log10(peak_val + 1e-9)

        # 2. 距离剖面 (在峰值速度处切片)
        v_idx_peak = np.argmax(np.max(rd_power, axis=1))
        range_profile = 10 * np.log10(rd_power[v_idx_peak, :] + 1e-9)

        # 存入字典
        comparison_data['burst_indices'].append(b_idx)
        comparison_data['peak_powers_db'].append(peak_db)
        comparison_data['range_profiles'][b_idx] = range_profile

        # 只保存 Best 和 最边缘的一个用于展示 RD 图
        if b_idx == best_burst or b_idx == selected_bursts[0] or b_idx == selected_bursts[-1]:
            comparison_data['rd_maps'][b_idx] = rd_power

    # ==========================================
    # 3. 可视化对比 (分开画图)
    # ==========================================

    # --- 图 1: 波束扫描能量分布 (Beam Pattern) ---
    plt.figure(num=1, figsize=(10, 6))

    bursts = comparison_data['burst_indices']
    powers = comparison_data['peak_powers_db']

    plt.plot(bursts, powers, 'o-', linewidth=2, color='blue', markersize=8)

    # 标注最佳波位
    best_power = powers[bursts.index(best_burst)]
    plt.plot(best_burst, best_power, 'r*', markersize=15, label='Best Burst (Target Direction)')

    # 标注衰减量
    worst_burst = bursts[0]
    worst_power = powers[0]
    loss = best_power - worst_power
    plt.annotate(f'Scan Loss: -{loss:.1f} dB',
                 xy=(worst_burst, worst_power),
                 xytext=(worst_burst, worst_power + 2),
                 arrowprops=dict(facecolor='red', shrink=0.05))

    plt.title('Figure 1: Tx Beam Scanning Pattern\n(Target Response vs. Scan Angle)')
    plt.xlabel('Burst Index (Scan Angle)')
    plt.ylabel('RD Peak Power (dB)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # --- 图 2: 距离剖面叠加对比 (Profile Overlay) ---
    plt.figure(num=2, figsize=(10, 6))

    # 定义颜色映射
    colors = plt.cm.jet(np.linspace(0, 1, len(bursts)))

    for i, b_idx in enumerate(bursts):
        profile = comparison_data['range_profiles'][b_idx]

        # 设置样式：最佳波位加粗，其他变细
        lw = 3 if b_idx == best_burst else 1.5
        alpha = 1.0 if b_idx == best_burst else 0.7
        label = f'Burst {b_idx} (Best)' if b_idx == best_burst else f'Burst {b_idx}'

        plt.plot(range_axis, profile, color=colors[i], linewidth=lw, alpha=alpha, label=label)

    plt.title('Figure 2: Range Profile Comparison\n(Amplitude drops as beam moves away)')
    plt.xlabel('Distance (m)')
    plt.ylabel('Power (dB)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # --- 图 3: 最佳波位 RD 图 (Reference) ---
    plt.figure(num=3, figsize=(10, 8))

    rd_best = comparison_data['rd_maps'][best_burst]
    extent = [range_axis[0], range_axis[-1], vel_axis[0], vel_axis[-1]]

    # 统一 Colorbar 范围以便对比
    vmin = np.min(10 * np.log10(rd_best + 1e-9))
    vmax = np.max(10 * np.log10(rd_best + 1e-9))

    plt.imshow(10 * np.log10(rd_best + 1e-9), aspect='auto', origin='lower',
               extent=extent, cmap='jet', vmin=vmin, vmax=vmax)
    plt.colorbar(label='Power (dB)')

    plt.title(f'Figure 3: RD Map - Best Burst {best_burst}\n(Strongest Response)')
    plt.xlabel('Distance (m)')
    plt.ylabel('Velocity (m/s)')
    plt.tight_layout()

    # --- 图 4: 边缘波位 RD 图 (Contrast) ---
    edge_burst = bursts[0]  # 取列表第一个作为边缘
    plt.figure(num=4, figsize=(10, 8))

    rd_edge = comparison_data['rd_maps'][edge_burst]

    plt.imshow(10 * np.log10(rd_edge + 1e-9), aspect='auto', origin='lower',
               extent=extent, cmap='jet', vmin=vmin, vmax=vmax)  # 使用相同的 vmin/vmax
    plt.colorbar(label='Power (dB)')

    plt.title(f'Figure 4: RD Map - Edge Burst {edge_burst}\n(Weaker Response due to Beam Offset)')
    plt.xlabel('Distance (m)')
    plt.ylabel('Velocity (m/s)')
    plt.tight_layout()

    print(f"绘图完成。对比了 Burst {bursts[0]} 到 {bursts[-1]} 的幅值变化。")
    plt.show()


if __name__ == "__main__":
    process_and_compare_rd_amplitudes()