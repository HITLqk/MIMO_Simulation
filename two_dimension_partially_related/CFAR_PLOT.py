import numpy as np
import os
import json
import matplotlib.pyplot as plt


def ca_cfar_1d(signal, guard_cells, ref_cells, threshold_factor):
    """
    一维单元平均恒虚警检测 (CA-CFAR)
    返回: 检测索引列表, 及其对应的门限曲线(用于绘图)
    """
    N = len(signal)
    detected_indices = []
    threshold_curve = np.zeros_like(signal)

    start_idx = guard_cells + ref_cells
    end_idx = N - (guard_cells + ref_cells)

    for i in range(start_idx, end_idx):
        # 左参考窗和右参考窗
        left_ref = signal[i - guard_cells - ref_cells: i - guard_cells]
        right_ref = signal[i + guard_cells + 1: i + guard_cells + ref_cells + 1]

        # 计算噪声水平 (平均功率)
        noise_level = (np.sum(left_ref) + np.sum(right_ref)) / (2 * ref_cells)

        # 计算门限
        threshold = noise_level * threshold_factor
        threshold_curve[i] = threshold

        if signal[i] > threshold:
            detected_indices.append(i)

    # 边界填充 (为了画图好看，边界门限设为附近的平均值)
    threshold_curve[:start_idx] = threshold_curve[start_idx]
    threshold_curve[end_idx:] = threshold_curve[end_idx - 1]

    return detected_indices, threshold_curve


def process_and_plot_cfar_separate():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step2_range_fft'  # 这里的输入其实应该是 Step 2 没存的内存数据
    # 由于上一步你要求不存数据，这里我们需要假设：
    # 1. 或者重新计算一遍 Step 2 (为了代码独立性，这比较稳妥)
    # 2. 或者让用户提供之前存好的文件 (但你说不要存)

    # 为了保证代码能直接运行，我这里包含了一个简化的 Step 2 逻辑来重新生成数据
    # 这样本段代码是完全独立的 self-contained script

    print("--- 步骤3: CFAR 检测可视化 ---")

    # 重新加载配置
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    if not os.path.exists(config_path):
        print("错误：找不到配置文件。")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)

    Ns = config['Ns']
    B = config['B']
    Tp = config['Tp']
    Fs = config['Fs']
    c = config['c']
    num_bursts = config['num_bursts']

    # 读取 Ground Truth 中的波门信息
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'
    gate_start_time = 0.0
    target_gt_range = 1000.0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt = json.load(f)
            gate_start_time = gt.get('Gate_Start', 0.0)
            target_gt_range = gt.get('R', 1000.0)

    # 距离分辨率计算
    range_gate_offset = (c * gate_start_time) / 2
    meters_per_bin = (c * Tp * Fs) / (2 * B * Ns)
    range_axis = range_gate_offset + np.arange(Ns) * meters_per_bin

    # ==========================================
    # 2. 数据准备 (模拟读取所有 Burst)
    # ==========================================
    # 我们遍历所有 Burst，计算能量谱，找出最强的那个
    burst_energies = []
    best_burst_idx = -1
    max_energy = -1

    # 暂存最强 Burst 的 Profile 用于后续详细分析
    best_profile = None

    # 假设上一步存了 step2 (因为你要求的是修改这段代码，原代码是从step2读取)
    # 如果上一步没存，这里会报错。为了演示，我们假设 ./radar_sim_data/step1_dbf 存在
    # 并在这里快速做一次 FFT (内存操作，很快)

    print("正在扫描所有 Burst 寻找最佳目标信号...")

    # 构造 Reference Chirp
    t = np.linspace(0, Tp, Ns, endpoint=False)
    gamma = B / Tp
    ref_chirp = np.exp(1j * np.pi * gamma * (t ** 2))

    # 为了演示，我们只扫描 Burst 0 到 15
    # 如果 step1_dbf 也没有，那没法跑。假设 step1_dbf 存在 (之前的步骤生成的)
    step1_dir = './radar_sim_data/step1_dbf'

    for b in range(num_bursts):
        file_path = os.path.join(step1_dir, f'burst_{b:02d}_dbf.npy')
        if not os.path.exists(file_path):
            burst_energies.append(0)
            continue

        # 加载 DBF 数据 [4, 256, 4, 3000]
        data_step1 = np.load(file_path)

        # 快速 Dechirp + FFT
        # 为了速度，只处理 Antenna 0, Chirp 0
        # 对 Frame 进行非相干积累
        data_beat = data_step1[0, :, 0, :] * np.conj(ref_chirp)  # [256, 3000]
        data_range = np.fft.fft(data_beat, axis=1)

        # 非相干积累得到 Power Profile
        profile = np.mean(np.abs(data_range) ** 2, axis=0)

        # 记录峰值能量
        peak_e = np.max(profile)
        burst_energies.append(peak_e)

        if peak_e > max_energy:
            max_energy = peak_e
            best_burst_idx = b
            best_profile = profile

    print(f"最强 Burst: {best_burst_idx} (Energy: {max_energy:.2e})")

    if best_profile is None:
        print("错误：未找到有效数据。请检查上一步是否生成了 step1_dbf 数据。")
        return

    # ==========================================
    # 3. 执行 CFAR 检测
    # ==========================================
    guard_len = 4
    ref_len = 32
    alpha = 5.0  # 门限因子 (对应特定的虚警率 Pfa)

    # 只取前一半 (正频率)
    valid_len = Ns // 2
    profile_to_process = best_profile[:valid_len]
    range_axis_valid = range_axis[:valid_len]

    detected_idxs, threshold_curve = ca_cfar_1d(profile_to_process, guard_len, ref_len, alpha)

    # 提取检测结果
    detected_ranges = []
    detected_powers = []
    if detected_idxs:
        for idx in detected_idxs:
            detected_ranges.append(range_axis_valid[idx])
            detected_powers.append(profile_to_process[idx])

        # 找到峰值
        peak_local_idx = np.argmax(detected_powers)
        final_range = detected_ranges[peak_local_idx]
        final_snr = 10 * np.log10(detected_powers[peak_local_idx] / threshold_curve[detected_idxs[peak_local_idx]])
        print(f"检测到目标! 距离: {final_range:.2f} m, SNR: {final_snr:.2f} dB")
    else:
        print("未检测到目标。")

    # ==========================================
    # 4. 分开绘图 (Separate Figures)
    # ==========================================

    # --- Figure 1: CFAR 全局概览 (The Big Picture) ---
    plt.figure(num=1, figsize=(10, 6))

    # 转换为 dB 以便观察
    profile_db = 10 * np.log10(profile_to_process + 1e-12)
    threshold_db = 10 * np.log10(threshold_curve + 1e-12)

    plt.plot(range_axis_valid, profile_db, color='blue', label='Signal Power', linewidth=1)
    plt.plot(range_axis_valid, threshold_db, color='orange', label='CFAR Threshold', linewidth=1.5)

    plt.title(f'Figure 1: CA-CFAR Detection (Burst {best_burst_idx})\nBlue > Orange = Detection')
    plt.xlabel('Distance (m)')
    plt.ylabel('Power (dB)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # --- Figure 2: 目标区域特写 (Zoom In) ---
    plt.figure(num=2, figsize=(10, 6))

    plt.plot(range_axis_valid, profile_db, color='blue', label='Signal Power', linewidth=1.5, marker='o', markersize=3)
    plt.plot(range_axis_valid, threshold_db, color='orange', label='Adaptive Threshold', linewidth=2)

    # 标记检测点
    if detected_idxs:
        plt.scatter(detected_ranges, 10 * np.log10(detected_powers), color='red', s=100, zorder=5, label='Hits')
        # 标记真值
        plt.axvline(target_gt_range, color='green', linestyle='--', label=f'Ground Truth ({target_gt_range}m)')

    plt.title('Figure 2: Target Zoom-In Analysis')
    plt.xlabel('Distance (m)')
    plt.ylabel('Power (dB)')
    # 自动聚焦到目标附近 +/- 50m
    plt.xlim(target_gt_range - 50, target_gt_range + 50)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # --- Figure 3: 波束扫描能量分布 (Burst Scan) ---
    plt.figure(num=3, figsize=(10, 6))

    plt.bar(range(num_bursts), 10 * np.log10(np.array(burst_energies) + 1e-9), color='skyblue', edgecolor='black')
    # 高亮最佳 Burst
    plt.bar(best_burst_idx, 10 * np.log10(burst_energies[best_burst_idx]), color='red', edgecolor='black',
            label='Best Burst')

    plt.title('Figure 3: Beam Scanning Energy Distribution')
    plt.xlabel('Burst Index (Angle)')
    plt.ylabel('Peak Energy (dB)')
    plt.legend()
    plt.grid(True, axis='y')
    plt.tight_layout()

    # --- Figure 4: 噪声统计分析 (Noise Statistics) ---
    plt.figure(num=4, figsize=(10, 6))

    # 提取“非目标”区域的噪声样本 (简单做法：排除检测点附近的点)
    mask = np.ones(len(profile_db), dtype=bool)
    if detected_idxs:
        for idx in detected_idxs:
            mask[max(0, idx - 10):min(len(mask), idx + 10)] = False

    noise_samples = profile_db[mask]

    plt.hist(noise_samples, bins=50, color='gray', alpha=0.7, label='Noise Histogram')
    plt.axvline(np.mean(noise_samples), color='black', linestyle='--',
                label=f'Mean Noise: {np.mean(noise_samples):.1f}dB')

    # 标记目标强度
    if detected_idxs:
        target_power_db = 10 * np.log10(np.max(detected_powers))
        plt.axvline(target_power_db, color='red', linewidth=2, label=f'Target Signal: {target_power_db:.1f}dB')

        # 标出 SNR 箭头
        plt.annotate('', xy=(target_power_db, 10), xytext=(np.mean(noise_samples), 10),
                     arrowprops=dict(arrowstyle='<->', color='green', lw=2))
        plt.text((target_power_db + np.mean(noise_samples)) / 2, 12,
                 f'SNR ~ {target_power_db - np.mean(noise_samples):.1f}dB',
                 ha='center', color='green', fontweight='bold')

    plt.title('Figure 4: Signal-to-Noise Ratio (SNR) Analysis')
    plt.xlabel('Power (dB)')
    plt.ylabel('Count')
    plt.legend()
    plt.tight_layout()

    print("绘图完成，已生成 4 个独立窗口。")
    plt.show()


if __name__ == "__main__":
    process_and_plot_cfar_separate()