import numpy as np
import os
import json
import matplotlib.pyplot as plt


def ca_cfar_1d(signal, guard_cells, ref_cells, threshold_factor):
    """
    一维单元平均恒虚警检测 (CA-CFAR)
    """
    N = len(signal)
    detected_indices = []
    start_idx = guard_cells + ref_cells
    end_idx = N - (guard_cells + ref_cells)

    for i in range(start_idx, end_idx):
        left_ref = signal[i - guard_cells - ref_cells: i - guard_cells]
        right_ref = signal[i + guard_cells + 1: i + guard_cells + ref_cells + 1]
        noise_level = (np.sum(left_ref) + np.sum(right_ref)) / (2 * ref_cells)

        threshold = noise_level * threshold_factor
        if signal[i] > threshold:
            detected_indices.append(i)

    return detected_indices


def process_step3_detection():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step2_range_fft'
    output_dir = './radar_sim_data/step3_detection'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'  # 需要读取波门信息

    os.makedirs(output_dir, exist_ok=True)

    # 加载配置
    with open(config_path, 'r') as f:
        config = json.load(f)

    # 加载 Ground Truth (获取 Gate Start)
    gate_start_time = 0.0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt = json.load(f)
            gate_start_time = gt.get('Gate_Start', 0.0)
            print(f"[Info] 读取到波门延迟: {gate_start_time * 1e6:.2f} us")
    else:
        print("[Warning] 未找到 Ground Truth，假设波门延迟为 0。计算出的距离将是相对距离。")

    # 提取参数
    num_bursts = config['num_bursts']
    Ns = config['Ns']
    B = config['B']
    Tp = config['Tp']
    Fs = config['Fs']
    c = config['c']

    # ==========================================
    # 2. 距离换算参数计算
    # ==========================================
    # 1. 波门对应的物理距离 (Base Offset)
    range_gate_offset = (c * gate_start_time) / 2

    # 2. 每个 FFT Bin 代表的距离增量 (Resolution per Bin)
    # Dechirp 距离公式: R = (c * Tp * f_beat) / (2 * B)
    # f_beat = index * (Fs / Ns)
    meters_per_bin = (c * Tp * Fs) / (2 * B * Ns)

    print(f"[Info] 距离分辨率: {meters_per_bin:.4f} m/bin")
    print(f"[Info] 波门起始距离: {range_gate_offset:.2f} m")

    # CFAR 参数
    guard_len = 4
    ref_len = 32
    alpha = 5.0

    print(f"--- 开始步骤3: CFAR 检测 (输出真实距离) ---")

    detection_results = {}
    peak_powers = []

    # ==========================================
    # 3. 循环处理 Burst
    # ==========================================
    for b in range(num_bursts):
        file_path = os.path.join(input_dir, f'burst_{b:02d}_range_fft.npy')
        if not os.path.exists(file_path):
            continue

        # 加载数据 [4, 256, 4, 3000] -> 提取幅度谱
        data_complex = np.load(file_path)
        power_profile = np.sum(np.abs(data_complex) ** 2, axis=(0, 1, 2))

        # 频谱 Masking (去除镜像)
        valid_len = Ns // 2
        power_profile[valid_len:] = 0

        # CFAR 检测
        detected_idxs = ca_cfar_1d(power_profile, guard_len, ref_len, alpha)

        if len(detected_idxs) > 0:
            # 找最强峰
            peak_idx = detected_idxs[np.argmax(power_profile[detected_idxs])]
            peak_val = power_profile[peak_idx]

            # === 核心修改: 换算距离 ===
            measured_range = range_gate_offset + peak_idx * meters_per_bin

            detection_results[b] = {
                'peak_idx': int(peak_idx),
                'peak_range_m': float(measured_range),  # 保存真实距离
                'peak_power': float(peak_val),
                'detected': True
            }
            peak_powers.append(peak_val)
        else:
            detection_results[b] = {
                'peak_idx': -1,
                'peak_range_m': 0.0,
                'peak_power': 0.0,
                'detected': False
            }
            peak_powers.append(0.0)

    # ==========================================
    # 4. 结果汇总与筛选
    # ==========================================
    peak_powers = np.array(peak_powers)
    best_burst_idx = np.argmax(peak_powers)

    best_result = detection_results[best_burst_idx]
    target_range_m = best_result['peak_range_m']
    target_bin = best_result['peak_idx']

    print(f"检测完成。最强波位: Burst {best_burst_idx}")
    print(f"  -> 目标距离门: {target_bin}")
    print(f"  -> 目标物理距离: {target_range_m:.3f} m")

    # 选取 b-2 ~ b+2
    selected_bursts = []
    for offset in range(-2, 3):
        idx = best_burst_idx + offset
        if 0 <= idx < num_bursts:
            selected_bursts.append(idx)

    summary = {
        'best_burst': int(best_burst_idx),
        'selected_bursts': [int(x) for x in selected_bursts],
        'target_range_bin': int(target_bin),
        'target_range_meters': float(target_range_m),  # 新增字段
        'range_gate_offset': float(range_gate_offset),
        'meters_per_bin': float(meters_per_bin)
    }

    with open(os.path.join(output_dir, 'detection_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    # ==========================================
    # 5. 绘图 (X轴使用米)
    # ==========================================
    plt.figure(figsize=(10, 6))

    # 重新加载数据用于绘图
    raw_data = np.load(os.path.join(input_dir, f'burst_{best_burst_idx:02d}_range_fft.npy'))
    raw_profile = np.sum(np.abs(raw_data) ** 2, axis=(0, 1, 2))
    masked_profile = raw_profile.copy()
    masked_profile[valid_len:] = 0

    # 构造 X 轴 (距离轴)
    # indices [0, 1, ..., 2999] -> distance
    range_axis = range_gate_offset + np.arange(Ns) * meters_per_bin

    plt.plot(range_axis, 10 * np.log10(masked_profile + 1e-9), color='blue', label='Range Profile')

    # 标记检测点
    plt.scatter(target_range_m, 10 * np.log10(best_result['peak_power']),
                color='red', marker='x', s=100, zorder=5, label=f'Target: {target_range_m:.1f}m')

    plt.axvline(target_range_m, color='r', linestyle='--', alpha=0.5)

    plt.title(f"CFAR Detection Result (Burst {best_burst_idx})")
    plt.xlabel("Physical Range (m)")  # X轴现在是米
    plt.ylabel("Power (dB)")
    plt.xlim(target_range_m - 50, target_range_m + 50)  # 放大显示目标附近区域
    plt.legend()
    plt.grid(True)

    plt.savefig(os.path.join(output_dir, 'cfar_result_metric.png'))
    print(f"验证图已保存: {os.path.join(output_dir, 'cfar_result_metric.png')}")


if __name__ == "__main__":
    process_step3_detection()