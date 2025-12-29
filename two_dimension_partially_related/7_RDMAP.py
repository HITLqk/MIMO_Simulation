import numpy as np
import os
import json
import scipy.linalg
import matplotlib.pyplot as plt


def process_step5_rd_map():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step2_range_fft'
    output_dir = './radar_sim_data/step5_rd_peaks'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    detection_path = './radar_sim_data/step3_detection/detection_summary.json'

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(detection_path):
        print("错误：请先运行检测步骤。")
        return

    with open(config_path, 'r') as f:
        config = json.load(f)
    with open(detection_path, 'r') as f:
        detect_info = json.load(f)

    # 提取参数
    Ns = config['Ns']
    num_frames = config['num_frames']
    chirps_per_frame = config['chirps_per_frame']
    Tp = config['Tp']
    lambda_val = config['lambda']

    # 目标参数
    best_burst = detect_info['best_burst']
    selected_bursts = detect_info['selected_bursts']
    target_bin = detect_info['target_range_bin']

    # 为了节省计算量，我们只在目标附近计算 RD 图
    # 例如：目标 Range Bin +/- 10 个点
    r_guard = 20
    r_start = max(0, target_bin - r_guard)
    r_end = min(Ns, target_bin + r_guard)
    r_indices = np.arange(r_start, r_end)

    print(f"--- 开始步骤5: RD图峰值计算与提取 ---")
    print(f"关注距离范围: Bin {r_start} ~ {r_end}")

    # Hadamard 矩阵
    H = scipy.linalg.hadamard(4)

    rd_peaks_power = {}

    # ==========================================
    # 2. 循环处理选定波位
    # ==========================================
    for b in selected_bursts:
        # 2.1 加载数据 [Ny=4, Frame=256, Chirp=4, Sample=3000]
        file_path = os.path.join(input_dir, f'burst_{b:02d}_range_fft.npy')
        if not os.path.exists(file_path):
            continue

        full_data = np.load(file_path)

        # 2.2 截取感兴趣的距离段 (减少计算量)
        # Shape: [Ny=4, Frame=256, Chirp=4, RangeROI]
        roi_data = full_data[:, :, :, r_indices]

        # 2.3 MIMO 解码 (Slow-time Decoding)
        # 目标: [Tx=4, Rx=4, Frame=256, RangeROI]
        # 公式: sum( Data * Code )
        mimo_data = np.zeros((4, 4, num_frames, len(r_indices)), dtype=np.complex64)

        for my in range(4):  # Tx channel
            code = H[my, :]
            # Broadcasting: [4, 256, 4, R] * [1, 1, 4, 1] -> Sum axis 2
            mimo_data[my, :, :, :] = np.sum(roi_data * code[None, None, :, None], axis=2)

        # 2.4 Doppler FFT (生成 RD 图)
        # Axis 2 is Frame. FFT -> Velocity
        rd_map_complex = np.fft.fftshift(np.fft.fft(mimo_data, axis=2), axes=2)

        # 2.5 非相干积累 (Non-Coherent Integration)
        # 将 16 个收发通道的功率叠加，得到最终的 RD 能量图
        # Shape: [Velocity=256, RangeROI]
        rd_map_power = np.sum(np.abs(rd_map_complex) ** 2, axis=(0, 1))

        # 2.6 寻找 2D 峰值
        # argmax 返回的是扁平索引，需要 unravel
        max_idx_flat = np.argmax(rd_map_power)
        v_idx_local, r_idx_local = np.unravel_index(max_idx_flat, rd_map_power.shape)

        peak_val = rd_map_power[v_idx_local, r_idx_local]

        # 换算回全局索引
        global_r_idx = r_indices[r_idx_local]

        rd_peaks_power[str(b)] = float(peak_val)

        # ==========================================
        # 3. 可视化最佳波位的 RD 图
        # ==========================================
        if b == best_burst:
            print(f"最佳波位 (Burst {b}) RD图分析:")
            print(f"  峰值位置: RangeBin={global_r_idx}, VelIndex={v_idx_local}")
            print(f"  峰值功率: {peak_val:.2e}")

            # 绘制 2D RD Map
            plt.figure(figsize=(10, 8))

            # 构造坐标轴
            # 速度轴
            T_frame = chirps_per_frame * Tp
            vel_axis = np.fft.fftshift(np.fft.fftfreq(num_frames, d=T_frame)) * lambda_val / 2
            # 距离轴 (相对波门)
            range_res = (config['c'] * Tp * config['Fs']) / (2 * config['B'] * Ns)
            gt_path = './radar_sim_data/rx_signals/ground_truth.json'
            gate_offset = 0
            if os.path.exists(gt_path):
                with open(gt_path) as f: gate_offset = json.load(f)['Gate_Start'] * config['c'] / 2

            range_axis = gate_offset + r_indices * range_res

            # 绘图 (dB)
            extent = [range_axis[0], range_axis[-1], vel_axis[-1], vel_axis[0]]  # [xmin, xmax, ymin, ymax]
            plt.imshow(10 * np.log10(rd_map_power + 1e-9), aspect='auto', extent=extent, cmap='jet')
            plt.colorbar(label='Power (dB)')

            plt.title(f'Range-Doppler Map (Burst {b})\n(Zoomed in Target Area)')
            plt.xlabel('Range (m)')
            plt.ylabel('Velocity (m/s)')

            # 标记峰值
            plt.scatter(gate_offset + global_r_idx * range_res, vel_axis[v_idx_local], color='white', marker='x', s=100)

            save_img = os.path.join(output_dir, 'rd_map_best.png')
            plt.savefig(save_img)
            print(f"  RD图已保存: {save_img}")

    # ==========================================
    # 4. 保存结果供 Theta 估计使用
    # ==========================================
    # 这里保存的是精确的 RD 峰值功率
    summary = {
        'best_burst': best_burst,
        'rd_peaks_power': rd_peaks_power,  # key: burst_idx, value: power
        'description': 'Peak power from 2D RD map search for Theta estimation'
    }

    with open(os.path.join(output_dir, 'rd_peaks_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"[Success] RD峰值提取完成，结果已保存。")


if __name__ == "__main__":
    process_step5_rd_map()