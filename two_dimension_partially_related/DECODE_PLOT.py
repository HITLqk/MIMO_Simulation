import numpy as np
import os
import json
import scipy.linalg
import matplotlib.pyplot as plt


def process_and_plot_velocity_separate():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step2_range_fft'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    detection_path = './radar_sim_data/step3_detection/detection_summary.json'

    # 尝试加载配置
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        Ns = config['Ns']
        Tp = config['Tp']
        lambda_val = config['lambda']
        num_frames = config['num_frames']
        chirps_per_frame = config['chirps_per_frame']
        Fs = config['Fs']
        c = config['c']
        B = config['B']
    else:
        # 默认参数 (如果配置丢失)
        print("[Warning] 配置文件未找到，使用默认参数。")
        Ns, Tp, lambda_val = 3000, 5e-6, 3e8 / 35e9
        num_frames, chirps_per_frame = 256, 4
        Fs, c, B = 600e6, 3e8, 150e6

    # 尝试加载检测结果
    target_bin = 1500  # 默认
    best_burst = 0
    if os.path.exists(detection_path):
        with open(detection_path, 'r') as f:
            det = json.load(f)
            target_bin = det['target_range_bin']
            best_burst = det['best_burst']
            print(f"[Info] 加载检测结果: Target Bin={target_bin}, Best Burst={best_burst}")
    else:
        # 如果没有上一步的检测结果，根据 1000m 估算
        # R = 1000, f_beat = (2*B*R)/(c*Tp)
        # bin = f_beat / (Fs/Ns)
        f_beat = (2 * B * 1000) / (c * Tp)
        target_bin = int(f_beat / (Fs / Ns))
        print(f"[Warning] 检测结果未找到，估算 1000m 处 Target Bin={target_bin}")

    # PRI (帧周期)
    T_frame = chirps_per_frame * Tp

    # Hadamard 矩阵
    H = scipy.linalg.hadamard(4)

    # ==========================================
    # 2. 数据获取 (本地读取 或 模拟生成)
    # ==========================================
    file_path = os.path.join(input_dir, f'burst_{best_burst:02d}_range_fft.npy')

    range_slice_data = None  # [Ny, Frame, Chirp, RangeSlice]
    slice_width = 20  # 取目标附近 +/- 20 个点

    if os.path.exists(file_path):
        print(f"[Info] 读取本地文件: {file_path}")
        full_data = np.load(file_path)  # [Ny, Frame, Chirp, Sample]

        # 提取目标附近的 Range Slice (用于画 R-D Map)
        start_idx = max(0, target_bin - slice_width)
        end_idx = min(Ns, target_bin + slice_width)
        range_slice_data = full_data[:, :, :, start_idx:end_idx]

        # 更新 target_bin 在 slice 中的相对位置
        rel_target_bin = target_bin - start_idx
    else:
        print("[Info] 本地文件不存在，生成模拟数据演示...")
        # 模拟参数
        target_v = 20.0  # m/s
        target_angle = 30.0  # degree

        # 维度: [Ny=4, Frame=256, Chirp=4, RangeSlice=40]
        range_slice_data = np.zeros((4, num_frames, 4, 2 * slice_width), dtype=np.complex64)
        rel_target_bin = slice_width

        # 生成模拟相位
        theta_rad = np.deg2rad(target_angle)
        d_lambda = 0.5

        # 慢时间多普勒项
        fd = 2 * target_v / lambda_val

        for ny in range(4):
            # Rx 相位
            rx_phase = np.exp(1j * 2 * np.pi * d_lambda * ny * np.sin(theta_rad))

            for fr in range(num_frames):
                doppler_phase = np.exp(1j * 2 * np.pi * fd * fr * T_frame)

                for ch in range(4):  # 模拟 4 个 Tx 混叠
                    # 假设 Tx 也是通过 Hadamard 编码发射的
                    # 信号 = Sum( Code * Tx_Phase )
                    # 我们模拟解码前的叠加信号
                    sig_sum = 0
                    for tx in range(4):
                        tx_phase = np.exp(1j * 2 * np.pi * d_lambda * tx * np.sin(theta_rad))
                        code = H[tx, ch]  # Hadamard code
                        sig_sum += code * tx_phase

                    # 填充目标 Bin
                    noise = 0.1 * (np.random.randn() + 1j * np.random.randn())
                    range_slice_data[ny, fr, ch, rel_target_bin] = sig_sum * rx_phase * doppler_phase + noise

    # ==========================================
    # 3. 核心处理: MIMO 解码与 Doppler FFT
    # ==========================================
    print("--- 正在处理 MIMO 解码与多普勒分析 ---")

    # 提取目标距离门的数据 [Ny, Frame, Chirp]
    target_gate_data = range_slice_data[:, :, :, rel_target_bin]

    # 3.1 MIMO 解码
    # 目标: [My=4, Ny=4, Frame=256]
    mimo_decoded = np.zeros((4, 4, num_frames), dtype=np.complex64)

    for my in range(4):  # Tx Index
        code = H[my, :]  # [1, -1, 1, -1] etc.
        # 解码: 对 Chirp 维度加权求和
        decoded = np.sum(target_gate_data * code[None, None, :], axis=2)
        mimo_decoded[my, :, :] = decoded / 4.0  # 归一化

    # 3.2 Doppler FFT
    # 对 Frame 维度做 FFT
    doppler_spectrum_complex = np.fft.fftshift(np.fft.fft(mimo_decoded, axis=2), axes=2)

    # 3.3 非相干积累 (Non-Coherent Integration)
    # 将所有 Tx-Rx 通道的功率加起来，提高信噪比
    power_spectrum_1d = np.sum(np.abs(doppler_spectrum_complex) ** 2, axis=(0, 1))

    # 3.4 速度轴计算
    freqs = np.fft.fftshift(np.fft.fftfreq(num_frames, d=T_frame))
    velocity_axis = freqs * lambda_val / 2

    # 寻找峰值
    peak_idx = np.argmax(power_spectrum_1d)
    measured_v = velocity_axis[peak_idx]

    print(f"检测结果: 峰值速度 = {measured_v:.2f} m/s")

    # ==========================================
    # 4. 可视化绘图 (分开画)
    # ==========================================

    # --- Figure 1: 多普勒频谱 (Doppler Spectrum) ---
    plt.figure(num=1, figsize=(10, 6))

    plt.plot(velocity_axis, 10 * np.log10(power_spectrum_1d + 1e-9), linewidth=2, color='blue')
    plt.axvline(measured_v, color='red', linestyle='--', label=f'Peak Velocity: {measured_v:.2f}m/s')

    plt.title(f'Figure 1: Integrated Doppler Spectrum (16 Channels)\nTarget at {measured_v:.2f} m/s')
    plt.xlabel('Velocity (m/s)')
    plt.ylabel('Power (dB)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # --- Figure 2: 距离-多普勒图 (Range-Doppler Map) ---
    # 为了画这个，我们需要对 slice 中的每个 bin 做一遍解码和 FFT
    # 简化处理：只取 Rx=0, Tx=0 的等效通道画图
    plt.figure(num=2, figsize=(10, 6))

    # 取 Rx=0 的数据，做简易解码 (针对 Tx=0)
    # Data: [Frame, Chirp, Range]
    rx0_data = range_slice_data[0, :, :, :]
    code0 = H[0, :]
    # Decode: [Frame, Range]
    decoded_slice = np.sum(rx0_data * code0[None, :, None], axis=1)

    # FFT over Frame
    rd_map = np.fft.fftshift(np.fft.fft(decoded_slice, axis=0), axes=0)
    rd_map_db = 20 * np.log10(np.abs(rd_map) + 1e-9)

    # 坐标轴
    dist_res = (c * Tp * Fs) / (2 * B * Ns)
    # 估算绝对距离
    start_dist = (target_bin - slice_width) * dist_res
    end_dist = (target_bin + slice_width) * dist_res

    extent = [start_dist, end_dist, velocity_axis[0], velocity_axis[-1]]

    plt.imshow(rd_map_db, aspect='auto', origin='lower', cmap='jet', extent=extent)
    plt.colorbar(label='Power (dB)')

    plt.title('Figure 2: Range-Doppler Map (Tx0-Rx0)\nZoomed around Target')
    plt.xlabel('Distance (m)')
    plt.ylabel('Velocity (m/s)')
    # 标出目标位置
    target_dist_est = target_bin * dist_res
    plt.plot(target_dist_est, measured_v, 'wx', markersize=12, markeredgewidth=2, label='Target')
    plt.legend()
    plt.tight_layout()

    # --- Figure 3: MIMO 解码效果验证 (Slow Time Domain) ---
    plt.figure(num=3, figsize=(10, 6))

    # 取目标 Bin 的 Rx0 原始数据 (Frame 维)
    # 原始数据是 4 个 Chirp 的混合。我们取第 0 个 Chirp 的数据序列
    raw_seq = target_gate_data[0, :, 0]  # [256]

    # 取解码后的 Tx0-Rx0 数据
    decoded_seq = mimo_decoded[0, 0, :]  # [256]

    # 画前 50 帧的相位变化
    limit = 50
    t_frames = np.arange(limit)

    plt.subplot(2, 1, 1)
    plt.plot(t_frames, np.angle(raw_seq[:limit]), 'o-', color='gray', label='Raw (Mixed)')
    plt.title('Raw Signal Phase (Chirp 0) - Mixed Tx Signals')
    plt.ylabel('Phase (rad)')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(t_frames, np.angle(decoded_seq[:limit]), 'o-', color='green', label='Decoded (Tx0-Rx0)')
    # 解码后应该是线性的 (因为是单频多普勒)
    plt.title('Decoded Signal Phase - Linear Slope = Velocity')
    plt.xlabel('Frame Index')
    plt.ylabel('Phase (rad)')
    plt.grid(True)
    plt.legend()

    plt.suptitle('Figure 3: MIMO Decoding Check (Phase Linearity)', fontsize=14)
    plt.tight_layout()

    # --- Figure 4: 虚拟阵列通道一致性 (Channel Consistency) ---
    plt.figure(num=4, figsize=(10, 6))

    # 将 [My, Ny, Vel] 展平为 [16, Vel]
    virtual_array_doppler = doppler_spectrum_complex.reshape(16, num_frames)
    virtual_array_db = 20 * np.log10(np.abs(virtual_array_doppler) + 1e-9)

    # 为了显示清晰，我们只画峰值速度附近的 +/- 10 个 Bin
    v_slice_start = max(0, peak_idx - 10)
    v_slice_end = min(num_frames, peak_idx + 10)

    subset_db = virtual_array_db[:, v_slice_start:v_slice_end]
    subset_v_axis = velocity_axis[v_slice_start:v_slice_end]

    plt.imshow(subset_db, aspect='auto', cmap='hot', origin='lower',
               extent=[subset_v_axis[0], subset_v_axis[-1], 0, 16])

    plt.colorbar(label='Power (dB)')
    plt.title('Figure 4: Virtual Array Consistency (16 Channels)\nAll channels should peak at same velocity')
    plt.xlabel('Velocity (m/s)')
    plt.ylabel('Virtual Channel Index (0-15)')
    plt.yticks(range(16))
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()

    print("绘图完成，已生成 4 个独立窗口。")
    plt.show()


if __name__ == "__main__":
    process_and_plot_velocity_separate()